"""Standalone single-GPU Qwen3.5-9B v2 mixed-format trainer, dual-val evaluator, and merger.

Supports:
  - Mixed tactical JSON (board-evidence-1) + 5 plain-English strategic modes
  - Separate per-mode strategic validation NLL + tactical validation NLL
  - Deterministic per-epoch shuffling, checkpoint resumption, and best-epoch selection
  - Assistant-only loss via logits_to_keep (zero prompt-vocab projection overhead)
  - Pure BF16 LoRA on A100 80GB (--bf16-base) or QLoRA NF4 on L4 24GB / A100 40GB
  - BF16 merge_and_unload with finite-weight verification for llama.cpp GGUF export

Preserves src/train_qwen35.py untouched.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
    get_cosine_schedule_with_warmup,
    set_seed,
)

BASE = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty JSONL: {path}")
    return rows


def row_mode(row: dict) -> str:
    try:
        u = json.loads(row["messages"][1]["content"])
        return u.get("mode", "tactical_json")
    except Exception:
        return "unknown"


def check_disjoint(train_rows: list[dict], eval_rows: list[dict], label: str = "dev") -> None:
    for key in ("group", "position"):
        train_vals = [r[key] for r in train_rows]
        if len(set(train_vals)) != len(train_vals):
            raise ValueError(f"Duplicate {key} inside train set")
        overlap = set(train_vals) & {r[key] for r in eval_rows}
        if overlap:
            raise ValueError(f"Train/{label} leakage on {key}: {sorted(overlap)[:5]}")


def attach_lora(model, rank: int = 16, dropout: float = 0.05):
    model.config.use_cache = False
    cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=dropout,
        target_modules="all-linear",
        bias="none",
    )
    peft_model = get_peft_model(model, cfg)
    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n or "lm_head" in n or "visual" in n for n in trainable):
        raise RuntimeError("Unexpected trainable parameter set")
    for family in (".self_attn.q_proj.", ".linear_attn.in_proj_qkv.", ".mlp.down_proj."):
        if not any(family in n for n in trainable):
            raise RuntimeError(f"Missing expected hybrid adapter family: {family}")
    peft_model.print_trainable_parameters()
    return peft_model


def encode_row(tok, row: dict, cap: int) -> tuple[list[int], list[int], str]:
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError("Expected exact [system, user, assistant] message sequence")
    prompt_text = tok.apply_chat_template(
        msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    context = tok.encode(prompt_text, add_special_tokens=False)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or tok.convert_ids_to_tokens(end_id) != "<|im_end|>":
        raise ValueError("Missing Qwen <|im_end|> token")
    answer = tok.encode(msgs[2]["content"], add_special_tokens=False) + [end_id]
    if tok.decode(answer[:-1], skip_special_tokens=False) != msgs[2]["content"]:
        raise ValueError("Assistant target round-trip decode mismatch")
    if len(context) + len(answer) > cap:
        raise ValueError(f"Row length {len(context) + len(answer)} exceeds cap={cap}. No silent truncation.")
    return context, answer, row_mode(row)


def completion_loss(model, context: list[int], answer: list[int]) -> torch.Tensor:
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([context + answer[:-1]], device=device)
    targets = torch.tensor(answer, device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(answer)).logits[0]
    if logits.shape[0] != targets.shape[0]:
        raise RuntimeError(f"logits_to_keep mismatch: {logits.shape[0]} vs {targets.shape[0]}")
    return F.cross_entropy(logits.float(), targets)


def eval_split(model, encoded: list[tuple[list[int], list[int], str]]) -> dict:
    if not encoded:
        return {"overall": None, "by_mode": {}}
    model.eval()
    by_mode = defaultdict(list)
    all_vals = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for ctx, ans, mode in encoded:
            v = completion_loss(model, ctx, ans).item()
            all_vals.append(v)
            by_mode[mode].append(v)
    return {
        "overall": round(sum(all_vals) / len(all_vals), 4),
        "by_mode": {k: round(sum(vs) / len(vs), 4) for k, vs in sorted(by_mode.items())},
    }


def load_for_training(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required for training.")
    tok = AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}, "revision": args.revision}
    if not args.bf16_base:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = Qwen3_5ForCausalLM.from_pretrained(args.base, **kwargs)
    if not args.bf16_base:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        if args.bf16_tables:
            model.get_input_embeddings().to(torch.bfloat16)
            model.get_output_embeddings().to(torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.resume_adapter:
        model.config.use_cache = False
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
        model.print_trainable_parameters()
    else:
        model = attach_lora(model, rank=args.rank, dropout=args.dropout)
    return tok, model


def cmd_train(args) -> None:
    train_path = Path(args.train)
    train_rows = read_jsonl(train_path)
    s_dev_rows = read_jsonl(Path(args.dev_strategic)) if args.dev_strategic else []
    t_dev_rows = read_jsonl(Path(args.dev_tactical)) if args.dev_tactical else []
    check_disjoint(train_rows, s_dev_rows, "dev_strategic")
    check_disjoint(train_rows, t_dev_rows, "dev_tactical")

    if args.expected_train_sha256:
        actual = sha256_file(train_path)
        if actual != args.expected_train_sha256:
            raise ValueError(f"Train SHA-256 mismatch: {actual} != {args.expected_train_sha256}")

    out_dir = Path(args.out)
    mirror = Path(args.drive_mirror) if args.drive_mirror else None
    resume_state = None
    if args.auto_resume and not args.profile_one:
        for cand_root in ([mirror] if mirror else []) + [out_dir]:
            st_path = cand_root / "latest" / "state.json"
            if st_path.exists():
                st = json.loads(st_path.read_text(encoding="utf-8"))
                if st.get("train_sha256") == sha256_file(train_path) and st.get("epochs") == args.epochs:
                    resume_state = st
                    args.resume_adapter = str(cand_root / "latest")
                    print(f"Auto-resuming from {args.resume_adapter} (epoch={st['epoch']} step={st['step']})", flush=True)
                    break

    set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tok, model = load_for_training(args)
    load_sec = time.perf_counter() - t0

    train_enc = [encode_row(tok, r, args.cap) for r in train_rows]
    s_dev_enc = [encode_row(tok, r, args.cap) for r in s_dev_rows]
    t_dev_enc = [encode_row(tok, r, args.cap) for r in t_dev_rows]
    params = [p for p in model.parameters() if p.requires_grad]

    if args.optim == "adamw8":
        from bitsandbytes.optim import AdamW8bit
        optim = AdamW8bit(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    if args.profile_one:
        ctx, ans, mode = max(train_enc, key=lambda t: len(t[0]) + len(t[1]))
        model.train()
        optim.zero_grad(set_to_none=True)
        t_step = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = completion_loss(model, ctx, ans)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite profile loss: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        torch.cuda.synchronize()
        report = {
            "mode": "bf16_lora" if args.bf16_base else "qlora_nf4",
            "device": torch.cuda.get_device_name(0),
            "device_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
            "allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "longest_tokens": len(ctx) + len(ans),
            "answer_tokens": len(ans),
            "row_mode": mode,
            "loss": round(loss.item(), 4),
            "load_seconds": round(load_sec, 1),
            "single_step_seconds": round(time.perf_counter() - t_step, 2),
        }
        print(json.dumps(report, indent=2), flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    if mirror:
        mirror.mkdir(parents=True, exist_ok=True)
    steps_per_ep = math.ceil(len(train_enc) / args.accum)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(2, round(total_steps * args.warmup_ratio))
    sched = get_cosine_schedule_with_warmup(optim, warmup_steps, total_steps)

    if resume_state:
        init_s = resume_state["initial_strategic_dev"]
        init_t = resume_state["initial_tactical_dev"]
        history = list(resume_state.get("history", []))
        step = int(resume_state["step"])
        best_combined = float(resume_state.get("best_combined", float("inf")))
        best_epoch = int(resume_state.get("best_epoch", 1))
        resume_ep = int(resume_state["epoch"])
        resume_step_in_ep = int(resume_state["step_in_epoch"])
        opt_pt = Path(args.resume_adapter) / "optim.pt"
        if opt_pt.exists():
            try:
                optim.load_state_dict(torch.load(opt_pt, map_location="cpu", weights_only=False))
                print("Restored optimizer state.", flush=True)
            except Exception as exc:
                print(f"Warning: fresh optimizer state ({exc})", flush=True)
        for _ in range(step):
            sched.step()
        print(f"Resumed at global step {step}/{total_steps} | lr={sched.get_last_lr()[0]:.2e}", flush=True)
    else:
        init_s = eval_split(model, s_dev_enc)
        init_t = eval_split(model, t_dev_enc)
        history = []
        step = 0
        best_combined = float("inf")
        best_epoch = 1
        resume_ep = 1
        resume_step_in_ep = 0
        print(f"epoch=0 strategic_dev={init_s} tactical_dev={init_t}", flush=True)

    train_sha = sha256_file(train_path)
    run_meta = {
        "version": "v2",
        "base": args.base,
        "revision": args.revision,
        "mode": "bf16_lora" if args.bf16_base else "qlora_nf4",
        "bf16_tables": bool(args.bf16_tables),
        "device": torch.cuda.get_device_name(0),
        "train_count": len(train_enc),
        "dev_strategic_count": len(s_dev_enc),
        "dev_tactical_count": len(t_dev_enc),
        "train_sha256": train_sha,
        "rank": args.rank,
        "alpha": 2 * args.rank,
        "dropout": args.dropout,
        "lr": args.lr,
        "epochs": args.epochs,
        "accum": args.accum,
        "cap": args.cap,
        "seed": args.seed,
        "optim": args.optim,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "initial_strategic_dev": init_s,
        "initial_tactical_dev": init_t,
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    if mirror:
        shutil.copy2(out_dir / "run.json", mirror / "run.json")

    def save_latest(ep_num: int, step_in_ep: int) -> None:
        latest_dir = out_dir / "latest"
        latest_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(latest_dir)
        tok.save_pretrained(latest_dir)
        torch.save(optim.state_dict(), latest_dir / "optim.pt")
        state = {
            "train_sha256": train_sha,
            "epochs": args.epochs,
            "epoch": ep_num,
            "step_in_epoch": step_in_ep,
            "step": step,
            "total_steps": total_steps,
            "best_epoch": best_epoch,
            "best_combined": best_combined if math.isfinite(best_combined) else 1e9,
            "history": history,
            "initial_strategic_dev": init_s,
            "initial_tactical_dev": init_t,
        }
        (latest_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        if mirror:
            shutil.copytree(latest_dir, mirror / "latest", dirs_exist_ok=True)

    t_train = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        if ep < resume_ep or (ep == resume_ep and resume_step_in_ep >= steps_per_ep):
            continue
        model.train()
        rng = random.Random(args.seed + ep * 1009)
        order = list(train_enc)
        rng.shuffle(order)
        ep_losses = []
        t_ep = time.perf_counter()

        start_batch_idx = resume_step_in_ep if ep == resume_ep else 0
        for batch_idx, start in enumerate(range(0, len(order), args.accum)):
            if batch_idx < start_batch_idx:
                continue
            batch = order[start : start + args.accum]
            optim.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for ctx, ans, _ in batch:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = completion_loss(model, ctx, ans) / len(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {ep} step {step + 1}")
                loss.backward()
                batch_loss += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            sched.step()
            step += 1
            ep_losses.append(batch_loss)
            if step == 1 or step % 10 == 0 or step == total_steps:
                prog = {
                    "epoch": ep,
                    "epochs": args.epochs,
                    "step": step,
                    "total_steps": total_steps,
                    "train_nll": round(batch_loss, 4),
                    "lr": sched.get_last_lr()[0],
                    "elapsed_s": round(time.perf_counter() - t_train, 1),
                    "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                print(
                    f"epoch={ep}/{args.epochs} step={step}/{total_steps} "
                    f"train_nll={batch_loss:.4f} lr={sched.get_last_lr()[0]:.2e} "
                    f"mem={prog['peak_allocated_GiB']:.2f}GiB",
                    flush=True,
                )
                (out_dir / "progress.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")
                if mirror:
                    shutil.copy2(out_dir / "progress.json", mirror / "progress.json")
            if args.save_steps > 0 and step % args.save_steps == 0 and (batch_idx + 1) < steps_per_ep:
                save_latest(ep, batch_idx + 1)
                print(f"Saved resumable checkpoint at epoch={ep} step={step}/{total_steps}", flush=True)

        s_val = eval_split(model, s_dev_enc)
        t_val = eval_split(model, t_dev_enc)
        # Combined selection metric: 70% strategic dev NLL + 30% tactical dev NLL
        s_nll = s_val["overall"] if s_val["overall"] is not None else ep_losses[-1]
        t_nll = t_val["overall"] if t_val["overall"] is not None else s_nll
        combined = round(0.7 * s_nll + 0.3 * t_nll, 4)
        if combined < best_combined:
            best_combined = combined
            best_epoch = ep

        ep_dir = out_dir / f"epoch-{ep}"
        model.save_pretrained(ep_dir)
        tok.save_pretrained(ep_dir)
        print(
            f"epoch={ep} strategic_dev={s_val['overall']} {s_val['by_mode']} "
            f"tactical_dev={t_val['overall']} combined={combined} (best=ep{best_epoch})",
            flush=True,
        )

        entry = {
            "epoch": ep,
            "mean_train_nll": round(sum(ep_losses) / len(ep_losses), 4),
            "final_train_nll": round(ep_losses[-1], 4),
            "strategic_dev": s_val,
            "tactical_dev": t_val,
            "combined_dev_nll": combined,
            "epoch_seconds": round(time.perf_counter() - t_ep, 1),
            "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "adapter_dir": str(ep_dir),
        }
        history.append(entry)
        (out_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "run": run_meta,
                    "best_epoch": best_epoch,
                    "best_combined_dev_nll": best_combined,
                    "total_train_seconds": round(time.perf_counter() - t_train, 1),
                    "epochs": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        save_latest(ep, steps_per_ep)
        # Sync checkpoint after every epoch if drive_mirror is set
        if mirror:
            shutil.copytree(ep_dir, mirror / f"epoch-{ep}", dirs_exist_ok=True)
            shutil.copy2(out_dir / "metrics.json", mirror / "metrics.json")
            shutil.copy2(out_dir / "run.json", mirror / "run.json")
    print(f"Training finished in {time.perf_counter() - t_train:.1f}s | best_epoch={best_epoch}", flush=True)


def cmd_merge(args) -> None:
    adapter_dir = Path(args.adapter)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading BF16 text base {args.base}@{args.revision} on {args.device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(adapter_dir)
    base = Qwen3_5ForCausalLM.from_pretrained(
        args.base,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map=args.device,
        low_cpu_mem_usage=True,
    )
    print(f"Applying and merging adapter {adapter_dir}...", flush=True)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    for name, param in merged.named_parameters():
        if not torch.isfinite(param).all():
            raise FloatingPointError(f"Non-finite weight after merge: {name}")
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(out_dir)
    jinja = adapter_dir / "chat_template.jinja"
    if jinja.exists() and not (out_dir / "chat_template.jinja").exists():
        shutil.copy2(jinja, out_dir / "chat_template.jinja")
    print(f"Merged BF16 checkpoint saved -> {out_dir}", flush=True)


def cmd_smoke() -> None:
    torch.set_num_threads(2)
    set_seed(11)
    cfg = Qwen3_5TextConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    fresh = Qwen3_5ForCausalLM(cfg)
    original = {k: v.clone() for k, v in fresh.state_dict().items()}
    model = attach_lora(fresh, rank=4, dropout=0.0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    x, y = [1, 5, 13, 9, 7, 8], [31, 4, 44, 2]
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([x + y]), labels=torch.tensor([[-100] * len(x) + y]), use_cache=False).loss
        torch.testing.assert_close(ref, completion_loss(model, x, y), atol=1e-5, rtol=1e-5)
    model.train()
    loss = completion_loss(model, x, y)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
    assert not any(p.grad is not None for p in model.parameters() if not p.requires_grad)
    opt.step()
    model.eval()
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        before = completion_loss(model, x, y)
        model.save_pretrained(tmp)
        b2 = Qwen3_5ForCausalLM(cfg)
        b2.load_state_dict(original)
        restored = PeftModel.from_pretrained(b2, tmp).eval()
        torch.testing.assert_close(before, completion_loss(restored, x, y), atol=1e-5, rtol=1e-5)
        merged = restored.merge_and_unload().eval()
        torch.testing.assert_close(before, completion_loss(merged, x, y), atol=1e-5, rtol=1e-5)
    print("PASS: v2 assistant masking, hybrid LoRA gradients, frozen base, save/reload, and merge_and_unload.")


def main() -> None:
    p = argparse.ArgumentParser(description="Qwen3.5-9B Chess Coach v2 trainer")
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("smoke")

    t = sub.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--dev-strategic", default="")
    t.add_argument("--dev-tactical", default="")
    t.add_argument("--out", default="/content/work/run_v2")
    t.add_argument("--drive-mirror", default="")
    t.add_argument("--resume-adapter", default="")
    t.add_argument("--auto-resume", action="store_true")
    t.add_argument("--save-steps", type=int, default=20)
    t.add_argument("--base", default=BASE)
    t.add_argument("--revision", default=REVISION)
    t.add_argument("--bf16-base", action="store_true")
    t.add_argument("--bf16-tables", action="store_true")
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--accum", type=int, default=16)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=8e-5)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup-ratio", type=float, default=0.06)
    t.add_argument("--cap", type=int, default=1536)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--optim", choices=("adamw8", "adamw"), default="adamw8")
    t.add_argument("--expected-train-sha256", default="")
    t.add_argument("--profile-one", action="store_true")

    m = sub.add_parser("merge")
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--base", default=BASE)
    m.add_argument("--revision", default=REVISION)
    m.add_argument("--device", default="cpu")

    args = p.parse_args()
    if args.mode == "smoke":
        cmd_smoke()
    elif args.mode == "train":
        cmd_train(args)
    else:
        cmd_merge(args)


if __name__ == "__main__":
    main()
