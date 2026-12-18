"""Standalone single-GPU Qwen3.5-9B LoRA/QLoRA trainer, smoke test, and merger.

Self-contained so it runs identically on Google Colab (L4 24GB / A100 40-80GB)
and locally in `.preflight` for CPU smoke tests. No training runs unless `train`
is explicitly invoked.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
import time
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


def check_disjoint(train_rows: list[dict], dev_rows: list[dict]) -> None:
    for key in ("group", "position"):
        train_vals = [r[key] for r in train_rows]
        if len(set(train_vals)) != len(train_vals):
            raise ValueError(f"Duplicate {key} inside train set")
        overlap = set(train_vals) & {r[key] for r in dev_rows}
        if overlap:
            raise ValueError(f"Train/dev leakage on {key}: {sorted(overlap)[:5]}")


def attach_lora(model, rank: int = 16, dropout: float = 0.05):
    """Attach LoRA to all text linear projections (self_attn + linear_attn + mlp)."""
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
    if not trainable or any(
        "lora_" not in n or "lm_head" in n or "visual" in n for n in trainable
    ):
        raise RuntimeError("Unexpected trainable parameter set")
    for family in (".self_attn.q_proj.", ".linear_attn.in_proj_qkv.", ".mlp.down_proj."):
        if not any(family in n for n in trainable):
            raise RuntimeError(f"Missing expected hybrid adapter family: {family}")
    peft_model.print_trainable_parameters()
    return peft_model


def encode_row(tok, row: dict, cap: int) -> tuple[list[int], list[int]]:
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
        raise ValueError(
            f"Row length {len(context) + len(answer)} exceeds cap={cap}. No silent truncation."
        )
    return context, answer


def completion_loss(model, context: list[int], answer: list[int]) -> torch.Tensor:
    """Assistant-only NLL using logits_to_keep to avoid projecting prompt tokens over 248k vocab."""
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([context + answer[:-1]], device=device)
    targets = torch.tensor(answer, device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(answer)).logits[0]
    if logits.shape[0] != targets.shape[0]:
        raise RuntimeError(f"logits_to_keep mismatch: {logits.shape[0]} vs {targets.shape[0]}")
    return F.cross_entropy(logits.float(), targets)


def load_for_training(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required for training (use L4/A100/4090).")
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
            # Keep 248k embed_tokens + lm_head in BF16 (saves ~3.8 GiB VRAM on 24 GB GPUs)
            model.get_input_embeddings().to(torch.bfloat16)
            model.get_output_embeddings().to(torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = attach_lora(model, rank=args.rank, dropout=args.dropout)
    return tok, model


def cmd_train(args) -> None:
    train_path = Path(args.train)
    train_rows = read_jsonl(train_path)
    dev_rows = read_jsonl(Path(args.dev)) if args.dev else []
    check_disjoint(train_rows, dev_rows)
    if args.expected_train_sha256:
        actual = sha256_file(train_path)
        if actual != args.expected_train_sha256:
            raise ValueError(f"Train SHA-256 mismatch: {actual} != {args.expected_train_sha256}")

    out_dir = Path(args.out)
    if not args.profile_one and out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"Output directory already non-empty: {out_dir}")

    set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tok, model = load_for_training(args)
    load_sec = time.perf_counter() - t0

    train_encoded = [encode_row(tok, r, args.cap) for r in train_rows]
    dev_encoded = [encode_row(tok, r, args.cap) for r in dev_rows]
    params = [p for p in model.parameters() if p.requires_grad]

    if args.optim == "adamw8":
        from bitsandbytes.optim import AdamW8bit

        optim = AdamW8bit(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    if args.profile_one:
        ctx, ans = max(train_encoded, key=lambda t: len(t[0]) + len(t[1]))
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
        step_sec = time.perf_counter() - t_step
        report = {
            "mode": "bf16_lora" if args.bf16_base else "qlora_nf4",
            "bf16_tables": bool(args.bf16_tables),
            "device": torch.cuda.get_device_name(0),
            "device_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
            "allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "longest_tokens": len(ctx) + len(ans),
            "answer_tokens": len(ans),
            "loss": round(loss.item(), 4),
            "load_seconds": round(load_sec, 1),
            "single_step_seconds": round(step_sec, 2),
        }
        print(json.dumps(report, indent=2), flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = args.epochs * math.ceil(len(train_encoded) / args.accum)
    warmup_steps = max(1, round(total_steps * args.warmup_ratio))
    sched = get_cosine_schedule_with_warmup(optim, warmup_steps, total_steps)

    # Measure initial dev loss before step 1
    history = []
    init_dev = None
    if dev_encoded:
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            init_dev = sum(completion_loss(model, x, y).item() for x, y in dev_encoded) / len(dev_encoded)
        print(f"epoch=0 dev_nll={init_dev:.4f}", flush=True)

    run_meta = {
        "base": args.base,
        "revision": args.revision,
        "resolved_commit": getattr(model.config, "_commit_hash", None),
        "mode": "bf16_lora" if args.bf16_base else "qlora_nf4",
        "bf16_tables": bool(args.bf16_tables),
        "device": torch.cuda.get_device_name(0),
        "train_count": len(train_encoded),
        "dev_count": len(dev_encoded),
        "train_sha256": sha256_file(train_path),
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
        "initial_dev_nll": init_dev,
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    step = 0
    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(train_encoded)
        random.shuffle(order)
        ep_losses = []
        t_ep = time.perf_counter()
        for start in range(0, len(order), args.accum):
            batch = order[start : start + args.accum]
            optim.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for ctx, ans in batch:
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
            if step == 1 or step % 5 == 0 or step == total_steps:
                lr_now = sched.get_last_lr()[0]
                print(
                    f"epoch={ep}/{args.epochs} step={step}/{total_steps} "
                    f"train_nll={batch_loss:.4f} lr={lr_now:.2e}",
                    flush=True,
                )

        dev_nll = None
        if dev_encoded:
            model.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                dev_nll = sum(completion_loss(model, x, y).item() for x, y in dev_encoded) / len(
                    dev_encoded
                )
            print(f"epoch={ep} dev_nll={dev_nll:.4f}", flush=True)

        ep_dir = out_dir / f"epoch-{ep}"
        model.save_pretrained(ep_dir)
        tok.save_pretrained(ep_dir)
        entry = {
            "epoch": ep,
            "mean_train_nll": round(sum(ep_losses) / len(ep_losses), 4),
            "final_train_nll": round(ep_losses[-1], 4),
            "dev_nll": round(dev_nll, 4) if dev_nll is not None else None,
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
                    "total_train_seconds": round(time.perf_counter() - t_train, 1),
                    "epochs": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Training finished in {time.perf_counter() - t_train:.1f}s -> {out_dir}", flush=True)


def cmd_merge(args) -> None:
    """Merge a saved PEFT LoRA adapter into BF16 text-only Qwen3_5ForCausalLM for GGUF export."""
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
    peft_model = PeftModel.from_pretrained(base, adapter_dir)
    merged = peft_model.merge_and_unload()
    for name, param in merged.named_parameters():
        if not torch.isfinite(param).all():
            raise FloatingPointError(f"Non-finite weight after merge: {name}")
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(out_dir)
    # Preserve chat_template.jinja if present in adapter_dir
    jinja = adapter_dir / "chat_template.jinja"
    if jinja.exists() and not (out_dir / "chat_template.jinja").exists():
        shutil.copy2(jinja, out_dir / "chat_template.jinja")
    print(f"Merged BF16 text checkpoint saved to {out_dir}", flush=True)


def cmd_smoke() -> None:
    """Offline CPU verification on a tiny hybrid Qwen3_5ForCausalLM:
    1) logits_to_keep exact equivalence with full masked labels
    2) LoRA gradients across self_attn + linear_attn + mlp and frozen base
    3) save/reload exact match
    4) merge_and_unload exact match
    """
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
        ref = model(
            input_ids=torch.tensor([x + y]),
            labels=torch.tensor([[-100] * len(x) + y]),
            use_cache=False,
        ).loss
        torch.testing.assert_close(ref, completion_loss(model, x, y), atol=1e-5, rtol=1e-5)

    model.train()
    loss = completion_loss(model, x, y)
    loss.backward()
    if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad):
        raise RuntimeError("Adapter gradients missing")
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Frozen base received gradients")
    opt.step()

    model.eval()
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        before_loss = completion_loss(model, x, y)
        model.save_pretrained(tmp)
        reloaded_base = Qwen3_5ForCausalLM(cfg)
        reloaded_base.load_state_dict(original)
        restored = PeftModel.from_pretrained(reloaded_base, tmp).eval()
        torch.testing.assert_close(before_loss, completion_loss(restored, x, y), atol=1e-5, rtol=1e-5)
        merged = restored.merge_and_unload().eval()
        torch.testing.assert_close(before_loss, completion_loss(merged, x, y), atol=1e-5, rtol=1e-5)
    print("PASS: assistant masking, hybrid LoRA gradients, frozen base, save/reload, and merge_and_unload.")


def main() -> None:
    p = argparse.ArgumentParser(description="Qwen3.5-9B Chess Coach LoRA/QLoRA trainer")
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("smoke", help="Offline CPU smoke test on tiny hybrid Qwen3.5")

    t = sub.add_parser("train", help="Profile or train Qwen3.5-9B LoRA/QLoRA on CUDA")
    t.add_argument("--train", required=True)
    t.add_argument("--dev")
    t.add_argument("--out", default="adapters")
    t.add_argument("--base", default=BASE)
    t.add_argument("--revision", default=REVISION)
    t.add_argument("--bf16-base", action="store_true", help="Full BF16 base (A100 40/80GB)")
    t.add_argument("--bf16-tables", action="store_true", help="Keep embed/lm_head BF16 in 4-bit mode (L4 24GB)")
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup-ratio", type=float, default=0.06)
    t.add_argument("--cap", type=int, default=1536)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--optim", choices=("adamw8", "adamw"), default="adamw8")
    t.add_argument("--expected-train-sha256", default="")
    t.add_argument("--profile-one", action="store_true")

    m = sub.add_parser("merge", help="Merge LoRA adapter into BF16 text-only Qwen3.5 checkpoint")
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
