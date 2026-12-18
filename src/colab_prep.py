"""Build a verified, self-contained Google Colab training bundle (no cloud calls)."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from .balanced import VERSION as PROMPT_VERSION, student_messages
from .preflight import REV as REVISION
from .prepare import check, checks, collect, digest, generate, write
from .puzzle_validation import ROOT, validate
from .review import decisions, read
from .splits import OUT, STARTER, external, local_keys

BASE = "Qwen/Qwen3.5-9B"

TRAIN_DIR = OUT / "expansion_200" / "release_v1"
BATCH_DIR = OUT / "batch_6eac0652d76e84e2"
BUNDLE_DIR = OUT / "colab_bundle_v1"
TRAIN_SCRIPT = ROOT / "src" / "train_qwen35.py"

MODELFILE_TEXT = """# Ollama Modelfile for fine-tuned Qwen3.5-9B Chess Coach
# Matches the installed local Ollama qwen3.5:9b renderer/parser so think=false and JSON schema work identically.
FROM ./qwen3.5-9b-chess-coach-Q4_K_M.gguf
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER temperature 0
PARAMETER num_ctx 4096
"""


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_notebook(train_sha: str, dev_loss_sha: str) -> dict:
    def md(text: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

    def code(text: str) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(keepends=True),
        }

    cells = [
        md(
            "# Chess Coach — Qwen3.5-9B Fine-Tuning & Ollama GGUF Export\n\n"
            f"- **Base model:** `{BASE}` (text-only `Qwen3_5ForCausalLM`, pinned `{REVISION[:8]}`)\n"
            f"- **Prompt contract:** `{PROMPT_VERSION}` (assistant-only loss, thinking disabled, max 1,536 tokens)\n"
            "- **Recommended runtime:** Google Colab **A100 (40/80 GB, High-RAM)** or **L4 (24 GB)**.\n"
            "- **Before running:** Upload the `colab_bundle_v1` folder to Google Drive at "
            "`MyDrive/ChessCoach/colab_bundle_v1` (or upload the files directly into `/content/bundle`).\n"
        ),
        code(
            "# 1. Check GPU/RAM and mount Google Drive\n"
            "import os, subprocess, torch\n"
            "from pathlib import Path\n\n"
            "assert torch.cuda.is_available(), 'Switch Colab Runtime -> Change runtime type -> A100 or L4 GPU!'\n"
            "gpu_name = torch.cuda.get_device_name(0)\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30\n"
            "print(f'GPU: {gpu_name} ({vram_gb:.1f} GiB VRAM) | BF16: {torch.cuda.is_bf16_supported()}')\n"
            "print(subprocess.check_output(['free', '-h']).decode())\n\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/ChessCoach')\n"
            "BUNDLE = DRIVE_ROOT / 'colab_bundle_v1'\n"
            "RUN_OUT = DRIVE_ROOT / 'runs' / 'qwen35_9b_pilot200_v1'\n"
            "assert (BUNDLE / 'train_200.jsonl').exists(), f'Upload colab_bundle_v1 to {BUNDLE}'\n"
            "print('Bundle verified at:', BUNDLE)\n"
        ),
        code(
            "# 2. Install pinned training dependencies (matches local .preflight environment)\n"
            "!pip -q install --upgrade \\\n"
            "  'transformers>=5.5.0,<6.0.0' \\\n"
            "  'peft>=0.19.0,<1.0.0' \\\n"
            "  'bitsandbytes>=0.51.0' \\\n"
            "  'accelerate>=1.16.0' \\\n"
            "  'safetensors' 'huggingface_hub'\n"
        ),
        code(
            "# 3. Verify dataset checksums & run offline CPU smoke test on synthetic hybrid Qwen3.5\n"
            "import hashlib, subprocess, sys\n\n"
            f"EXPECTED_TRAIN_SHA = '{train_sha}'\n"
            f"EXPECTED_DEV_SHA = '{dev_loss_sha}'\n"
            "actual_train = hashlib.sha256((BUNDLE / 'train_200.jsonl').read_bytes()).hexdigest()\n"
            "actual_dev = hashlib.sha256((BUNDLE / 'dev_loss_3.jsonl').read_bytes()).hexdigest()\n"
            "assert actual_train == EXPECTED_TRAIN_SHA, f'train SHA mismatch: {actual_train}'\n"
            "assert actual_dev == EXPECTED_DEV_SHA, f'dev SHA mismatch: {actual_dev}'\n"
            "print('Checksums verified OK.')\n\n"
            "subprocess.run([sys.executable, str(BUNDLE / 'train_qwen35.py'), 'smoke'], check=True)\n"
        ),
        code(
            "# 4. Auto-select optimal precision for your Colab GPU & profile ONE step on longest example (1,420 tokens)\n"
            "import subprocess, sys, torch\n\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30\n"
            "# A100 80GB: pure BF16 LoRA (fastest, zero 4-bit quantization noise).\n"
            "# A100 40GB: QLoRA NF4 (plenty of headroom). L4 24GB: QLoRA NF4 + BF16 embed/lm_head tables.\n"
            "PRECISION_FLAGS = ['--bf16-base'] if vram_gb >= 60 else ([] if vram_gb >= 35 else ['--bf16-tables'])\n"
            "print('Selected precision flags:', PRECISION_FLAGS or ['default QLoRA NF4'])\n\n"
            "cmd = [\n"
            "    sys.executable, str(BUNDLE / 'train_qwen35.py'), 'train',\n"
            "    '--train', str(BUNDLE / 'train_200.jsonl'),\n"
            "    '--dev', str(BUNDLE / 'dev_loss_3.jsonl'),\n"
            f"    '--expected-train-sha256', '{train_sha}',\n"
            "    '--rank', '16', '--cap', '1536', '--profile-one',\n"
            "    *PRECISION_FLAGS,\n"
            "]\n"
            "subprocess.run(cmd, check=True)\n"
        ),
        code(
            "# 5. Run Qwen3.5-9B LoRA/QLoRA fine-tuning (2 epochs, saves epoch-1 & epoch-2 adapters to Google Drive)\n"
            "import json, subprocess, sys\n\n"
            "LOCAL_RUN = Path('/content/work/run_v1')\n"
            "cmd = [\n"
            "    sys.executable, str(BUNDLE / 'train_qwen35.py'), 'train',\n"
            "    '--train', str(BUNDLE / 'train_200.jsonl'),\n"
            "    '--dev', str(BUNDLE / 'dev_loss_3.jsonl'),\n"
            f"    '--expected-train-sha256', '{train_sha}',\n"
            "    '--out', str(LOCAL_RUN),\n"
            "    '--rank', '16', '--accum', '8', '--epochs', '2', '--lr', '1e-4', '--cap', '1536',\n"
            "    *PRECISION_FLAGS,\n"
            "]\n"
            "subprocess.run(cmd, check=True)\n\n"
            "metrics = json.loads((LOCAL_RUN / 'metrics.json').read_text())\n"
            "print(json.dumps(metrics, indent=2))\n\n"
            "# Persist adapters & metrics to Google Drive immediately\n"
            "RUN_OUT.mkdir(parents=True, exist_ok=True)\n"
            "!cp -r /content/work/run_v1/* \"{RUN_OUT}/\"\n"
            "print('Saved adapters and metrics to:', RUN_OUT)\n"
        ),
        code(
            "# 6. Pick best epoch by dev_nll (default epoch-2 if improved) and merge LoRA into BF16 text checkpoint\n"
            "import gc, json, subprocess, sys, torch\n"
            "gc.collect(); torch.cuda.empty_cache()\n\n"
            "metrics = json.loads((RUN_OUT / 'metrics.json').read_text())\n"
            "best = min(metrics['epochs'], key=lambda e: e['dev_nll'] if e['dev_nll'] is not None else e['final_train_nll'])\n"
            "BEST_EPOCH = best['epoch']\n"
            "print(f'Selected best epoch: epoch-{BEST_EPOCH} (dev_nll={best[\"dev_nll\"]})')\n\n"
            "MERGED_DIR = Path('/content/work/merged_bf16')\n"
            "subprocess.run([\n"
            "    sys.executable, str(BUNDLE / 'train_qwen35.py'), 'merge',\n"
            "    '--adapter', str(RUN_OUT / f'epoch-{BEST_EPOCH}'),\n"
            "    '--out', str(MERGED_DIR),\n"
            "    '--device', 'cpu',\n"
            "], check=True)\n"
        ),
        code(
            "# 7. Convert merged BF16 checkpoint -> GGUF -> Q4_K_M (~6.6 GB) and copy to Google Drive\n"
            "import shutil\n"
            "!rm -rf /content/llama.cpp && git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp\n"
            "!pip -q install -r /content/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt\n"
            "!cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=OFF\n"
            "!cmake --build /content/llama.cpp/build --config Release -t llama-quantize -j\n\n"
            "!python /content/llama.cpp/convert_hf_to_gguf.py /content/work/merged_bf16 \\\n"
            "  --outfile /content/work/qwen3.5-9b-chess-coach-bf16.gguf --outtype bf16\n"
            "!/content/llama.cpp/build/bin/llama-quantize \\\n"
            "  /content/work/qwen3.5-9b-chess-coach-bf16.gguf \\\n"
            "  /content/work/qwen3.5-9b-chess-coach-Q4_K_M.gguf Q4_K_M\n\n"
            "GGUF_DST = RUN_OUT / 'qwen3.5-9b-chess-coach-Q4_K_M.gguf'\n"
            "shutil.copy2('/content/work/qwen3.5-9b-chess-coach-Q4_K_M.gguf', GGUF_DST)\n"
            "shutil.copy2(BUNDLE / 'Modelfile.ollama', RUN_OUT / 'Modelfile.ollama')\n"
            "!ls -lh \"{RUN_OUT}\"\n"
        ),
        md(
            "## Next steps on your Windows laptop (after downloading from Drive)\n\n"
            "1. Download `qwen3.5-9b-chess-coach-Q4_K_M.gguf` and `Modelfile.ollama` from `MyDrive/ChessCoach/runs/qwen35_9b_pilot200_v1/` into `C:\\Users\\praka\\Documents\\Chess Coach\\models\\chess_coach_v1\\`.\n"
            "2. Register in local Ollama:\n"
            "   ```powershell\n"
            "   cd 'C:\\Users\\praka\\Documents\\Chess Coach\\models\\chess_coach_v1'\n"
            "   ollama create chess-coach-qwen35:v1 -f Modelfile.ollama\n"
            "   ```\n"
            "3. Evaluate against the 21 unseen `split_42` dev positions (and compare with base `qwen3.5:9b`):\n"
            "   ```powershell\n"
            "   cd 'C:\\Users\\praka\\Documents\\Chess Coach'\n"
            "   .\\venv\\Scripts\\python.exe -B -m src.eval_ollama --model qwen3.5:9b --tag dev21_base\n"
            "   .\\venv\\Scripts\\python.exe -B -m src.eval_ollama --model chess-coach-qwen35:v1 --tag dev21_v1\n"
            "   ```\n"
            "4. Disconnect this Colab runtime (`Runtime -> Disconnect and delete runtime`) so you stop consuming Compute Units!\n"
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
        },
        "cells": cells,
    }


def build_bundle(dest: Path = BUNDLE_DIR) -> dict:
    # 1. Verify immutable 200-example training corpus
    train_src = TRAIN_DIR / "training_candidates.jsonl"
    train_manifest = json.loads((TRAIN_DIR / "manifest.json").read_bytes())
    train_sha = sha256_bytes(train_src)
    check(train_sha == train_manifest["sha256"], "train_200 SHA-256 mismatch")
    train_rows = read(train_src)
    train_audit = read(TRAIN_DIR / "audit.jsonl")
    check(len(train_rows) == len(train_audit) == 200, "expected 200 training rows")

    # 2. Load frozen split & external starter sets for strict leakage checks
    split = json.loads((OUT / "split_42/manifest.json").read_bytes())
    ext_sets, ext_hashes, _ = external(STARTER)
    check(ext_hashes == split["starter"], "starter hash changed")
    protected_keys = set.union(*ext_sets.values())

    train_groups = {r["group"] for r in train_rows}
    train_positions = {r["position"] for r in train_rows}
    train_uids = {a["uid"] for a in train_audit}
    check(len(train_groups) == 200 and len(train_positions) == 200, "duplicate train game/position")

    # 3. Collect all 21 clean dev positions from split_42['dev'] + 3 reviewed dev lessons
    delegated = read(BATCH_DIR / "delegated_review/decisions.jsonl")
    approved_dev_uids = {
        d["uid"] for d in delegated if d["split"] == "dev" and d["decision"] == "approve"
    }
    dec_map = decisions(BATCH_DIR)

    dev_eval_rows = []
    dev_loss_rows = []
    for uid, group, row, rec, why in collect(BATCH_DIR):
        if group != "dev" or why:
            continue
        check(uid in split["dev"], f"dev uid not in split_42: {uid}")
        r_keys = local_keys(row)
        check(not (r_keys & protected_keys), f"dev overlaps external starter: {uid}")
        pos = " ".join(row["fen"].split()[:4])
        check(row["game_id"] not in train_groups, f"dev game overlaps train: {uid}")
        check(pos not in train_positions, f"dev position overlaps train: {uid}")
        check(uid not in train_uids, f"dev uid overlaps train: {uid}")

        msgs = student_messages(rec)
        check(
            all(
                tok not in msgs[1]["content"]
                for tok in (uid, row["fen"], "primary_theme", "review_cue", "solution_uci", "commentary")
            ),
            f"prompt leak in dev {uid}",
        )
        dev_eval_rows.append(
            {
                "uid": uid,
                "group": row["game_id"],
                "position": pos,
                "primary_theme": row["primary_theme"],
                "side": row["side_to_move"],
                "prompt_sha256": digest(msgs),
                "messages": msgs,
                "schema": generate.shape(rec),
                "rec": rec,
            }
        )
        if uid in approved_dev_uids:
            answer = dec_map[uid]["answer"]
            errs = checks.verify(rec, answer)
            check(not errs, f"approved dev lesson failed checks: {uid} {errs}")
            dev_loss_rows.append(
                {
                    "group": row["game_id"],
                    "position": pos,
                    "messages": msgs
                    + [{"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
                }
            )

    check(len(dev_eval_rows) == 21, f"expected 21 clean dev positions, got {len(dev_eval_rows)}")
    check(len(dev_loss_rows) == 3, f"expected 3 reviewed dev lessons, got {len(dev_loss_rows)}")
    check(len({r["group"] for r in dev_eval_rows}) == 21, "duplicate dev games")
    check(len({r["position"] for r in dev_eval_rows}) == 21, "duplicate dev positions")

    # Verify train rows also have zero overlap with protected starter sets
    for a in train_audit:
        check(("game:" + a["game"]) not in protected_keys, f"train game in starter: {a['uid']}")
        check(("puzzle:" + a["uid"]) not in protected_keys, f"train uid in starter: {a['uid']}")

    # 4. Write clean self-contained bundle
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(train_src, dest / "train_200.jsonl")
    write(dest / "dev_loss_3.jsonl", dev_loss_rows)
    write(dest / "dev_eval_21.jsonl", dev_eval_rows)
    shutil.copy2(TRAIN_SCRIPT, dest / "train_qwen35.py")
    (dest / "Modelfile.ollama").write_text(MODELFILE_TEXT, encoding="utf-8")

    dev_loss_sha = sha256_bytes(dest / "dev_loss_3.jsonl")
    nb = make_notebook(train_sha=train_sha, dev_loss_sha=dev_loss_sha)
    (dest / "chess_coach_qwen35_colab.ipynb").write_text(
        json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "bundle_version": "colab_bundle_v1",
        "base_model": BASE,
        "revision": REVISION,
        "prompt_version": PROMPT_VERSION,
        "train_count": len(train_rows),
        "dev_loss_count": len(dev_loss_rows),
        "dev_eval_count": len(dev_eval_rows),
        "dev_eval_themes": dict(Counter(r["primary_theme"] for r in dev_eval_rows)),
        "holdout_protected": 50,
        "disjoint_verified": True,
        "training_started": False,
        "files": {
            name: sha256_bytes(dest / name)
            for name in (
                "train_200.jsonl",
                "dev_loss_3.jsonl",
                "dev_eval_21.jsonl",
                "train_qwen35.py",
                "Modelfile.ollama",
                "chess_coach_qwen35_colab.ipynb",
            )
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_bundle()
    print(json.dumps(info, indent=2))
