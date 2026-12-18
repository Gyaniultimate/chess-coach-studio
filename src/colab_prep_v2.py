"""Build self-contained Google Colab v2 training bundle (outputs/colab_bundle_v2).

Preserves outputs/colab_bundle_v1/ and outputs/v2/release_1000/ untouched.
"""

import hashlib
import json
import shutil
from pathlib import Path

from .preflight import REV as REVISION
from .puzzle_validation import ROOT, check
from .review import read
from .splits import OUT, STARTER, external

BASE = "Qwen/Qwen3.5-9B"
REL_V2 = OUT / "v2/release_v2"
SDEV_DIR = OUT / "v2/strategic_dev_100"
V1_BUNDLE = OUT / "colab_bundle_v1"
BUNDLE_V2 = OUT / "colab_bundle_v2"
TRAIN_SCRIPT = ROOT / "src/train_qwen35_v2.py"

MODELFILE_V2 = """# Ollama Modelfile for fine-tuned Qwen3.5-9B Chess Coach v2
# Register alongside v1 (without removing v1):
#   ollama create chess-coach-qwen35:v2 -f Modelfile.v2.ollama
FROM ./qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER temperature 0
PARAMETER num_ctx 4096
"""


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_v2_notebook(train_sha: str, sdev_sha: str, tdev_sha: str) -> dict:
    def md(s: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}

    def code(s: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(keepends=True)}

    cells = [
        md(
            "# Chess Coach v2 — Qwen3.5-9B Mixed-Format Training & Ollama GGUF Export\n\n"
            f"- **Base checkpoint:** `{BASE}` (`{REVISION[:8]}`, text-only `Qwen3_5ForCausalLM`, starting fresh from base — NOT continued from v1)\n"
            "- **Training set:** `1,100` balanced rows (`200` tactical JSON + `180` each of Analyst, Hint, Teacher, Coach, Commentator; exact `550 W / 550 B`)\n"
            "- **Dual validation:** `100` strategic dev rows (per-mode NLL) + `3` tactical dev rows (regression guard)\n"
            "- **Recommended runtime:** Colab **A100-80GB** (pure BF16 LoRA + `flash-linear-attention`, ~30–40 min total, ~5–8 CUs)\n"
        ),
        code(
            "# 1. Verify GPU/RAM, mount Drive, and check bundle checksums\n"
            "import hashlib, subprocess, sys, torch\n"
            "from pathlib import Path\n"
            "from google.colab import drive\n\n"
            "assert torch.cuda.is_available(), 'Switch Runtime -> Change runtime type -> A100 GPU!'\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30\n"
            "print(f'GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB VRAM) | BF16: {torch.cuda.is_bf16_supported()}')\n"
            "print(subprocess.check_output(['free', '-h']).decode())\n\n"
            "drive.mount('/content/drive')\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive/ChessCoach')\n"
            "BUNDLE = DRIVE_ROOT / 'colab_bundle_v2'\n"
            "RUN_OUT = DRIVE_ROOT / 'runs/qwen35_9b_v2'\n\n"
            f"assert hashlib.sha256((BUNDLE / 'train_v2.jsonl').read_bytes()).hexdigest() == '{train_sha}'\n"
            f"assert hashlib.sha256((BUNDLE / 'dev_strategic_100.jsonl').read_bytes()).hexdigest() == '{sdev_sha}'\n"
            f"assert hashlib.sha256((BUNDLE / 'dev_tactical_3.jsonl').read_bytes()).hexdigest() == '{tdev_sha}'\n"
            "print('All v2 bundle checksums verified OK:', BUNDLE)\n"
        ),
        code(
            "# 2. Install pinned deps + flash-linear-attention (57x speedup for Qwen3.5!) and run CPU smoke test\n"
            "import subprocess, sys\n\n"
            "def run_stream(cmd, env=None):\n"
            "    print('>>>', ' '.join(map(str, cmd)), flush=True)\n"
            "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n"
            "    for line in p.stdout:\n"
            "        print(line, end='', flush=True)\n"
            "    rc = p.wait()\n"
            "    if rc != 0:\n"
            "        raise RuntimeError(f'Failed ({rc}): {cmd}')\n\n"
            "run_stream([\n"
            "    sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',\n"
            "    'transformers>=5.5.0,<6.0.0', 'peft>=0.19.0,<1.0.0',\n"
            "    'bitsandbytes>=0.51.0', 'accelerate>=1.16.0', 'safetensors', 'huggingface_hub',\n"
            "    'flash-linear-attention',\n"
            "])\n"
            "run_stream([sys.executable, '-u', str(BUNDLE / 'train_qwen35_v2.py'), 'smoke'])\n"
        ),
        code(
            "# 3. Profile ONE step on longest example (1,420 tokens) to confirm speed & VRAM\n"
            "# Pure BF16 LoRA peaks at ~18.1 GiB -> fits easily on A100-40GB/80GB and is ~2.5-3x faster than QLoRA NF4\n"
            "PRECISION_FLAGS = ['--bf16-base'] if vram_gb >= 35 else ['--bf16-tables']\n"
            "print('Precision flags:', PRECISION_FLAGS)\n"
            "run_stream([\n"
            "    sys.executable, '-u', str(BUNDLE / 'train_qwen35_v2.py'), 'train',\n"
            "    '--train', str(BUNDLE / 'train_v2.jsonl'),\n"
            "    '--dev-strategic', str(BUNDLE / 'dev_strategic_100.jsonl'),\n"
            "    '--dev-tactical', str(BUNDLE / 'dev_tactical_3.jsonl'),\n"
            f"    '--expected-train-sha256', '{train_sha}',\n"
            "    '--rank', '16', '--cap', '1536', '--profile-one', *PRECISION_FLAGS,\n"
            "])\n"
        ),
        code(
            "# 4. Train Qwen3.5-9B v2 (3 epochs, lr=8e-5, accum=16, auto-resumable every 20 steps, mirrored to Drive)\n"
            "import json, shutil\n"
            "LOCAL_RUN = Path('/content/work/run_v2')\n"
            "if LOCAL_RUN.exists():\n"
            "    shutil.rmtree(LOCAL_RUN)\n"
            "run_stream([\n"
            "    sys.executable, '-u', str(BUNDLE / 'train_qwen35_v2.py'), 'train',\n"
            "    '--train', str(BUNDLE / 'train_v2.jsonl'),\n"
            "    '--dev-strategic', str(BUNDLE / 'dev_strategic_100.jsonl'),\n"
            "    '--dev-tactical', str(BUNDLE / 'dev_tactical_3.jsonl'),\n"
            f"    '--expected-train-sha256', '{train_sha}',\n"
            "    '--out', str(LOCAL_RUN),\n"
            "    '--drive-mirror', str(RUN_OUT),\n"
            "    '--auto-resume', '--save-steps', '20',\n"
            "    '--rank', '16', '--accum', '16', '--epochs', '3', '--lr', '8e-5', '--cap', '1536', *PRECISION_FLAGS,\n"
            "])\n"
            "metrics = json.loads((RUN_OUT / 'metrics.json').read_text())\n"
            "print('BEST EPOCH:', metrics['best_epoch'], 'combined_dev_nll:', metrics['best_combined_dev_nll'])\n"
        ),
        code(
            "# 5. Merge best epoch adapter into BF16 text checkpoint (in CPU RAM), convert to GGUF Q4_K_M, save to Drive\n"
            "import gc, json, os, shutil, torch\n"
            "gc.collect(); torch.cuda.empty_cache()\n\n"
            "metrics = json.loads((RUN_OUT / 'metrics.json').read_text())\n"
            "best_ep = metrics['best_epoch']\n"
            "MERGED = Path('/content/work/merged_v2_bf16')\n"
            "if MERGED.exists(): shutil.rmtree(MERGED)\n\n"
            "run_stream([\n"
            "    sys.executable, '-u', str(BUNDLE / 'train_qwen35_v2.py'), 'merge',\n"
            "    '--adapter', str(RUN_OUT / f'epoch-{best_ep}'),\n"
            "    '--out', str(MERGED), '--device', 'cpu',\n"
            "])\n\n"
            "LLAMA = Path('/content/llama.cpp')\n"
            "if not (LLAMA / 'build/bin/llama-quantize').exists():\n"
            "    if LLAMA.exists(): shutil.rmtree(LLAMA)\n"
            "    run_stream(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp', str(LLAMA)])\n"
            "    run_stream([sys.executable, '-m', 'pip', 'install', '-q', 'gguf', 'sentencepiece', 'protobuf'])\n"
            "    run_stream(['cmake', '-S', str(LLAMA), '-B', str(LLAMA / 'build'), '-DGGML_CUDA=OFF'])\n"
            "    run_stream(['cmake', '--build', str(LLAMA / 'build'), '--config', 'Release', '-t', 'llama-quantize', '-j'])\n\n"
            "env = os.environ.copy()\n"
            "env['PYTHONPATH'] = '/content/llama.cpp/gguf-py:' + env.get('PYTHONPATH', '')\n"
            "BF16_GGUF = Path('/content/work/qwen3.5-9b-chess-coach-v2-bf16.gguf')\n"
            "Q4_GGUF = Path('/content/work/qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf')\n"
            "run_stream([sys.executable, str(LLAMA / 'convert_hf_to_gguf.py'), str(MERGED), '--outfile', str(BF16_GGUF), '--outtype', 'bf16'], env=env)\n"
            "run_stream([str(LLAMA / 'build/bin/llama-quantize'), str(BF16_GGUF), str(Q4_GGUF), 'Q4_K_M'])\n\n"
            "dst = RUN_OUT / 'qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf'\n"
            "shutil.copy2(Q4_GGUF, dst)\n"
            "shutil.copy2(BUNDLE / 'Modelfile.v2.ollama', RUN_OUT / 'Modelfile.v2.ollama')\n"
            "print(f'DONE! Saved {dst} ({dst.stat().st_size / 2**30:.2f} GiB) | best_epoch={best_ep}')\n"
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


def build_bundle_v2(dest: Path = BUNDLE_V2) -> dict:
    train_src = REL_V2 / "train_v2.jsonl"
    sdev_src = SDEV_DIR / "dev_100.jsonl"
    tdev_src = V1_BUNDLE / "dev_loss_3.jsonl"
    train_rows = read(train_src)
    sdev_rows = read(sdev_src)
    tdev_rows = read(tdev_src)
    dev21_rows = read(V1_BUNDLE / "dev_eval_21.jsonl")

    check(len(train_rows) == 1100, "expected 1100 train_v2 rows")
    check(len(sdev_rows) == 100, "expected 100 strategic dev rows")
    check(len(tdev_rows) == 3, "expected 3 tactical dev rows")

    # Strict disjointness check across all splits + starter holdout
    t_groups = {r["group"] for r in train_rows}
    t_pos = {r["position"] for r in train_rows}
    for name, other in (("strategic_dev_100", sdev_rows), ("tactical_dev_3", tdev_rows), ("dev_eval_21", dev21_rows)):
        check(not (t_groups & {r["group"] for r in other}), f"game overlap with {name}")
        check(not (t_pos & {r["position"] for r in other}), f"position overlap with {name}")
    ext_sets, _, _ = external(STARTER)
    holdout = ext_sets["holdout"]
    check(not any("game:" + g in holdout for g in t_groups), "holdout game leak")
    check(not any("fen:" + p in holdout for p in t_pos), "holdout position leak")

    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(train_src, dest / "train_v2.jsonl")
    shutil.copy2(sdev_src, dest / "dev_strategic_100.jsonl")
    shutil.copy2(tdev_src, dest / "dev_tactical_3.jsonl")
    shutil.copy2(TRAIN_SCRIPT, dest / "train_qwen35_v2.py")
    (dest / "Modelfile.v2.ollama").write_text(MODELFILE_V2, encoding="utf-8")

    train_sha = sha256_file(dest / "train_v2.jsonl")
    sdev_sha = sha256_file(dest / "dev_strategic_100.jsonl")
    tdev_sha = sha256_file(dest / "dev_tactical_3.jsonl")
    nb = make_v2_notebook(train_sha, sdev_sha, tdev_sha)
    (dest / "chess_coach_qwen35_v2_colab.ipynb").write_text(
        json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "bundle_version": "colab_bundle_v2",
        "base_model": BASE,
        "revision": REVISION,
        "train_from": "original_base_checkpoint",
        "train_count": len(train_rows),
        "dev_strategic_count": len(sdev_rows),
        "dev_tactical_count": len(tdev_rows),
        "holdout_protected": 50,
        "disjoint_verified": True,
        "training_started": False,
        "recommended_hyperparams": {
            "mode": "bf16_lora_on_a100_80gb",
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "lr": 8e-5,
            "epochs": 3,
            "accum": 16,
            "cap": 1536,
            "seed": 42,
            "optim": "adamw8",
        },
        "files": {
            n: sha256_file(dest / n)
            for n in (
                "train_v2.jsonl",
                "dev_strategic_100.jsonl",
                "dev_tactical_3.jsonl",
                "train_qwen35_v2.py",
                "Modelfile.v2.ollama",
                "chess_coach_qwen35_v2_colab.ipynb",
            )
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build_bundle_v2()
