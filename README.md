# ♟ Chess Coach Studio — Grounded Local AI Chess Coach (Qwen3.5-9B + Stockfish 19)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#4-how-to-recreate-results--run-locally)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-v2%20GGUF%20(5.29%20GiB)-FFD21E?logoColor=black)](https://huggingface.co/gyaniultimate1729/chess-coach-qwen35-9b-v2-gguf)
[![Engine](https://img.shields.io/badge/Engine-Stockfish%2019-202a2e)](#3-system-architecture--flowchart)
[![Tests](https://img.shields.io/badge/Tests-55%20Python%20%2B%20JS%20Passing-2ea44f)](#step-2-run-the-test-suite-55-python--js-ui-tests)

A **100% locally running, neuro-symbolic AI chess coach** that pairs **Stockfish 19**, deterministic **`python-chess`** board-fact extraction, and a fine-tuned **`Qwen3.5-9B` (`Q4_K_M`, 5.29 GiB)** running via Ollama on a consumer 8 GB GPU (~`1.22 s/move`).

Instead of letting an LLM hallucinate moves or evaluations from raw FEN strings, Stockfish calculates, `python-chess` extracts legal board geometry, the fine-tuned model communicates across **5 distinct coaching modes** (*Commentator, Coach, Teacher, Analyst, Hint*), and a deterministic verifier catches hallucinations before they reach the board.

<p align="center">
  <img src="docs/media/cinema_replay_demo.gif" alt="Chess Coach Studio — WCC 2026 Gukesh vs Sindarov Game 6 Cinema Replay" width="900" />
  <br />
  <em>PGN Review & Cinema Full Animation Replay on FIDE World Championship 2026 Game 6 (Gukesh D. vs. Javokhir Sindarov): sliding pieces, grade-specific landing FX (<code>★</code> Best, <code>?!</code> Inaccuracy, <code>?</code> Mistake, <code>??</code> Blunder), live Eval Bar, and grounded Qwen3.5-9B v2 commentary.</em>
</p>

---

## 1. Capabilities & Objective Benchmarks

### Five Grounded Communication Modes + Tactical Evidence Contract
| Mode | Purpose | Example Behavior |
|---|---|---|
| **🎙 Commentator** | Concise play-by-play broadcast | Describes captures, checks, checkmates, attacks, and key line openings in 1–2 sentences. |
| **🎓 Coach** | Actionable move feedback | Flags inaccuracies/mistakes/blunders, names concrete recaptures to calculate, and compares Stockfish's preferred line. |
| **📘 Teacher** | Reusable chess principles | Connects the played move to an explicit chess principle (development, central space, passed pawns, king safety). |
| **📊 Analyst** | Candidate move comparison | Compares top candidate plans side by side with engine scores and practical trade-offs. |
| **💡 Hint (No Spoilers)** | Guided discovery without leaks | Identifies the checking piece / active piece and legal defense categories with **0% answer-move leakage**. |

### Benchmark Results: Base vs. v1 vs. v2 vs. Safeguarded App
Evaluated on **100 frozen, game-disjoint strategic prompts** (`outputs/v2/strategic_dev_100/prompts_only.jsonl`; 20 per mode, 50 White / 50 Black; `temperature=0`, `seed=29`, `think=False`, single unassisted pass) and **21 unseen tactical puzzles** (`board-evidence-1` strict JSON). Full rubric scores, hashes, and verbatim comparisons are in **[COMPARISON.md](COMPARISON.md)**.

#### Strategic Benchmark (`strategic_dev_100` — Plain English, 5 Modes)
| Metric | Base `qwen3.5:9b` (Raw) | `chess-coach-qwen35:v1` (Raw) | **`chess-coach-qwen35:v2` (Raw)** | **`v2` + Deterministic Safeguards** |
|---|---:|---:|---:|---:|
| **Passed / 100** | 26 / 100 | 13 / 100 | **80 / 100** | **94 / 100** *(effective)* |
| **Mean Rubric Score (/5)** | 2.72 | 2.03 | **4.56** | — |
| **Critical Hallucinations** | 60 / 100 | 72 / 100 | **15 / 100** | **1 / 100** *(14/15 caught, 0 false pos)* |
| **Hint Solution Leaks** | 0 / 20 | 1 / 20 | **0 / 20** | **0 / 20** |
| **Analyst / Hint / Teacher / Coach / Commentator** | 1 / 12 / 5 / 1 / 7 | 2 / 3 / 1 / 4 / 3 | **17 / 15 / 17 / 15 / 16** | — |
| **Median Latency (RTX 4070 Laptop 8 GB)** | 4.12 s | 1.45 s | **1.22 s** (`p95 1.75 s`) | **~1.22 s** (`<1 ms` verifier) |

#### Tactical Benchmark (`dev21` — Structured `board-evidence-1` JSON, Single Shot)
| Model | Passed / 21 | Valid JSON Schema | Median Latency | Note |
|---|---:|---:|---:|---|
| Base `qwen3.5:9b` | 2 / 21 (9.5%) | 21 / 21 | 5.41 s | Hallucinates forced moves & slots |
| **`chess-coach-qwen35:v1`** | **15 / 21 (71.4%)** | 21 / 21 | **3.92 s** | Preserved in Ollama for tactical `Auto` mode |
| `chess-coach-qwen35:v2` | 11 / 21 (52.4%) | 21 / 21 | 3.96 s | +43 pts over Base; -4 vs v1 due to 18% tactical mix |

> **Key engineering insight:** Tactical-only fine-tuning in `v1` caused a **50% strategic regression** (`26/100 → 13/100`). Training `v2` fresh from `Qwen/Qwen3.5-9B@c2022362` on the mode-balanced 1,100-row `release_v2` dataset with dual-validation epoch selection pushed strategic accuracy **6.2× higher (`80/100`)**, while deterministic `python-chess` safeguards caught **14/15** remaining critical errors (`94/100` effective).

### Side-by-Side Example (`SV024` — Knight Check `Ne4+`, 3 Legal King Moves)
- **Base `qwen3.5:9b` (`Fail · Critical`):** *"You have three legal moves to get your King out of danger: move it to **f1, g1, or f2**."* *(Illegal squares — actual legal moves are `Kf3`, `Ke3`, `Ke1`.)*
- **`chess-coach-qwen35:v1` (`Fail · Critical`):** *"You can **block the check with the queen or the rook**, or move the king to a safe square."* *(Impossible — you cannot block a knight check.)*
- **`chess-coach-qwen35:v2` (`5/5 · Pass`):** *"You cannot block the check from the knight on e4. Here the king must move, with 3 safe squares available. Pick the square that keeps the king closest to its defenders."*

---

## 2. Chess Coach Studio Web App & Features

Start the local web application (offline single-file SPA backed by Stockfish 19 + local Ollama):

```powershell
.\venv\Scripts\python.exe -B -m src.web_app --port 8765
# Open http://127.0.0.1:8765
```

### Tab 1 — ♟ Play Stockfish 19
- **7 playing strengths:** `Beginner (~900)` through `Max (Stockfish 19)` using dual engines (strength-limited opponent + full-strength coach).
- **Sub-200 ms responsive play:** Parallelized Stockfish move + grading (`~154 ms` warm `/api/move`), `0 ms` optimistic human piece glide, deliberate `320 ms` visible Stockfish sliding animation (including castling rooks), live Eval Bar, and clickable **Best (A) / Played (C)** variation replay.
- **Hot-swappable models & modes:** Switch live between `chess-coach-qwen35:v2`, `chess-coach-qwen35:v1`, and `qwen3.5:9b`, and choose `Auto`, `Commentator`, `Coach`, `Teacher`, `Analyst`, or no-spoiler `Hint`.

![Play Stockfish Studio](docs/media/play_studio.png)

### Tab 2 — 📜 PGN Game Review + 🎬 Cinema Full Animation Replay
- **Upload `.pgn` files, paste PGN movetext, or click 🏆 Load WCC Game 6** (bundled FIDE World Championship 2026 Game 6: Gukesh D. vs. Javokhir Sindarov).
- **Live background analysis:** Non-blocking `"Hold tight!"` progress bar + percentage + Stop button; completed moves stream in live so you can start reviewing immediately.
- **On-demand 4-perspective inspector:** Click **🎙 Commentator · 🎓 Coach · 📘 Teacher · 📊 Analyst** on any move to view or generate and cache that perspective on the fly.
- **🎬 Full Animation Replay (`Space` / `←` / `→`):** Auto-plays the full game at `0.65× / 1.0× / 1.6×` with flashing Cinema Spotlight commentary and distinct landing animations per move grade (`★` emerald dual-ring + board glow for **Best Move**, `?!` dashed amber halo for **Inaccuracy**, `?` orange impact + card nudge for **Mistake**, `??` crimson double-shockwave + board shake + extended dwell for **Blunder**).
- **One-click exports:** Download complete move-by-move commentary as **Markdown (`.md`)** or **Annotated PGN (`.pgn`)**.

![PGN Cinema Replay](docs/media/pgn_cinema_replay.png)

### Tab 3 — 🔍 FEN Position Analyzer
- Paste any legal FEN (or click **Use Play Board FEN** / **Sample Tactical FEN**) for deep **Stockfish 19 MultiPV (Top 3 candidate lines)** with clickable move-by-move board replay, Eval Bar, all 4 grounded perspectives (**Analyst, Coach, Teacher, Hint**), and **Markdown export (`.md`)**.

![FEN Position Analyzer](docs/media/fen_analyzer.png)

### Standalone CLI Game Commentator
Commentate any `.pgn` file directly from the terminal:
```powershell
.\venv\Scripts\python.exe -B -u -m src.commentate_pgn Data/gukesh_sindarov_wcc2026_g6.pgn --model chess-coach-qwen35:v2 --mode broadcast --out outputs/v2/gukesh_sindarov_g6_v2.md
```

---

## 3. System Architecture & Flowchart

Chess Coach Studio enforces strict **neuro-symbolic separation**: the LLM never calculates tactics or invents board state — it only verbalizes verified `python-chess` + Stockfish facts, and every reply passes deterministic post-verification before display. See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full API specs and concurrency details.

```mermaid
flowchart TD
    UI["web_ui.html (Single-File Offline SPA)<br/>Play Stockfish | PGN Review + Cinema Replay | FEN Analyzer"]
    HTTP["web_app.py (ThreadingHTTPServer @ 127.0.0.1:8765)"]
    SESSION["ChessCoachSession<br/>(generation guard, engine_lock, opp_lock, coach_lock)"]
    PGN["PgnReviewManager (studio_analysis.py)<br/>Background worker + live progress + MD/PGN export"]
    FEN["analyze_fen_position (studio_analysis.py)<br/>MultiPV Top-3 + 4 perspectives"]
    SF_OPP["Stockfish 19 (Opponent)<br/>UCI_LimitStrength + INFO_SCORE"]
    SF_COACH["Stockfish 19 (Full-Strength Coach)<br/>Move Grading + MultiPV + Drift Check"]
    STRAT["strategic.py + strategic_live.py<br/>Board Features -> Prompt JSON -> Verifier -> Safe Fallback"]
    TACT["src/coach/* (facts, generate, checks)<br/>board-evidence-1 JSON + Slot Verification"]
    OLLAMA["Local Ollama (127.0.0.1:11434)<br/>chess-coach-qwen35:v2 | chess-coach-qwen35:v1 | qwen3.5:9b"]

    UI <-->|"REST JSON + Downloads"| HTTP
    HTTP --> SESSION
    SESSION --> SF_OPP
    SESSION --> SF_COACH
    SESSION --> PGN
    SESSION --> FEN
    SESSION --> STRAT
    SESSION --> TACT
    PGN --> SF_COACH
    PGN --> STRAT
    FEN --> SF_COACH
    FEN --> STRAT
    STRAT <--> OLLAMA
    TACT <--> OLLAMA
```

### Deterministic Verification Boundary (`src/strategic_live.py`)
Every plain-English LLM response is verified in `<1 ms` against `python-chess`:
- **Hint leak guard:** Forbids any legal check-evasion SAN (in check) or hidden best move SAN (non-check), plus impossible defense categories (e.g., suggesting blocking a knight check).
- **Geometry & board-fact checks:** Verifies check/opened-line geometry (`file` vs `rank` vs `diagonal`), piece-on-square claims, central-control squares, passed-pawn claims, vacated-square self-references, and both false and missed checkmate announcements.
- **Guaranteed fallback:** Any failed check swaps cleanly to `deterministic_strategic_fallback()` (labeled `✓ Verified fallback` in the UI), reducing critical hallucinations from `15/100` to `1/100` with `0` false positives.

---

## 4. How to Recreate Results & Run Locally

### Prerequisites
- **Python 3.11+**, **Node.js 18+** (for UI regression tests)
- **Stockfish 19** binary (download from [stockfishchess.org](https://stockfishchess.org/download/) and place inside `engines/`, e.g. `engines/stockfish/stockfish-windows-x86-64-avx2.exe` — auto-discovered by `src/test_stockfish.py`)
- **Ollama** ([ollama.com](https://ollama.com)) with `qwen3.5:9b` (base) and/or your fine-tuned `chess-coach-qwen35:v2`

### Step 1: Clone & Install Dependencies
```powershell
git clone https://github.com/Gyaniultimate/chess-coach-studio.git
cd chess-coach-studio
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 2: Pull the Fine-Tuned v2 Model Weights from Hugging Face
The quantized **`chess-coach-qwen35:v2`** weights (`5.29 GiB` `Q4_K_M` GGUF) are hosted on Hugging Face at **[gyaniultimate1729/chess-coach-qwen35-9b-v2-gguf](https://huggingface.co/gyaniultimate1729/chess-coach-qwen35-9b-v2-gguf)**.

**Option A — One-line Ollama pull (fastest):**
```powershell
ollama pull hf.co/gyaniultimate1729/chess-coach-qwen35-9b-v2-gguf:Q4_K_M
```

**Option B — Register with the exact `chess-coach-qwen35:v2` tag & `Modelfile.v2.ollama`:**
```powershell
# Download qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf into models/chess_coach_v2/
curl -L -o models\chess_coach_v2\qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf https://huggingface.co/gyaniultimate1729/chess-coach-qwen35-9b-v2-gguf/resolve/main/qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf
cd models\chess_coach_v2
ollama create chess-coach-qwen35:v2 -f Modelfile.v2.ollama
```

### Step 3: Run the Test Suite (55 Python + JS UI Tests)
```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s src -q
node src/test_web_ui.cjs
```

### Step 4: Launch Chess Coach Studio
```powershell
.\venv\Scripts\python.exe -B -m src.web_app --port 8765
# Open http://127.0.0.1:8765 and select chess-coach-qwen35:v2 (or hf.co/...:Q4_K_M)
```

### Step 5 (Optional): Reproduce Model v2 Training From Scratch on Google Colab (A100)
Everything required to reproduce `chess-coach-qwen35:v2` from `Qwen/Qwen3.5-9B@c2022362` (exact `1,100`-row balanced dataset, dual-validation `100`-row strategic + `3`-row tactical dev sets, standalone trainer with 20-step auto-resume, and `llama.cpp` `Q4_K_M` GGUF export) is bundled in `outputs/colab_bundle_v2/`:
1. Upload `outputs/colab_bundle_v2/` to Google Drive at `MyDrive/ChessCoach/colab_bundle_v2/`.
2. Open `outputs/colab_bundle_v2/chess_coach_qwen35_v2_colab.ipynb` in Google Colab on an **A100 GPU** runtime (`~35–55 min`, `~14.5–18 GiB` peak VRAM).
3. Run all 5 cells to verify dataset SHA-256 (`9dbc4f3aa11ba38092c039b83b568ab4e2d8cff6fd09f81299886d7b75e4a925`), train 3 epochs (`r=16, alpha=32, lr=8e-5, accum=16, seed=42`), auto-select the best epoch via combined validation NLL (`0.7 * strategic + 0.3 * tactical`), merge to BF16, and quantize to `qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf` (`5.29 GiB`).

### Step 6: Reproduce Benchmarks (`Base` vs. `v1` vs. `v2`)
```powershell
# Print saved Base vs v1 vs v2 comparison table immediately
.\venv\Scripts\python.exe -B -m src.eval_v2_suite --model chess-coach-qwen35:v2 --tag v2 --compare-only

# Run fresh raw inference on unseen tactical dev21 + frozen strategic_dev_100
.\venv\Scripts\python.exe -B -u -m src.eval_v2_suite --model chess-coach-qwen35:v2 --tag v2_repro

# Rebuild strategic rubric report from manual.tsv
.\venv\Scripts\python.exe -B -m src.strategic_scores_any --dir outputs/v2/strategic_v2
```

---

## Repository Structure

```text
├── README.md                                 # Project overview, benchmarks & setup guide
├── ARCHITECTURE.md                           # Detailed web app & neuro-symbolic architecture
├── COMPARISON.md                             # Objective Base vs v1 vs v2 benchmark report
├── requirements.txt                          # Minimal Python runtime dependencies
├── Data/
│   └── gukesh_sindarov_wcc2026_g6.pgn        # Sample WCC 2026 Game 6 PGN
├── docs/media/                               # Live Studio screenshots & Cinema Replay GIF
├── models/chess_coach_v2/                    # Training metrics.json, run.json, Modelfile.v2.ollama
├── outputs/
│   ├── colab_bundle_v2/                      # Self-contained v2 Colab training & GGUF export bundle
│   ├── dev_eval/                             # Saved dev21 tactical benchmark summaries
│   └── v2/
│       ├── release_v2/                       # Balanced 1,100-row v2 training set & manifest
│       ├── strategic_dev_100/                # Frozen 100-prompt strategic validation benchmark
│       ├── strategic_{base,v1,v2}/           # Graded summaries, scores.csv, manual.tsv, v2 review.html
│       └── gukesh_sindarov_g6_v2.md          # Sample full-game CLI commentary output
└── src/
    ├── web_app.py                            # Local HTTP server & Stockfish/Ollama session manager
    ├── web_ui.html                           # Offline single-file Studio UI (3 tabs + Cinema Replay)
    ├── studio_analysis.py                    # PGN Review job manager, FEN MultiPV analyzer, exports
    ├── strategic.py                          # Deterministic board & positional feature extractor
    ├── strategic_live.py                     # 5-mode prompt builder, verifier & safe fallback
    ├── commentate_pgn.py                     # Standalone CLI PGN game commentator
    ├── train_qwen35_v2.py                    # Mixed-format BF16 LoRA / QLoRA trainer & BF16 merger
    ├── colab_prep_v2.py                      # Reproducible v2 Colab bundle builder
    ├── eval_v2_suite.py                      # Unified Base vs v1 vs v2 evaluation harness
    ├── coach/                                # Original board-evidence-1 tactical schema & checks
    └── test_*.py, test_web_ui.cjs            # 55 Python unit tests + JS UI regression tests
```
