# Objective Model & System Comparison — Base vs. v1 vs. v2

*Last updated: 2026-12-19*  
*Local inference hardware: Windows laptop, NVIDIA RTX 4070 Laptop GPU (8 GB VRAM), 16 GB RAM, Ollama (`temperature=0`, `seed=29`, `num_ctx=4096`, `think=False`)*  
*Important note: Tactical (`board-evidence-1` JSON) and Strategic (`strategic_dev_100` plain English) benchmarks use different scoring methodologies and are reported separately, as are raw model outputs vs. application outputs with deterministic safeguards.*

---

## 1. Model Lineage & Training Configuration

| Property | Base (`qwen3.5:9b`) | Model v1 (`chess-coach-qwen35:v1`) | Model v2 (`chess-coach-qwen35:v2`) |
|---|---|---|---|
| **Ollama Digest** | `56671c2ab938` | `1a5ea3fd485a` (preserved) | `aa159097945d` |
| **Base Checkpoint** | `Qwen/Qwen3.5-9B` | `Qwen/Qwen3.5-9B@c2022362` (fresh) | `Qwen/Qwen3.5-9B@c2022362` (fresh — NOT continued from v1) |
| **Training Dataset** | None | `release_v1`: 200 tactical JSON rows (`116 W / 84 B`) | `release_v2`: 1,100 rows (`200` tactical JSON + `180×5` strategic plain English, exact `550 W / 550 B`) |
| **Dataset SHA-256** | — | `36cce201...` | `9dbc4f3aa11ba38092c039b83b568ab4e2d8cff6fd09f81299886d7b75e4a925` |
| **LoRA Setup** | — | `r=16, alpha=32, dropout=0.05`, all 248 text linears (`43.3M` trainable) | `r=16, alpha=32, dropout=0.05`, all 248 text linears (`43.3M` trainable) |
| **Training Hardware** | — | Colab A100-SXM4-80GB (BF16 LoRA, `18.03 GiB` peak) | Colab A100-SXM4-40GB (QLoRA NF4, `14.45 GiB` peak, `53.3 min`) |
| **LR / Schedule / Epochs** | — | `1e-4`, cosine, 2 epochs (**Epoch 1** selected) | `8e-5`, cosine (`6%` warmup), `accum=16`, 3 epochs (**Epoch 1** selected) |
| **GGUF Export** | Ollama official (`6.6 GB`) | BF16 merge → `Q4_K_M` (`5.29 GiB`) | BF16 merge → `Q4_K_M` (`5.29 GiB`) |

### v2 Dual-Validation Training Curve (`models/chess_coach_v2/metrics.json`)

| Epoch | Mean Train NLL | Strategic Dev NLL (100 rows) | Tactical Dev NLL (3 rows) | Combined Dev NLL (`0.7S + 0.3T`) | Decision |
|---:|---:|---:|---:|---:|---|
| 0 (Base) | — | 2.3788 | 1.4253 | 2.0928 | Baseline |
| **1** | **0.7675** | **2.2653** | **0.7673** | **1.8159** | **Selected (Best)** |
| 2 | 0.1895 | 2.4572 | 0.7631 | 1.9490 | Overfitting on strategic dev |
| 3 | 0.1308 | 2.7116 | 0.7782 | 2.1316 | Overfitting on strategic dev |

---

## 2. Strategic Benchmark (`strategic_dev_100` — 5 Plain-English Modes)

- **Protocol:** 100 frozen, game-disjoint prompts (`prompts_only.jsonl`, SHA-256 `5ed5b80f...`; 20 per mode, 50 White / 50 Black), identical Ollama settings (`temperature=0, seed=29, num_ctx=4096, num_predict=420, think=False`), single unassisted pass, manually graded against `python-chess` facts using `outputs/v2/strategic_dev_100/README.md` (`Facts 0–2`, `Mode 0–2`, `Clarity 0–1`; Pass requires `total >= 4`, `Facts == 2`, and `Critical == N`).
- **Artifacts:**
  - Base: `outputs/v2/strategic_base/summary.json` (`scores.csv` SHA-256 `043a4822...`)
  - v1: `outputs/v2/strategic_v1/summary.json` (`scores.csv` SHA-256 `4446f34e...`)
  - v2: `outputs/v2/strategic_v2/summary.json` (`scores.csv` SHA-256 `bffb00c9...`)

### Overall Comparison (Raw Models vs. Complete App with Safeguards)

| Metric | Base `qwen3.5:9b` (Raw) | `chess-coach-qwen35:v1` (Raw) | `chess-coach-qwen35:v2` (Raw) | `v2` + Deterministic Safeguards (`src/strategic_live.py`) | v2 Acceptance Target |
|---|---:|---:|---:|---:|---:|
| **Passed / 100** | 26 / 100 | 13 / 100 | **80 / 100** | **94 / 100** *(effective)* | ≥ 65 / 100 ✓ |
| **Mean Rubric Score (/5)** | 2.72 | 2.03 | **4.56** | — | — |
| **Full Factual Credit (2/2)** | 26 / 100 | 14 / 100 | **80 / 100** | **94 / 100** *(0 false pos)* | — |
| **Full Mode Credit (2/2)** | 29 / 100 | 8 / 100 | **94 / 100** | — | — |
| **Critical Errors** | 60 / 100 | 72 / 100 | **15 / 100** | **1 / 100** *(14/15 caught)* | ≤ 15 / 100 ✓ |
| **Hint Solution Leaks** | 0 / 20 | 1 / 20 | **0 / 20** | **0 / 20** | 0 / 20 ✓ |
| **Median Latency (RTX 4070)** | 4.12 s | 1.45 s | **1.22 s** | **~1.22 s** (`<1 ms` check) | ≤ 4.5 s ✓ |
| **p95 Latency** | 28.78 s | 3.47 s | **1.75 s** | **~1.75 s** | — |

### Per-Mode Strategic Breakdown (Raw Models, 20 Prompts Each)

| Mode | Base `qwen3.5:9b` | `chess-coach-qwen35:v1` | **`chess-coach-qwen35:v2`** | Delta (`v2 − Base`) | Delta (`v2 − v1`) | Target |
|---|---:|---:|---:|---:|---:|---:|
| **Analyst** | 1/20 (1.80/5, 17 crit) | 2/20 (1.60/5, 17 crit) | **17/20** (4.65/5, 2 crit) | **+16** | **+15** | ≥ 12/20 ✓ |
| **Hint** | 12/20 (3.70/5, 6 crit) | 3/20 (2.25/5, 15 crit) | **15/20** (4.35/5, 5 crit) | **+3** | **+12** | ≥ 12/20 ✓ |
| **Teacher** | 5/20 (2.25/5, 13 crit) | 1/20 (1.90/5, 13 crit) | **17/20** (4.55/5, 3 crit) | **+12** | **+16** | ≥ 12/20 ✓ |
| **Coach** | 1/20 (2.00/5, 18 crit) | 4/20 (2.15/5, 13 crit) | **15/20** (4.65/5, 1 crit) | **+14** | **+11** | ≥ 12/20 ✓ |
| **Commentator** | 7/20 (3.85/5, 6 crit) | 3/20 (2.25/5, 14 crit) | **16/20** (4.60/5, 4 crit) | **+9** | **+13** | ≥ 12/20 ✓ |
| **Total** | **26/100** | **13/100** | **80/100** | **+54** | **+67** | **≥ 65/100 ✓** |

**Key takeaway:** Tactical-only fine-tuning in `v1` caused a **50% strategic regression** (`26/100 → 13/100`). Training `v2` fresh from the base checkpoint on the mode-balanced `release_v2` dataset lifted raw strategic pass rate **6.2× over v1** and **3.1× over Base** (`80/100`), and adding deterministic `python-chess` verification caught **14 of the 15** remaining critical errors (mostly check/opened-line geometry labels) with **0 false positives**.

---

## 3. Tactical Benchmark (`dev21` — `board-evidence-1` Structured JSON)

- **Protocol:** 21 unseen tactical puzzles (`outputs/colab_bundle_v1/dev_eval_21.jsonl`), strict JSON schema + automated `src/coach/checks.py` verification, single attempt, no repair.
- **Artifacts:** `outputs/dev_eval/dev21_base/summary.json`, `dev21_v1/summary.json`, `dev21_v2/summary.json`.

| Metric | Base `qwen3.5:9b` | **`chess-coach-qwen35:v1`** | `chess-coach-qwen35:v2` | v2 Acceptance Target |
|---|---:|---:|---:|---:|
| **Passed / 21** | 2 / 21 (9.5%) | **15 / 21 (71.4%)** | 11 / 21 (52.4%) | ≥ 15 / 21 ✗ |
| **Valid JSON Schema** | 21 / 21 | 21 / 21 | **21 / 21** | 21 / 21 ✓ |
| **Median Latency** | 5.41 s | **3.92 s** | 3.96 s | ≤ 4.5 s ✓ |
| **Pin / Fork / Smothered / Clearance / Quiet** | 0 / 0 / 0 / 2 / 0 | **4 / 5 / 2 / 3 / 1** | 4 / 2 / 2 / 2 / 1 | — |
| **Top Failure Mode** | `only move` (12), missing evidence slots (7) | `double check` (2), `mention {A8}` (2) | `avoid claiming an only move without legal evidence` (5) | — |

*(Historical reference: `chess-coach-qwen35:v1` also scored `41/50` (`82%`, `50/50` schema, `6.32 s` median) on the external 50 tactical holdout `outputs/dev_eval/external50_v1/summary.json`. That holdout is frozen and was not used for training or model selection.)*

**Honest trade-off:** Because `release_v2` diluted tactical JSON from `100%` of training rows (in `v1`) to `18.2%` (`200/1,100`), raw single-shot tactical `dev21` dropped by 4 examples (`15/21 → 11/21`, though still `+9` over Base's `2/21`). Therefore `chess-coach-qwen35:v1` is preserved as the default for the `Auto` tactical JSON path, while `chess-coach-qwen35:v2` powers the 5 strategic modes, PGN Review, and FEN Analyzer.

---

## 4. Verbatim Side-by-Side Examples (`strategic_dev_100`)

### `SV001` — Analyst (Compare `Be3` vs `c4`, close scores)
- **Base (`3/5`, Fail):** *"White has two viable options: Be3 or c4... The engine evaluation suggests c4 is the stronger choice over Be3."* (Ignores close-score uncertainty; misreads second search.)
- **v1 (`2/5`, Critical):** *"...Be3 develops the bishop and guards the knight on d4, but it blocks the queen's diagonal. The pawn move c4 opens the queen's diagonal and attacks the knight, so it is the better choice."* (Hallucinates that `c4` attacks a knight.)
- **v2 (`5/5`, Pass):** *"With Be3, White develops the bishop from c1 to e3 and supports the pawn on f2 and the knight on d4. Alternatively, c4 controls d5 in the center. Both searches rate these candidates closely, leaving a practical choice of plan."*

### `SV024` — Hint (Knight check `Ne4+`, 3 legal king moves, cannot block)
- **Base (`2/5`, Critical):** *"You have three legal moves to get your King out of danger: move it to f1, g1, or f2."* (Wrong/illegal squares — actual legal moves are `Kf3`, `Ke3`, `Ke1`!)
- **v1 (`2/5`, Critical):** *"You can block the check with the queen or the rook, or move the king to a safe square."* (Impossible — you cannot block a knight check!)
- **v2 (`5/5`, Pass):** *"You cannot block the check from the knight on e4. Here the king must move, with 3 safe squares available. Pick the square that keeps the king closest to its defenders."* (100% accurate, zero SAN leakage.)

### `SV050` — Teacher (`Bc4` played; Stockfish `stronger_line: ["Nf3", "Qb6"]`)
- **Base (`0/5`, Critical):** Confuses `"stronger_line":["Nf3","Qb6"]` as Black's replies and speculates about typos in the prompt JSON.
- **v1 (`3/5`, Critical):** *"leaves the bishop loose to the knight on c6."* (False — `Nc6` cannot capture on `c4`!)
- **v2 (`5/5`, Pass):** *"White's Bc4 develops the bishop from f1 to c4 and attacks the pawn on e6. Developing minor pieces toward active squares builds coordination before launching an attack. Compare this with Stockfish's choice Nf3, where Black can reply Qb6."*

### `SV073` — Coach (`22... Nd5` attacking `c3`/`e3`, `Nxd5` legal capture)
- **Base (`2/5`, Critical):** Claims the knight is loose to the `b3` pawn (White's pawn is on `b2`, Black's pawn is on `b3`!) and claims *"White could have captured with Nxd5, but Black chose to develop actively instead."*
- **v1 (`2/5`, Critical):** Invents game history *"After 21.Rd2"* (actual move was `22. Na5`) and lists illegal knight squares (`d4, e4, e5`).
- **v2 (`5/5`, Pass):** *"Black's Nd5 attacks both the knight on c3 and the pawn on e3 and clears f6 so the bishop on e7 reaches h4 along the diagonal. Start by calculating the recapture Nxd5 before relying on the knight, and check which lines White could still use against your king."*

---

## 5. Live Full-Game Test & Roadmap for v3

- **Live World Championship Game 6 Test (`data/gukesh_sindarov_wcc2026_g6.pgn`, 50 plies, `outputs/v2/gukesh_sindarov_g6_v2.md`):**
  - `chess-coach-qwen35:v2` generated `49/50` direct LLM outputs (`1` safeguard fallback on `22... Rc8`) in `64 s` total (`~0.9–1.3 s/move` warm), accurately flagging every turning point (`16... Bd5`, `21. Qe2`, `22. Rde1`, `23. Qg4`, `24. Re2`) with legal Stockfish alternatives.
  - **Remaining v2 weaknesses observed on live GM play:**
    1. Over-applies `"brings the <piece> off the back rank"` to pieces starting on ranks 3–6 (e.g. `6... Nd5`, `15. Ne4`, `16. Bf4`).
    2. Occasional free-form second-clause slips (attributing an opponent recapture to the mover on `14... d4`, or over-relying on template phrasing).
    3. Single-ply scope without multi-move narrative context (e.g., naming `13... Rxf3` a positional exchange sacrifice).
- **Recommended v3 improvements:**
  1. **2× tactical up-weighting** (`400` tactical JSON + `900` strategic rows) to recover `≥ 15/21` on `dev21` while keeping `≥ 80/100` strategic in one unified model.
  2. **Explicit `check_line` & `origin_is_back_rank` fields** in the prompt JSON to eliminate the remaining line-geometry and back-rank errors at the model level.
  3. **Fresh blind strategic holdout** (since `strategic_dev_100` was used for v2 epoch selection) and multi-ply game-phase context for narrative commentary.
