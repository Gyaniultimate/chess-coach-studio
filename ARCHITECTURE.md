# Chess Coach Studio — System Architecture

*Last updated: 2026-12-19*  
*Workspace: `C:\Users\praka\Documents\Chess Coach`*

## 1. Architectural Principles

Chess Coach Studio enforces strict separation of responsibilities so the language model never invents board state, legal moves, or engine evaluations:

| Layer | Component | Responsibility |
|---|---|---|
| **Calculation & Evaluation** | Stockfish 19 (`chess.engine.SimpleEngine`, UCI) | Move ranking, MultiPV candidate lines, centipawn/mate scores, stability/drift checks (`low` vs `high` node budgets) |
| **Ground-Truth Board State** | `python-chess` (`src/coach/facts.py`, `src/strategic.py`) | Legal moves, captures, checks, checkmates, attacks/defenses, line openings, pawn structure, king cover, check-evasion counts |
| **Natural Language Layer** | Local Ollama (`chess-coach-qwen35:v2`, `chess-coach-qwen35:v1`, `qwen3.5:9b`) | Turning structured board/engine JSON into grounded explanations across 5 communication modes or structured tactical JSON |
| **Deterministic Verification** | `src/coach/checks.py` (tactical JSON) & `src/strategic_live.py` (plain-English modes) | Post-generation fact/geometry/leakage verification + guaranteed board-verified fallback when the LLM slips |
| **Interactive Studio UI** | `src/web_app.py` (HTTP/JSON server) + `src/web_ui.html` (offline single-file SPA) | Play Stockfish, PGN Game Review (background job + progress bar + multi-perspective inspector + exports), and FEN Position Analyzer |

---

## 2. High-Level System Diagram

```mermaid
flowchart TD
    UI["web_ui.html (Single-File Offline SPA)<br/>Tabs: Play Stockfish | PGN Review | FEN Analyzer"]
    HTTP["web_app.py (ThreadingHTTPServer @ 127.0.0.1:8765)"]
    SESSION["ChessCoachSession<br/>(lock, engine_lock, coach_lock, generation)"]
    PGN["PgnReviewManager (studio_analysis.py)<br/>Background daemon worker + per-move cache"]
    FEN["analyze_fen_position (studio_analysis.py)<br/>MultiPV top-3 + 4 perspectives"]
    SF_OPP["Stockfish 19 (Opponent Engine)<br/>UCI_LimitStrength / Skill Level"]
    SF_COACH["Stockfish 19 (Full-Strength Coach Engine)<br/>Single-PV / MultiPV + Low/High Drift Check"]
    STRAT["src/strategic.py + src/strategic_live.py<br/>Feature Extraction + Verifier + Safe Fallback"]
    TACT["src/coach/* (facts, generate, checks)<br/>board-evidence-1 JSON + Repair/Retry"]
    OLLAMA["Local Ollama (127.0.0.1:11434)<br/>chess-coach-qwen35:v2 | chess-coach-qwen35:v1 | qwen3.5:9b"]

    UI <-->|"REST JSON + File Downloads"| HTTP
    HTTP --> SESSION
    SESSION --> SF_OPP
    SESSION --> SF_COACH
    SESSION --> PGN
    SESSION --> FEN
    SESSION --> TACT
    SESSION --> STRAT
    PGN --> SF_COACH
    PGN --> STRAT
    FEN --> SF_COACH
    FEN --> STRAT
    TACT <--> OLLAMA
    STRAT <--> OLLAMA
```

---

## 3. Workspace Modes & Data Flows

### 3.1 Tab 1 — Play Stockfish (`activeTab === 'play'`)
- **Dual Stockfish engines:**
  - `self.opp_engine` plays at user-selected strength (`Beginner ~900` through `Max Stockfish 19`).
  - `self.coach_engine` always analyzes at full strength (`70k`–`140k` nodes) to grade moves (`Best Move`, `Excellent`, `Good`, `Inaccuracy`, `Mistake`, `Blunder`, `Allows mate`, `Uncertain`).
- **Generation counter (`self.generation`):** Incremented on every `New Game` and `Undo` so delayed Ollama responses from an abandoned game/branch can never overwrite the active move history.
- **Coaching routing (`POST /api/coach`):**
  - **`style="auto"` (default, preserves v1 behavior):**
    - Immediate mate-in-one blunders and early `f2/f7` diagonal warnings use deterministic safety messages.
    - Confirmed tactical mistakes/blunders (where low/high searches agree with zero drift) route to `coach_tactical()` (`board-evidence-1` JSON schema, up to 2 attempts + deterministic capture-slot repair).
    - Quiet/opening/uncertain moves use `coach_live_move()` (instant deterministic `Board + Stockfish` facts).
  - **`style in {"commentator", "coach", "teacher", "analyst"}`:**
    - Extracts board evidence via `src/strategic.py` (`features()`), attaches Stockfish `stronger_line` (when `loss_cp >= 45`) or `possible_reply` (or top-2 candidates for `analyst`), queries the selected Ollama model via `src/strategic_live.py`, runs `verify_strategic_output()`, and falls back to `deterministic_strategic_fallback()` if any check fails.
- **Hints (`POST /api/hint`):**
  - `style="hint"` routes to `coach_strategic("hint", ...)` with zero-spoiler enforcement (forbids revealing legal check evasions or the best move SAN).
  - `style="analyst"` compares top-2 Stockfish candidates on the current board.
  - `style="auto"` preserves the original tactical candidate check.

### 3.2 Tab 2 — PGN Game Review (`activeTab === 'pgn'`)
- **Upload / Input:** Accepts `.pgn` file uploads, pasted PGN movetext, or 1-click sample (`GET /api/pgn/sample` → `data/gukesh_sindarov_wcc2026_g6.pgn`).
- **Asynchronous background execution (`PgnReviewManager`):**
  - `POST /api/pgn/start` immediately parses & validates all legal mainline plies (`parse_pgn_text`, max 300 plies), pre-populates pre/post FENs so the board is immediately interactive, cancels any prior running PGN job, and launches a daemon worker thread.
  - Supports presets: `broadcast` (`commentator` on clean moves, `coach` when `loss_cp >= 45`), `full` (`commentator` + `coach` + `analyst` on every ply), or any single mode.
  - Frontend polls `GET /api/pgn/status?job_id=...` every `1.1 s` to render the live `"Hold tight!"` progress bar, percentage, active move, and streaming graded move list.
  - `POST /api/pgn/cancel` halts the worker cleanly while keeping already-analyzed moves inspectable and downloadable.
- **On-demand perspective switching (`POST /api/pgn/perspective`):**
  - Clicking **Commentator / Coach / Teacher / Analyst** on any ply returns cached output immediately or computes and caches the missing perspective using the ply's cached Stockfish scores.
- **Exports (`GET /api/pgn/download?job_id=...&format=md|pgn`):**
  - `.md`: Structured game report with headers, per-ply White-POV eval, grade, Stockfish best move, and all computed perspectives.
  - `.pgn`: Standard PGN with `{ [eval] (Grade) Commentator: ... Coach: ... }` comments embedded on every ply.

### 3.3 Tab 3 — FEN Position Analyzer (`activeTab === 'fen'`)
- `POST /api/fen/analyze` validates the FEN via `chess.Board(fen)` (`is_valid()` + game-over handling).
- Runs Stockfish 19 MultiPV (`k = min(3, legal_moves)`, `100k` nodes) to extract the top 3 lines with clickable move-by-move replay frames and White-POV eval bar.
- Generates 4 grounded perspectives (`analyst`, `coach`, `teacher`, `hint`) via `coach_strategic()` plus structural features via `src/strategic.py` and a downloadable Markdown report (`export_md`).

---

## 4. Deterministic Verification & Safeguard Boundary

`src/strategic_live.py::verify_strategic_output()` enforces board truthfulness on every plain-English LLM output before display:

| Check Category | Modes Checked | What It Catches |
|---|---|---|
| **Hint Solution Leakage** | `hint` | Any legal check-evasion SAN (in check) or hidden best-move SAN (non-check) |
| **Impossible Defense Category** | `hint` (in check) | Suggesting `block`, `capture`, or `king move` when `python-chess` shows `0` legal moves in that category |
| **Check & Opened-Line Geometry** | `hint`, `analyst`, `commentator`, `coach`, `teacher` | Calling a diagonal check a file/rank, a knight check a rank/file, or an opened diagonal a file/rank |
| **Knight-Check Blocking** | `commentator`, `coach`, `teacher` | Claiming a capture "blocks" a knight check |
| **Piece & Square Locations** | `commentator`, `coach`, `teacher` | `<piece> on <sq>` claims verified against both pre-move and post-move boards |
| **Central Control Claims** | `commentator`, `coach`, `teacher` | `controls <sq> in the center` verified against `b_after.attacks(move.to_square)` |
| **Passed-Pawn & Back-Rank Claims** | `commentator`, `coach`, `teacher` | Calling a blocked/guarded pawn "passed", or saying a move onto rank 1/8 brings a piece "off the back rank" |
| **False Checkmate Claims** | `commentator`, `coach`, `teacher` | `#` or `"checkmate"` when `not b_after.is_checkmate()` |

When any check fails (or Ollama is unreachable), `deterministic_strategic_fallback()` returns a 100% board-verified plain-English explanation and tags `fallback: true` so the UI displays **`✓ Verified fallback`** instead of **`✓ Grounded LLM`**.

---

## 5. HTTP API Contract (`src/web_app.py`)

| Method & Endpoint | Purpose |
|---|---|
| `GET /` | Serves `src/web_ui.html` fresh from disk (`Cache-Control: no-store`) |
| `GET /api/status` | Engine name, installed Ollama models, supported styles, strength levels, active Play state |
| `POST /api/new` | Starts a new Play Stockfish game (`color`, `level`, `model`), increments `generation` |
| `POST /api/move` | Plays human move (`from`, `to`, `promotion`), grades it, and plays Stockfish reply |
| `POST /api/undo` | Undoes back to the human's previous turn, increments `generation` |
| `POST /api/coach` | Coaches a ply (`ply`, `model`, `style`, `force_tactical`, `generation`) |
| `POST /api/hint` | Hints on current live board (`model`, `style`) |
| `GET /api/pgn/sample` | Returns bundled sample PGN (`data/gukesh_sindarov_wcc2026_g6.pgn`) |
| `POST /api/pgn/start` | Starts background PGN commentary job (`pgn`, `model`, `preset`, `nodes`) |
| `GET /api/pgn/status?job_id=...` | Live job progress (`status`, `done_plies`, `total_plies`, `pct`, `current_move`, `moves`) |
| `POST /api/pgn/cancel` | Cancels an active PGN job (`job_id`) |
| `POST /api/pgn/perspective` | Returns cached or on-demand perspective (`job_id`, `ply`, `style`, `model`) |
| `GET /api/pgn/download?job_id=...&format=md\|pgn` | Streams downloadable `.md` or annotated `.pgn` attachment |
| `POST /api/fen/analyze` | MultiPV top-3 Stockfish + 4-perspective grounded FEN analysis (`fen`, `model`, `nodes`, `include_hint`) |

---

## 6. Concurrency, Model Coexistence & Module Map

- **Thread safety:** `ThreadingHTTPServer` serves concurrent browser requests; `self.lock` guards Play state, `self.engine_lock` (RLock) serializes UCI calls to `self.coach_engine`, `self.coach_lock` serializes heavy coaching/Ollama sequences so live play, PGN worker, and FEN requests never corrupt engine state, and `PgnReviewManager.lock` guards PGN job snapshots (retaining the latest 6 jobs in memory).
- **Side-by-side v1 / v2 coexistence:** Both `chess-coach-qwen35:v1` (`1a5ea3fd485a`) and `chess-coach-qwen35:v2` (`aa159097945d`) remain installed in local Ollama and selectable in `#modelSelect`. Play mode defaults to `v1` for `Auto` tactical JSON compatibility; switching to **PGN Review** or **FEN Analyzer** auto-selects `v2` when installed.
- **Core source files:**
  - `src/web_app.py` — HTTP server, `ChessCoachSession`, Play Stockfish & tactical coaching routes
  - `src/web_ui.html` — Offline single-file UI (SVG Staunton board, Eval Bar, 3 workspace tabs, variation replay, progress bars, downloads)
  - `src/studio_analysis.py` — `PgnReviewManager`, `parse_pgn_text`, `analyze_fen_position`, Markdown/PGN exporters
  - `src/strategic_live.py` — 5-mode prompt builder, Ollama caller, `verify_strategic_output`, `deterministic_strategic_fallback`
  - `src/strategic.py` — Deterministic board/feature extractor (`features`, `structure`, `label`)
  - `src/commentate_pgn.py` — Standalone CLI runner for move-by-move PGN commentary
  - `src/test_studio_analysis.py`, `src/test_strategic_live.py`, `src/test_v2_pipeline.py`, `src/test_app_regression.py`, `src/test_web_ui.cjs` — Automated verification (`54` Python tests + JS UI test)
