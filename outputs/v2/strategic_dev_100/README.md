# Strategic validation • 100 positions

Use only for development and model comparison. Keep these games and positions out of training. The 50-case external benchmark and the 21-case tactical development set remain separate. This set measures the five strategic modes, not the tactical JSON contract.

## Files and protocol

- dev_100.jsonl contains system, user and assistant messages for validation loss. Reference answers were written individually by the assistant after reviewing the board evidence. They are examples of acceptable answers. Other accurate explanations can be equally good.
- prompts_only.jsonl contains the same system and user messages without answers. For blind generation send just the messages field. Save one unassisted response per uid with model digest, settings and latency. Compare models with the same settings and order. Score any repaired or application-assisted responses separately.
- review.jsonl records the game, ply, mode and decision for each uid. Evidence paths are relative to outputs/v2. The source is the January 2013 Lichess rated standard archive described in outputs/v2/source.json. Position keys are the first four FEN fields. Prior splits were excluded by game and root. Shared opening history is possible.
- Copy score_template.csv for each evaluation. Keep model identities hidden during grading. The manifest and readback record checksums and tokenizer results.

## Grading

Give 2 factual points for an accurate, supported explanation, 1 for a sound core with a minor imprecision, 0 for a material error. Give 2 mode points for meeting both objectives below, 1 for meeting one, 0 for neither. Give 1 clarity point for concise, readable prose with unambiguous move references.

| Mode | First objective | Second objective |
|---|---|---|
| Analyst | Explain a distinct consequence for both candidates | Recognize the close scores and avoid claiming a forced winner |
| Hint | Identify the source of check | Guide the search using legal defenses without disclosing the move |
| Teacher | Explain a reusable principle | Connect it to this particular position |
| Coach | Explain the effect of the played move | Give a concrete next question, calculation or alternative |
| Commentator | Identify the played move and side | Describe a relevant change without inventing later play |

Flag a critical error for an illegal move, wrong side, invented tactic or forced line, confusion between played and hypothetical moves, or revealing a hint solution. A pass requires 4/5 or better, both factual points and no critical error. Report pass counts out of 20 and mean points separately per mode, plus critical-error totals. Average the five mode pass rates equally. Track timing separately. One case changes a mode rate by five percentage points.

Hints concern check evasions only. Analyst choices are the same top two moves within 30 centipawns at both 10k and 30k Stockfish node budgets. These are short searches, not definitive verdicts. The set tests single-position answers, not continuity across a full game. Repeated use for checkpoint selection makes it unsuitable as a fresh blind benchmark.
