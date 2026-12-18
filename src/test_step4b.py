import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chess.engine
from src.analysis import Ledger, alternative, analyse
from src.puzzle_validation import validate
from src.splits import local_keys, partition


class PilotTests(unittest.TestCase):
    @patch("src.analysis.search")
    def test_resume(self, search):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"cache.db"
            engine = Mock()
            board = chess.Board()
            result = [dict(iteration={}, score=chess.engine.PovScore(chess.engine.Cp(50), True),
                           pv=[board.parse_san("e4")])]
            search.side_effect = [result, KeyboardInterrupt(), result, result]
            first = Ledger(path, engine, {})
            first.probe(board, True, 90000)
            with self.assertRaises(KeyboardInterrupt):
                first.probe(board, True, 180000)
            first.db.close()
            second = Ledger(path, engine, {})
            try:
                second.probe(board, True, 90000)
                second.probe(board, True, 180000)
                second.probe(board, False, 180000)
                self.assertEqual((second.calls, second.hits), (2, 1))
            finally:
                second.db.close()

    def test_overlap(self):
        rows = validate()[0][:5]
        train, dev, blocked = partition(rows, {"holdout": local_keys(rows[0])}, 42)
        self.assertIn(rows[0]["puzzle_id"], blocked)
        self.assertTrue(set(train).isdisjoint(dev))
        self.assertEqual(len(train + dev), 4)

    def test_transposition(self):
        from src.splits import keys
        a = keys(chess.Board(), None, None, [["Nf3", "d5", "d4"]])
        b = keys(chess.Board(), None, None, [["d4", "d5", "Nf3"]])
        self.assertEqual(len(a & b), 2)

    def test_origin(self):
        b = chess.Board()
        ranked = [dict(pv=["e2e4"]), dict(pv=["d2d4"])]
        self.assertEqual(alternative(b, ranked, "c4")[1], "specified")
        self.assertEqual(alternative(b, ranked, played="Nf3")[1], "played")
        self.assertEqual(alternative(b, ranked)[1], "runner-up")

    def test_retry_and_suppression(self):
        def fake(board, side, budget, k=1, move=None):
            moves = [move] if move else list(board.legal_moves)[:k]
            return [dict(pv=[m.uci()], score={"cp": budget//100}, bound=False) for m in moves]
        r = analyse(fake, validate()[0][0])
        self.assertEqual(len(r["rounds"]), 3)
        self.assertTrue(r["issues"])
        self.assertIsNone(r["choice_cp"])

    def test_bound_isolation(self):
        from src.analysis import evaluate
        def line(value, bound=False):
            return dict(score={"cp": value}, bound=bound, pv=["e2e4"])
        probe = dict(before=line(0), after=line(200), ranked=[line(200), line(0, True)],
                     A=line(200), C=line(-20))
        result = evaluate(dict(rounds=[probe, probe]))
        self.assertEqual(result["previous_cp"], 200)
        self.assertEqual(result["choice_cp"], 220)
        self.assertIsNone(result["sharpness_cp"])
