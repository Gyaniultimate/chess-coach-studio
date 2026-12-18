"""Regression tests for move lifecycle, grounded commentary and tactical checks."""
import json
import threading
import unittest
from unittest.mock import patch
import chess
from src import web_app as app
from src.review import read


class ApplicationRegression(unittest.TestCase):
    def test_black_undo_and_opponent_opening(self):
        session = app.ChessCoachSession()
        self.addCleanup(session.close)
        opening = session.new_game("black", "beginner")
        self.assertEqual(session.undo()["fen"], opening["fen"])
        self.assertEqual(session.state()["turn"], "black")
        move = next(iter(session.board.legal_moves))
        session.play_human_move(move.uci()[:2], move.uci()[2:])
        restored = session.undo()
        self.assertEqual(restored["fen"], opening["fen"])
        self.assertEqual(restored["turn"], "black")
        self.assertGreater(restored["generation"], opening["generation"])

    def test_delayed_reply_cannot_overwrite_reused_ply(self):
        session = app.ChessCoachSession.__new__(app.ChessCoachSession)
        session.lock, session.engine_lock, session.coach_lock = [threading.Lock() for _ in range(3)]
        session.generation, session.model = 1, "local"
        line = dict(score={"cp": 30}, bound=False, pv=["e2e4"])
        session.history = [dict(ply=1, fen_before=chess.STARTING_FEN, uci="e2e4",
                                best_packed=line, played_packed=line)]
        def delayed(*args):
            session.generation += 1
            session.history = [dict(ply=1, uci="d2d4")]
            return {}
        with patch.object(app, "coach_live_move", side_effect=delayed):
            with self.assertRaisesRegex(ValueError, "Position changed"):
                session.coach_ply(1, generation=1)
            with self.assertRaisesRegex(ValueError, "Expired"):
                session.coach_ply(1, generation=1)
        self.assertNotIn("coach", session.history[0])

    def test_both_sides_and_illegal_line(self):
        board = chess.Board()
        with patch.object(app, "call_ollama", side_effect=AssertionError):
            for san, reply, phrase in [("e4","e7e5","Black is e5"),("e5","g1f3","White is Nf3"),
                                       ("Nf3","b8c6","pawn on e5"),("Nc6","f1b5","White is Bb5"),
                                       ("Bb5","a7a6","knight on c6"),("a6","b5a4","from a7 to a6")]:
                move = board.parse_san(san)
                line = dict(score={"cp": 0}, bound=False, pv=[move.uci(), reply])
                out = app.coach_live_move(board, move, line, line, {}, "local")
                self.assertIn(phrase, out["text"])
                self.assertTrue(out["verified"])
                self.assertNotIn("pin", out["text"])
                board.push(move)
            with self.assertRaises(ValueError):
                app.coach_live_move(board, move, line, line, {}, "local")

    def test_engine_drift_blocks_model_and_scores(self):
        def probe(engine, board, nodes, k, move):
            return [dict(pv=[u], score={"cp": nodes if u == "e2e4" else 0},
                         iteration={"incomplete": False}, bound=False)
                    for u in ([move.uci()] if move else ["e2e4","d2d4"])]
        with patch.object(app, "search", side_effect=probe), patch.object(app, "pack", side_effect=lambda i,*args:i):
            rec = app.build_coaching_record(None, chess.Board(), chess.Move.from_uci("d2d4"), 100, 200)
        self.assertFalse(rec["contrast"]["reliable"])
        self.assertTrue(any("drift" in e for e in rec["issues"]))
        with patch.object(app, "call_ollama", side_effect=AssertionError):
            result = app.coach_tactical(rec, "local")
        self.assertFalse(result["verified"])
        self.assertIsNone(result["delta_cp"])

    def test_dev_deflections_rechecked(self):
        root = app.UI_FILE.parents[1] / "outputs"
        repaired = set()
        for row in read(root/"colab_bundle_v1/dev_eval_21.jsonl"):
            if row["primary_theme"] != "deflection":
                continue
            uid = row["uid"]
            item = json.loads((root/"dev_eval/dev21_v1"/(uid+".json")).read_bytes())
            rec = row["rec"]
            self.assertTrue(app.checks.verify(rec, item["raw"]))
            with patch.object(app, "call_ollama", return_value=item):
                result = app.coach_tactical(rec, "local")
            self.assertTrue(result["verified"] and result["repaired"])
            self.assertIsNotNone(result["delta_cp"])
            self.assertIn({"04fWN":"Kxd8", "037nc":"bxc3"}[uid], result["text"])
            repaired.add(uid)
        self.assertEqual(repaired, {"04fWN","037nc"})


    def test_immediate_mate_and_king_safety(self):
        for moves, mate, square in [("f3 e5 g4","Qh4#","h4"), ("e4 f6 d4 g5","Qh5#","h5")]:
            board = chess.Board()
            for san in moves.split():
                move = board.parse_san(san)
                if san.startswith("f"):
                    self.assertIn(square, app.opening_warning(board, move))
                reply = app.immediate_mate(board, move)
                board.push(move)
            self.assertEqual(board.san(reply), mate)
