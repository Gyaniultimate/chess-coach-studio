"""Unit tests for PGN complete-game review manager and FEN deep analyzer."""

import threading
import time
import unittest

import chess
import chess.engine

from src.analysis import OPTIONS
from src.studio_analysis import PgnReviewManager, analyze_fen_position, parse_pgn_text
from src.test_stockfish import engine_path


SAMPLE_SHORT_PGN = """[Event "Test Match"]
[White "Player A"]
[Black "Player B"]
[Result "*"]

1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 *
"""


class StudioAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = chess.engine.SimpleEngine.popen_uci(str(engine_path()), timeout=60)
        cls.engine.configure(OPTIONS)
        cls.engine_lock = threading.RLock()
        cls.coach_lock = threading.Lock()

    @classmethod
    def tearDownClass(cls):
        cls.engine.quit()

    def test_parse_pgn_text_valid_and_invalid(self):
        parsed = parse_pgn_text(SAMPLE_SHORT_PGN)
        self.assertEqual(len(parsed["moves"]), 8)
        self.assertEqual(parsed["moves"][0]["move_label"], "1. e4")
        self.assertEqual(parsed["moves"][1]["move_label"], "1... c5")
        self.assertEqual(parsed["headers"]["White"], "Player A")
        with self.assertRaises(ValueError):
            parse_pgn_text("")
        with self.assertRaises(ValueError):
            parse_pgn_text("   ")

    def test_pgn_manager_lifecycle_perspectives_and_exports(self):
        mgr = PgnReviewManager()
        st = mgr.start(
            SAMPLE_SHORT_PGN,
            model="chess-coach-qwen35:v2",
            preset="broadcast",
            engine=self.engine,
            engine_lock=self.engine_lock,
            coach_lock=self.coach_lock,
            nodes=10000,
            call_model=False,
        )
        job_id = st["job_id"]
        deadline = time.time() + 20
        while st["status"] == "running" and time.time() < deadline:
            time.sleep(0.1)
            st = mgr.status(job_id)
        self.assertEqual(st["status"], "done")
        self.assertEqual(st["done_plies"], 8)
        self.assertEqual(st["pct"], 100.0)

        # On-demand perspective (analyst) on ply 5
        persp = mgr.get_or_compute_perspective(
            job_id,
            ply=5,
            style="analyst",
            model="chess-coach-qwen35:v2",
            engine=self.engine,
            engine_lock=self.engine_lock,
            coach_lock=self.coach_lock,
            call_model=False,
        )
        self.assertTrue(persp["note"]["verified"])
        self.assertIn("analyst", persp["move"]["notes"])

        md = mgr.export_markdown(job_id)
        self.assertIn("Player A vs. Player B", md)
        self.assertIn("3. d4", md)
        self.assertIn("**Analyst**", md)

        ann_pgn = mgr.export_annotated_pgn(job_id)
        self.assertIn("{ [", ann_pgn)
        self.assertIn("Commentator:", ann_pgn)
        self.assertIn("1. e4", ann_pgn)

    def test_fen_analyzer_multipv_perspectives_and_errors(self):
        fen = "r2q1rk1/pp2nppp/3p4/3P1b2/2P2R2/1N1B3P/PP2Q1P1/R5K1 b - - 0 18"
        res = analyze_fen_position(
            fen,
            model="chess-coach-qwen35:v2",
            engine=self.engine,
            engine_lock=self.engine_lock,
            coach_lock=self.coach_lock,
            nodes=15000,
            include_hint=True,
            call_model=False,
        )
        self.assertFalse(res["game_over"])
        self.assertEqual(res["turn"], "black")
        self.assertGreaterEqual(len(res["candidates"]), 2)
        for key in ("analyst", "coach", "teacher", "hint"):
            self.assertIn(key, res["notes"])
            self.assertTrue(res["notes"][key]["verified"])
        self.assertIn("# FEN Position Analysis", res["export_md"])

        # Invalid FEN raises ValueError
        with self.assertRaises(ValueError):
            analyze_fen_position(
                "not a valid fen",
                model="chess-coach-qwen35:v2",
                engine=self.engine,
                engine_lock=self.engine_lock,
                coach_lock=self.coach_lock,
                call_model=False,
            )


if __name__ == "__main__":
    unittest.main()
