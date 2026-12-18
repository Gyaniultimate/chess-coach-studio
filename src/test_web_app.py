"""Automated tests for the local Chess Coach web app backend."""

import unittest
from unittest.mock import patch

import chess

from src.balanced import student_messages
from src.web_app import (
    ChessCoachSession,
    build_coaching_record,
    classify_move,
    coach_live_move,
    coach_tactical,
    line_frames,
)


class WebAppTests(unittest.TestCase):
    def test_classify_move(self):
        self.assertEqual(classify_move({"cp": 50}, {"cp": 50}, True)["code"], "best")
        self.assertEqual(classify_move({"cp": 150}, {"cp": 135}, False)["code"], "excellent")
        self.assertEqual(classify_move({"cp": 150}, {"cp": 70}, False)["code"], "inaccuracy")
        self.assertEqual(classify_move({"cp": 200}, {"cp": 50}, False)["code"], "mistake")
        self.assertEqual(classify_move({"cp": 300}, {"cp": -100}, False)["code"], "blunder")
        self.assertEqual(classify_move({"mate": 2}, {"cp": 80}, False)["code"], "blunder")

    def test_line_frames(self):
        frames = line_frames(chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3"])
        self.assertEqual([f["san"] for f in frames], ["Start", "e4", "e5", "Nf3"])

    def test_session_play_undo_and_coaching_record(self):
        session = ChessCoachSession()
        try:
            st = session.new_game(color="white", level="beginner")
            self.assertEqual(st["turn"], "white")
            self.assertIn("e2", st["legal_moves"])

            # Play 1.e4 -> Stockfish replies immediately
            st2 = session.play_human_move("e2", "e4")
            self.assertEqual(len(st2["history"]), 2)
            self.assertEqual(st2["history"][0]["san"], "e4")
            self.assertEqual(st2["history"][1]["by"], "stockfish")
            self.assertEqual(st2["turn"], "white")

            # Illegal move rejected
            with self.assertRaises(ValueError):
                session.play_human_move("e2", "e5")

            # Undo returns cleanly to move 1
            st3 = session.undo()
            self.assertEqual(len(st3["history"]), 0)
            self.assertEqual(st3["fen"], chess.STARTING_FEN)

            # Build real board-evidence-1 coaching record from a live tactical position
            board = chess.Board("3q2k1/pp3p1p/2p1n1pP/3N4/8/3B4/PPP2PP1/4R1K1 w - - 2 24")
            played = board.parse_san("Nf6+")
            rec = build_coaching_record(session.coach_engine, board, played_move=played, nodes_low=30000, nodes_high=60000)
            msgs = student_messages(rec)
            self.assertEqual([m["role"] for m in msgs], ["system", "user"])
            self.assertIn("pieces_by_square", msgs[1]["content"])

            # Verify coach_tactical and coach_live_move compute delta_cp cleanly (no KeyError: 'bound')
            fake_tact = {
                "raw": '{"forcing_mechanism":["A1"],"pattern":"Remove the defender","blunder_contrast":["C1"],"commentary":["After {C1} the knight captures.","Play {A1} first."]}',
                "seconds": 0.1,
                "tokens": 20,
            }
            with patch("src.web_app.call_ollama", return_value=fake_tact):
                out_t = coach_tactical(rec, "mock-model")
                self.assertEqual(out_t["mode"], "tactical_coach")
                if rec["issues"]:
                    self.assertFalse(out_t["verified"])
                    self.assertIsNone(out_t["delta_cp"])
                    self.assertEqual(out_t["attempts"], 0)
                else:
                    self.assertIsNotNone(out_t["delta_cp"])

            b0 = chess.Board()
            m0 = b0.parse_san("e4")
            line0 = {"score": {"cp": 35}, "bound": False, "pv": ["e2e4", "e7e5"]}
            fake_live = {
                "raw": '{"pattern":"Central control","commentary":["White claims the center with e4.","Next develop the knights and bishops."]}',
                "seconds": 0.1,
                "tokens": 20,
            }
            with patch("src.web_app.call_ollama", return_value=fake_live):
                out_l = coach_live_move(b0, m0, line0, line0, classify_move(line0["score"], line0["score"], True), "mock-model")
                self.assertEqual(out_l["delta_cp"], 0)
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
