"""Unit tests for live strategic 5-mode coaching and deterministic verification."""

import unittest
import chess

from src.strategic_live import (
    STRATEGIC_MODES,
    build_live_payload,
    coach_strategic,
    deterministic_strategic_fallback,
    verify_strategic_output,
)


class StrategicLiveTests(unittest.TestCase):
    def test_hint_check_catches_leak_and_wrong_line(self):
        # Qa5+ checking Ke1 along a5-e1 diagonal (SV029)
        board = chess.Board("r3k2r/1p1b1ppp/P3pn2/q2p4/5P2/P2QP2P/2P3P1/RN2K1NR w KQkq - 1 14")
        _, payload = build_live_payload("hint", board)
        # Good hint passes
        good = "Trace the diagonal from the checking queen on a5. Compare interposing a piece with moving the king."
        self.assertEqual(verify_strategic_output("hint", payload, board, good), [])
        # Wrong line geometry caught
        bad_line = "Trace the a-file from the checking queen on a5 along the a-file. Compare interposing with moving the king."
        errs = verify_strategic_output("hint", payload, board, bad_line)
        self.assertTrue(any("wrong check line" in e for e in errs))
        # Legal SAN leakage caught
        leak = "The queen on a5 checks along the diagonal; play Bd2 or c3 to block."
        errs2 = verify_strategic_output("hint", payload, board, leak)
        self.assertTrue(any("leaked" in e for e in errs2))

    def test_knight_check_cannot_be_blocked_or_along_rank(self):
        board = chess.Board("r1bq3r/npppnQ1p/p2k1p2/2bB4/5p2/1PN1P1P1/P1PP1P1P/R3K1NR w KQ - 4 12")
        move = board.parse_san("Ne4+")
        _, payload = build_live_payload("commentator", board, move=move)
        bad = "White's Ne4+ gives check to the king on d6 along the fourth rank."
        errs = verify_strategic_output("commentator", payload, board, bad)
        self.assertTrue(any("knight check" in e for e in errs))

    def test_blocked_pawn_not_passed(self):
        # SV056: Black plays c6 while White has pawn on c5
        board = chess.Board("8/2p5/4pk2/2P4p/4K2P/5P2/8/8 b - - 0 45")
        move = board.parse_san("c6")
        _, payload = build_live_payload("teacher", board, move=move)
        bad = "With c6, Black advances an isolated passed pawn to c6."
        errs = verify_strategic_output("teacher", payload, board, bad)
        self.assertTrue(any("not passed" in e for e in errs))

    def test_all_five_modes_deterministic_fallback_passes_verification(self):
        board = chess.Board("r1bqkbnr/pp1ppp1p/2n3p1/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 0 5")
        m1 = board.parse_san("Be3")
        m2 = board.parse_san("c4")
        best_pk = {"pv": [m1.uci(), "Bg7"], "score": {"cp": 47}}
        alt_pk = {"pv": [m2.uci(), "Bg7"], "score": {"cp": 37}}
        for mode in STRATEGIC_MODES:
            res = coach_strategic(
                mode, board, "chess-coach-qwen35:v2",
                move=m1, best_packed=best_pk, played_packed=best_pk, alt_packed=alt_pk,
                call_model=False,
            )
            self.assertTrue(res["verified"])
            self.assertTrue(len(res["text"]) > 20)
            _, payload = build_live_payload(
                mode, board, move=m1, best_packed=best_pk, played_packed=best_pk, alt_packed=alt_pk
            )
            self.assertEqual(verify_strategic_output(mode, payload, board, res["text"]), [])

    def test_checkmate_forwarded_enforced_and_commentator_omits_stronger_line(self):
        # Fool's mate: 1. f3 e5 2. g4 Qh4#
        board = chess.Board()
        for u in ("f2f3", "e7e5", "g2g4"):
            board.push_uci(u)
        mate_move = board.parse_san("Qh4#")
        _, payload = build_live_payload("commentator", board, move=mate_move)
        self.assertTrue(payload["played"].get("mate"))
        # Calling a mate merely "with check" is caught by verifier
        errs = verify_strategic_output("commentator", payload, board, "Black's Qh4# gives check to the king.")
        self.assertTrue(any("missed checkmate" in e for e in errs))
        # Fallback cleanly announces checkmate and passes verification
        fb = deterministic_strategic_fallback("commentator", payload, board)
        self.assertIn("checkmate", fb.lower())
        self.assertEqual(verify_strategic_output("commentator", payload, board, fb), [])

        # Vacated-square self-reference is caught
        b2 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        m2 = b2.parse_san("e5")
        _, p2 = build_live_payload("commentator", b2, move=m2, best_packed={"pv": ["c7c5", "g1f3"], "score": {"cp": 100}}, played_packed={"pv": ["e7e5", "g1f3"], "score": {"cp": 0}})
        self.assertNotIn("stronger_line", p2)
        errs_clr = verify_strategic_output("commentator", p2, b2, "Black's e5 clears e7 so the pawn on e7 guards d6.")
        self.assertTrue(any("vacated square" in e for e in errs_clr))


if __name__ == "__main__":
    unittest.main()
