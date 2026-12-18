import unittest
from pathlib import Path

import chess
import chess.pgn
from src.coach import facts, checks, generate
from src.prepare import adapt, collect, OUT


class EvidenceTests(unittest.TestCase):
    def test_special_moves(self):
        b = chess.Board()
        for san in "e4 a6 e5 d5".split():
            b.push_san(san)
        e = facts.facts_line(b, ["e5d6"], "A")[0]
        self.assertEqual(e["capture_square"], "d5")
        self.assertEqual(e["to"], "d6")
        b = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
        self.assertEqual(facts.facts_line(b, ["e1g1"], "A")[0]["rook"],"h1f1")
        b = chess.Board("7k/P7/8/8/8/8/8/K7 w - - 0 1")
        self.assertEqual(facts.facts_line(b, ["a7a8n"], "A")[0]["promotion"], "N")

    def test_pinned_attacker(self):
        b = chess.Board("4k3/4n3/8/8/3P4/8/8/K3R3 w - - 0 1")
        event = facts.facts_line(b, ["d4d5"], "C")[0]
        self.assertIn("Ne7",event["attack"])
        self.assertNotIn("Ne7",event["can_take"])

    def test_double_check(self):
        b = chess.Board("4k3/8/8/8/8/8/4B3/K3R3 w - - 0 1")
        e = facts.facts_line(b, ["e2b5"], "A")[0]
        self.assertEqual(set(e["checkers"]), {"Re1","Bb5"})
        self.assertIn(("Re1","Ke8","attacks"),e["opened"])

    def test_fork(self):
        b = chess.Board("3q2k1/pp3p1p/2p2npP/3N4/8/3B4/PPP2PP1/4R1K1 b - - 1 23")
        b.push_uci("f6e8")
        line = facts.facts_line(b, "e1e8 d8e8 d5f6 g8f8 f6e8 f8e8".split(),"A")
        self.assertIn("Qe8", line[2]["targets"])
        self.assertEqual(line[-1]["mat"],[3,"-"])

    def test_rook(self):
        with Path(__file__).with_name("coach").joinpath("rook.pgn").open() as f:
            game=chess.pgn.read_game(f)
        board=game.board()
        for move in list(game.mainline_moves())[:52]:
            board.push(move)
        self.assertEqual(board.peek().uci(),"f7f6")
        self.assertEqual(board.san(board.parse_san("Re8+")),"Re8+")
        self.assertTrue(board.is_legal(board.parse_san("f4")))

    def test_bad_answer(self):
        self.assertEqual(checks.verify({"issues":[]},"{"),["invalid JSON"])
        self.assertEqual(checks.verify({"issues":["bound"]},"{}"),["unresolved engine search"])
