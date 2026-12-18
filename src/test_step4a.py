import unittest
import chess
import chess.engine

if __package__:
    from . import test_stockfish as bench
    from .puzzle_validation import validate, validate_row
else:
    import test_stockfish as bench
    from puzzle_validation import validate, validate_row


class Step4Tests(unittest.TestCase):
    def line(self, score, move="e2e4", **flags):
        info = dict(score=chess.engine.PovScore(score, chess.WHITE),
                    pv=[chess.Move.from_uci(move)], **flags)
        return bench.pack(info, chess.Board(), chess.BLACK)

    def test_black_pov(self):
        self.assertEqual(self.line(chess.engine.Cp(93))["score"], {"cp": -93})

    def test_mate(self):
        mate = self.line(chess.engine.Mate(3))
        self.assertEqual(mate["score"], {"mate": -3})
        self.assertIsNone(bench.delta(mate, self.line(chess.engine.Cp(5))))

    def test_gap(self):
        a = self.line(chess.engine.Cp(-30))
        self.assertEqual(bench.delta(a, self.line(chess.engine.Cp(10))), 40)
        self.assertIsNone(bench.delta(a, None))
        self.assertIsNone(bench.delta(a, self.line(chess.engine.Cp(1), lowerbound=True)))

    def test_illegal_line(self):
        with self.assertRaises(ValueError):
            self.line(chess.engine.Cp(0), "e2e5")

    def test_snapshot(self):
        rows, report = validate()
        self.assertEqual(report["valid"], 200)
        self.assertFalse(any(report["duplicates"].values()))
        with self.assertRaises(ValueError):
            validate_row(dict(rows[0], fen=rows[0]["original_fen"]))

    def test_defender(self):
        board = chess.Board("3q2k1/pp3p1p/2p2npP/3N4/8/3B4/PPP2PP1/4R1K1 b - - 1 23")
        board.push_uci("f6e8")
        alt = board.copy()
        alt.push_san("Nf6+")
        self.assertEqual(alt.parse_san("Nxf6").uci(), "e8f6")
        for san in "Rxe8+ Qxe8 Nf6+ Kf8 Nxe8 Kxe8".split():
            board.push_san(san)
        self.assertEqual(len(board.pieces(chess.BISHOP, chess.WHITE)), 1)
        self.assertEqual(len(board.pieces(chess.PAWN, chess.WHITE)),
                         len(board.pieces(chess.PAWN, chess.BLACK)))
