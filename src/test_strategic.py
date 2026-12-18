import unittest
import chess
from src.strategic import features,structure

class Strategy(unittest.TestCase):
    def facts(self,line):
        b=chess.Board()
        for san in line.split():
            m=b.parse_san(san)
            f=features(b,m)
            b.push(m)
        return f

    def test_opening(self):
        f=self.facts('e4')
        self.assertIn(['bishop on f1','b5'],f['opened'])
        self.assertEqual(f['central'],['d5'])
        self.assertNotIn(['queen on d1','h5'],self.facts('e4 c5 Nf3')['opened'])
        self.assertIn("knight on c6",self.facts("e4 e5 Nf3 Nc6 Bb5")["targets"])
        self.assertEqual(self.facts("f3 e5 g4 Qh4#")["mate"],True)

    def test_castling(self):
        f=self.facts("e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O")
        self.assertTrue(f["castle"])
        self.assertEqual(f['after']['king'],'g1')
        self.assertIn('h2',f['after']['pawn_shield'])

    def test_ep(self):
        self.assertIn("exd6",self.facts("e4 a6 e5 d5")["legal_captures_of_mover"])
        self.assertEqual(self.facts("e4 a6 e5 d5 exd6")['capture'],'pawn')

    def test_pinned(self):
        b=chess.Board('4k3/4n3/8/8/5P2/8/8/4R1K1 w - - 0 1')
        f=features(b,b.parse_san('f5'))
        self.assertTrue(b.is_attacked_by(False,chess.F5))
        self.assertNotIn('Nxf5',f['legal_captures_of_mover'])

    def test_pawns(self):
        b=chess.Board("7k/8/p7/3P4/8/P7/P7/7K w - - 0 1")
        f=structure(b,True)
        self.assertEqual(f['passed'],['d5'])
        self.assertEqual(f['doubled'],['a'])
        self.assertEqual(len(f['isolated']),3)
        self.assertIn('b',f['open_files'])
        with self.assertRaises(ValueError):features(b,chess.Move.from_uci('a2a5'))

