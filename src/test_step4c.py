import unittest
from src.iterations import select_iteration, bounded


def event(depth, rank=1, move="a", **extra):
    return dict(depth=depth, multipv=rank, pv=[move], score=depth, **extra)


class IterationTests(unittest.TestCase):
    def test_stale_flag(self):
        line, = select_iteration([event(10, upperbound=True), event(11)], 1)
        self.assertFalse(bounded(line))
        self.assertTrue(line["iteration"]["earlier_bound"])

    def test_only_bound(self):
        line, = select_iteration([event(10, lowerbound=True)], 1)
        self.assertTrue(bounded(line))

    def test_partial(self):
        lines = select_iteration([event(10), event(10, 2, "b"), event(11)], 2)
        self.assertEqual([x["depth"] for x in lines], [10, 10])

    def test_rank_change(self):
        lines = select_iteration([event(10), event(10, 2, "b"), event(11, move="c")], 2)
        self.assertTrue(lines[0]["iteration"]["incomplete"])

    def test_mixed(self):
        with self.assertRaises(ValueError):
            select_iteration([event(10), event(9, 2, "b")], 2)

    def test_final_bound(self):
        line, = select_iteration([event(10), event(11, upperbound=True)], 1)
        self.assertEqual(line["depth"], 10)
        self.assertTrue(line["iteration"]["final_bound"])
