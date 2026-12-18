import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src import draft, review
from src.prepare import OUT, collect, checks, generate, digest


class ReviewTests(unittest.TestCase):
    def test_retry(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(draft.generate,"generate",return_value={"raw":"{}"}) as call, patch.object(draft.generate,"messages",return_value=[]), patch.object(draft,"screen",return_value=("rewrite",["unclear"],{})):
            result=draft.generate_one(Path(tmp),"fixture",{},"mock","test")
            self.assertEqual(call.call_count,2)
            self.assertEqual(result[-1]["status"],"manual_review")

    def test_holdout(self):
        with self.assertRaises(ValueError):
            review.eligible(dict(uid="x",split="train"),{},dict(puzzle_id="x"),"holdout",[])

    def test_pilot(self):
        root=OUT/"batch_6eac0652d76e84e2"
        if not (root/"quality_report.html").exists():
            self.skipTest("requires completed pilot")
        decisions=review.decisions(root)
        cases={u:(group,row,r,why) for u,group,row,r,why in collect(root)}
        self.assertEqual(len(cases),191)
        for uid,d in decisions.items():
            if d["status"]=="rejected" or d["split"]=="dev":
                with self.assertRaises(ValueError):
                    review.eligible(d,cases[uid][2],cases[uid][1],cases[uid][0],cases[uid][3])
        for d in review.read(root/"prompts.jsonl"):
            group,row,rec,why=cases[d["uid"]]
            self.assertFalse(why)
            self.assertEqual(d["prompt"],digest(generate.messages(rec)))
            self.assertEqual(group,d["split"])
        eligible=[d for d in decisions.values() if d["status"]=="manual_review" and d["split"]=="train"]
        for d in eligible:
            group,row,rec,why=cases[d["uid"]]
            review.eligible(d,rec,row,group,why)
            bad=dict(d["answer"],pattern="Knight on z9")
            self.assertTrue(checks.verify(rec,bad))
        self.assertEqual(len(eligible),10)
