import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

from eval_rag import collect, evaluate, lines, ranking, valid_link


class RagTest(unittest.TestCase):
    def setUp(self):
        self.gold = [{"arxiv_id": "2511.00001", "questions": [
            {"id": "q1", "question": "Что?", "type": "extractive", "evidence": [{"anchor": "S1"}]},
            {"id": "q2", "question": "Где?", "type": "unanswerable", "evidence": []},
        ]}]
        self.citation = dict(index=1, arxiv_id="2511.00001", chunk_id="2511.00001#S1~0",
                             url="https://arxiv.org/html/2511.00001#S1", text="Some DATA here")
        self.response = dict(papers=[{"arxiv_id": "2511.00001"}], citations=[self.citation],
                             claims=[dict(evidence_quote="some  data", citation_indices=[1])],
                             answer="Ответ [1]")

    def report(self, qid="q1"):
        return evaluate(self.gold, [{"id": qid, "response": self.response}], 8)

    def test_duplicates_and_cutoff(self):
        r = ranking(["x", "a", "a", "b"], {"a", "b"}, 3)
        self.assertEqual((r["recall"], r["hit"], r["rr"]), (0.5, 1, 0.5))
        self.assertAlmostEqual(r["ndcg"], 0.3868528)

    def test_matches(self):
        r = self.report()
        for key in ("link_accuracy", "citation_precision", "claim_support", "inline_accuracy"):
            self.assertEqual(r[key], 1)
        self.assertEqual(r["retrieval"]["recall"], 1)

    def test_missing_index_and_false_verified(self):
        self.response["claims"][0].update(citation_indices=[1, 1, 9], verified=True)
        self.response["answer"] += " [9]"
        r = self.report()
        self.assertEqual((r["citation_precision"], r["claim_support"], r["inline_accuracy"]), (.5, 0, .5))
        for quote in ("", "invented"):
            self.response["claims"][0]["evidence_quote"] = quote
            self.assertEqual(self.report()["citation_precision"], 0)

    def test_wrong_article_same_anchor(self):
        self.citation.update(arxiv_id="2511.00002", chunk_id="2511.00002#S1")
        r = self.report()
        self.assertEqual(r["retrieval"]["recall"], 0)
        self.assertEqual(r["link_accuracy"], 0)

    def test_links(self):
        for part, path in [("abstract", "abs/2511.00001"), ("p3.b0~1", "pdf/2511.00001#page=3")]:
            self.citation.update(chunk_id="2511.00001#" + part, url="https://arxiv.org/" + path)
            self.assertTrue(valid_link(self.citation, ["2511.00001"]))
        self.citation["url"] = "https://arxiv.org/pdf/2511.00001#page=4"
        self.assertFalse(valid_link(self.citation, ["2511.00001"]))

    def test_unanswerable(self):
        self.assertIsNone(self.report("q2")["retrieval"])

    def test_duplicate_question(self):
        with self.assertRaises(ValueError):
            evaluate(self.gold, [{"id": "q1", "response": {}}] * 2, 8)

    @patch("eval_rag.urlopen", side_effect=TimeoutError("timeout"))
    def test_timeout_and_replay(self, request):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "answers.jsonl"
            collect(self.gold, "http://localhost/query", path, 1)
            r = evaluate(self.gold, lines(path), 8)
            self.assertEqual(r["counts"]["errors"], 1)
            self.assertEqual(r["missing"], 1)
            self.assertEqual(r["retrieval"]["recall"], 0)
            self.assertIsNone(r["citation_precision"])
            self.assertEqual(r["claim_coverage"], 0)
            self.assertNotIn(b"2511.00001", request.call_args.args[0].data)


if __name__ == "__main__":
    unittest.main()
