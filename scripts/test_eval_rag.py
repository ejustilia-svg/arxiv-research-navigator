import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from eval_rag import collect, evaluate, lines, ranking, valid_link


class RagTest(unittest.TestCase):
    def setUp(self):
        self.gold = [
            {
                "arxiv_id": "2511.00001",
                "questions": [
                    {
                        "id": "q1",
                        "question": "Что?",
                        "type": "extractive",
                        "evidence": [{"anchor": "S1"}],
                    },
                    {"id": "q2", "question": "Где?", "type": "unanswerable", "evidence": []},
                ],
            }
        ]
        self.citation = {
            "index": 1,
            "arxiv_id": "2511.00001",
            "chunk_id": "2511.00001#S1~0",
            "url": "https://arxiv.org/html/2511.00001#S1",
            "text": "Some DATA here",
        }
        self.response = {
            "papers": [{"arxiv_id": "2511.00001"}],
            "citations": [self.citation],
            "claims": [{"evidence_quote": "some  data", "citation_indices": [1]}],
            "answer": "Ответ [1]",
        }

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
        self.assertEqual(
            (r["citation_precision"], r["claim_support"], r["inline_accuracy"]), (0.5, 0, 0.5)
        )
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

    def test_tampered_text(self):
        corpus = {self.citation["chunk_id"]: dict(self.citation, text="Different source")}
        r = evaluate(self.gold, [{"id": "q1", "response": self.response}], 8, corpus)
        self.assertEqual(r["citation_precision"], 1)
        self.assertEqual(r["grounded_claim_share"], 0)
        self.assertEqual(r["link_accuracy"], 0)
        self.assertEqual(r["inline_accuracy"], 0)

    def test_correct_link_wrong_evidence(self):
        self.citation.update(chunk_id="2511.00001#S2", url="https://arxiv.org/html/2511.00001#S2")
        r = self.report()
        self.assertEqual(r["link_accuracy"], 1)
        self.assertEqual(r["gold_reference_share"], 0)
        self.assertEqual(r["retrieval"]["recall"], 0)

    def test_duplicate_index(self):
        self.response["citations"].append(self.citation.copy())
        r = self.report()
        self.assertEqual((r["claim_support"], r["link_accuracy"]), (0, 0))

    def test_multiple_targets_and_truncation(self):
        self.gold[0]["questions"][0]["evidence"] = [
            {"anchor": "S1", "quote": "here"},
            {"anchor": "S2", "quote": "missing"},
        ]
        self.citation["text"] = "x" * 2500 + " here"
        r = self.report()["retrieval"]
        self.assertEqual((r["recall"], r["hit"], r["quote_recall"]), (0.5, 1, 0))

    def test_table_requires_all_values_in_right_paper(self):
        self.response["table"] = [
            {
                "arxiv_id": "2511.00001",
                "citation_indices": [1],
                "datasets": ["DATA", "absent"],
                "task": "some",
            },
            {"arxiv_id": "2511.00002", "citation_indices": [1], "task": "some"},
        ]
        self.assertEqual(self.report()["table_cell_support"], 0.3333)

    def test_question_drift(self):
        with self.assertRaises(ValueError):
            evaluate(self.gold, [{"id": "q1", "question": "new", "response": self.response}], 8)

    def test_historical_replay(self):
        from eval_rag import ROOT, historical, lines

        runs = historical(list(lines(ROOT / "data/gold/gold.jsonl")))
        self.assertEqual(len(runs), 6)
        for run in runs:
            self.assertLessEqual(run["verified_cells"], run["nonempty_cells"])
            self.assertTrue(0 <= run["recall"] <= 1)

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


class PilotTest(unittest.TestCase):
    def setUp(self):
        from eval_rag import ROOT

        path = ROOT / "data/eval_results"
        self.rows = list(lines(path / "rag_pilot.jsonl"))
        self.review = json.loads((path / "rag_pilot_review.json").read_text(encoding="utf-8"))
        self.summary = json.loads((path / "rag_pilot_summary.json").read_text(encoding="utf-8"))

    def test_pilot_covers_queries_once(self):
        from eval_rag import ROOT

        query_ids = json.loads(
            (ROOT / "data/gold/demo_queries_en.json").read_text(encoding="utf-8")
        )
        self.assertCountEqual([row["id"] for row in self.rows], query_ids.keys())
        self.assertEqual(self.review.keys(), query_ids.keys())
        for row in self.rows:
            self.assertEqual(len(row["chunk_ids"]), self.summary["k"])

    def test_pilot_review_denominators(self):
        from collections import Counter

        from eval_rag import ROOT

        questions = {
            q["id"]: q for p in lines(ROOT / "data/gold/gold.jsonl") for q in p["questions"]
        }
        grades = {"answerable": Counter(), "unanswerable": Counter()}
        for row in self.rows:
            qid = row["id"]
            self.assertEqual(row["question"], questions[qid]["question"])
            category = "unanswerable" if questions[qid]["type"] == "unanswerable" else "answerable"
            grade = self.review[qid]["grade"]
            self.assertEqual(
                bool(row["output"]["claims"]), grade in {"correct", "partial", "incorrect"}
            )
            grades[category][grade] += 1
        for category, values in grades.items():
            self.assertEqual(values, self.summary[category]["review"])
            self.assertEqual(sum(values.values()), self.summary[category]["questions"])


if __name__ == "__main__":
    unittest.main()
