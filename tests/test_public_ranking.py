import unittest
from app.recommendation import TasteProfile, rerank_candidates
from scripts.evaluate_public_ranking import evaluate, score_ranked

def song(i, tags):
    return {"song_id":i,"creator_id":i,"tags":tags,"raw_tags":", ".join(tags)}

class PublicRankingTests(unittest.TestCase):
    def test_duplicate_ids_do_not_fill_multiple_slots(self):
        a,b = song("a",["piano"]),song("b",["piano"])
        rows = rerank_candidates([(a,0.4),(a,0.8),(b,0.5)], TasteProfile(), 3)
        self.assertEqual([r.song["song_id"] for r in rows], ["a","b"])
        self.assertEqual(rows[0].semantic_similarity,0.8)
    def test_invalid_scores_are_skipped(self):
        rows = rerank_candidates([(song("a",[]),float("nan")),(song("b",[]),float("inf")),
                                  (song("c",[]),0.5)], TasteProfile(),5)
        self.assertEqual([r.song["song_id"] for r in rows],["c"])
    def test_exclusions_are_hard_constraints(self):
        rows = rerank_candidates([(song("a",["rock"]),.99),(song("b",["piano"]),.1)],
                                 TasteProfile(excluded_genres=["rock"]),5)
        self.assertEqual([r.song["song_id"] for r in rows],["b"])
    def test_metric_counts_short_results_as_missing(self):
        scored = score_ranked(["a"],{"a","b"},set())
        self.assertEqual(scored["precision_at_5"],0.2)
        self.assertEqual(scored["recall_at_5"],0.5)
        with self.assertRaises(ValueError): score_ranked(["a","a"],{"a"},set())
    def test_public_pilot_never_reports_real_user_accuracy(self):
        r = evaluate()
        self.assertEqual(len(r["queries"]),6)
        self.assertEqual(r["metrics"]["reranked"]["excluded_total"],0)
        self.assertIn("no human ratings",r["scope"])
