import unittest

import retrieval


class RetrievalTest(unittest.TestCase):
    def test_chunks_overlap_only_within_event(self):
        events = ["FIRST", "at line 2", "cause", "23:03:12 next"]
        chunks = retrieval.chunk_events(events, 2)["chunks"]
        self.assertEqual([row["range"] for row in chunks], [[1, 2], [2, 3], [4, 4]])
        with self.assertRaises(ValueError):
            retrieval.chunk_events(events, 1)

    def test_drain_preserves_rare_event_and_has_no_cross_run_state(self):
        messages = ["user 1 failed login", "user 2 failed login", "panic"]
        groups = retrieval.mine_templates(messages, 0.5)["clusters"]
        self.assertEqual([row["count"] for row in groups], [2, 1])
        self.assertEqual(groups[1]["sample_line"], 3)
        fresh = retrieval.mine_templates(["panic"], 0.5)["clusters"]
        self.assertEqual(fresh[0]["count"], 1)

    def test_bm25_ignores_out_of_vocabulary_queries(self):
        scores = retrieval.bm25("timeout", ["!", "pool"], 1, 1)["ranking"]
        self.assertEqual([row["score"] for row in scores], [0, 0])
        with self.assertRaises(ValueError):
            retrieval.bm25("query", ["short"], 1, 1.2)

    def test_cosine_dimension_and_zero(self):
        for values in ([0, 0], [1]):
            with self.assertRaises(ValueError):
                retrieval.cosine_similarity([1, 0], values)
        self.assertAlmostEqual(retrieval.cosine_similarity([2, 1], [-2, -1])["cosine"], -1.0)

    def test_hybrid_can_use_one_channel_or_none(self):
        self.assertEqual(retrieval.hybrid_search("登录", 10)["dense"], [5])
        self.assertEqual(retrieval.hybrid_search("zzzz", 10)["fused"], [])

    def test_reranker_distinguishes_trace_prefixes(self):
        results = retrieval.rerank("pool", "A", ["trace=AB pool", "trace=A done"])
        self.assertEqual(results["ranking"][0]["id"], 2)

    def test_multihop_stops(self):
        self.assertEqual(retrieval.trace_evidence("9", 4)["stop"], "cycle")
        self.assertEqual(retrieval.trace_evidence("8", 3)["stop"], "missing")
        self.assertEqual(retrieval.trace_evidence("7", 2)["stop"], "budget")

    def test_retrieval_metric_handles_empty_rankings(self):
        result = retrieval.retrieval_quality([[]], [["target"]], 3)
        self.assertEqual(result["mrr_at_k"], 0)
        with self.assertRaises(ValueError):
            retrieval.retrieval_quality([["a", "a"]], [["a"]], 2)

    def test_hierarchy_preserves_event_location(self):
        result = retrieval.summarize_hierarchy(["db|x", "api|y", "db|x"])
        self.assertEqual(result["source_lines"]["db"]["x"], [1, 3])
        with self.assertRaises(ValueError):
            retrieval.summarize_hierarchy(["|missing"])

    def test_reduction_is_independent_of_block_size(self):
        events = ["a", "b", "b", "a", "c"]
        single = retrieval.map_reduce_summary(events, 1)
        combined = retrieval.map_reduce_summary(events, 5)
        self.assertEqual(single["summary"], combined["summary"])
        self.assertEqual(single["first_line"]["c"], 5)
