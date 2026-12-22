"""End-to-end grounding, graph citation, safety and optional learning checks."""
from importlib.util import find_spec
import unittest

import graph_lab as graph
import vision_lab as vision
import vision_train


class GraphTest(unittest.TestCase):
    def lookup(self, docs=graph.DOCUMENTS, order="ord-801", hops=3):
        return graph.graph_search(order, docs, hops, "local")

    def test_citations_are_stable_under_reordering(self):
        for docs in [graph.DOCUMENTS, graph.DOCUMENTS[::-1]]:
            for i, rb in enumerate(("105", "207", "309"), 1):
                result = self.lookup(docs, f"查 ord-80{i} 的手册")
                self.assertEqual(result["target"], "RB-" + rb)
                self.assertEqual(result["evidence"], [docs[i-1] for i in result["citations"]])
                self.assertEqual([e["relation"] for e in result["path"]], ["触发", "涉及", "参阅"])
                for e in result["path"]:
                    self.assertIn(f'{e["src"]} {e["relation"]} {e["dst"]}', docs[e["docs"][0]-1])
        self.assertFalse(self.lookup()["bm25_complete"])

    def test_missing_edge_or_wrong_direction_never_bridges_from_dependency(self):
        docs = graph.DOCUMENTS.copy()
        docs[6] = "RB-105 参阅 订单数据库。"
        for result in (self.lookup(docs), self.lookup(hops=2), self.lookup(order="ord-999")):
            self.assertIsNone(result["target"])
            self.assertEqual(result["status"], "insufficient")
            self.assertEqual(result["citations"], [])

    def test_repeated_source_and_conflicting_runbooks(self):
        docs = graph.DOCUMENTS + [graph.DOCUMENTS[6]]
        self.assertEqual(self.lookup(docs)["path"][-1]["docs"], [7, 15])
        conflict = self.lookup(docs + ["订单数据库 参阅 RB-309。"])
        self.assertEqual(conflict["status"], "ambiguous")
        self.assertIsNone(conflict["target"])
        self.assertEqual(conflict["candidates"], ["RB-105", "RB-309"])

    def test_no_implicit_fixture_dependency(self):
        docs = ["ord-004 触发 停机。停机 涉及 服务器。", "服务器 参阅 RB-633。"]
        result = self.lookup(docs, "ord-004")
        self.assertEqual(result["target"], "RB-633")
        self.assertEqual(result["citations"], [1, 1, 2])

    def test_global_summary_and_bridge_provenance(self):
        data = graph.graph_search("有哪些问题", graph.DOCUMENTS, 3, "global")
        self.assertEqual(len(data["communities"]), 3)
        nodes = [n for row in data["communities"] for n in row["members"]]
        self.assertEqual(len(set(nodes)), len(nodes))
        citations = {i for row in data["communities"] for i in row["citations"]}
        self.assertEqual([e["docs"][0] for e in data["bridges"]], [10, 11])
        self.assertEqual(citations | {10, 11}, set(range(1, 15)))

    def test_input_and_entity_boundaries(self):
        for bad in ("", "ord-8012", "ord-801 ord-802", "word-801"):
            with self.assertRaises(ValueError):
                self.lookup(order=bad)
        for docs in ([], ["aa 参阅 aa"], ["a ?? b"], [None], ["a 触发 b"]*49):
            with self.assertRaises(ValueError):
                self.lookup(docs)


class VisionTest(unittest.TestCase):
    def test_grounding_uses_pixels_and_language(self):
        frame = vision.draw(["534", "028", "987"])
        for code, expected in [("534", 12), ("028", 36), ("987", 60)]:
            choice = vision.locate("打开 RB-"+code, frame)
            self.assertEqual((choice["action"], choice["x"], choice["y"]), ("click", 60, expected))
        shifted = ["000" + row[:-3] for row in frame]
        self.assertEqual(vision.locate("打开 RB-534", shifted)["x"], 63)
        self.assertEqual(vision.locate("打开 RB-999", frame)["action"], "stop")

    def test_environment_has_no_real_desktop_effects(self):
        for i in (1, 2, 3):
            for seed in range(7):
                for fault in ("none", "reorder"):
                    result = vision.computer_use(f"ord-80{i}", seed, fault)
                    self.assertEqual(result["status"], "done")
                    self.assertEqual(result["replans"], int(fault == "reorder"))
                    self.assertEqual(result["clicks"], 1)
                    self.assertEqual(result["opened"], result["target"])

    def test_ambiguous_missing_and_failed_verification(self):
        for fault in ("occluded", "duplicate"):
            result = vision.computer_use("ord-802", 0, fault)
            self.assertEqual(result["status"], "stopped")
            self.assertEqual(result["clicks"], 0)
        self.assertEqual(vision.computer_use("ord-999", 0, "none")["trace"], [])
        bad = vision.computer_use("ord-801", 0, "wrong_detail")
        self.assertNotEqual(bad["target"], bad["opened"])
        self.assertEqual(bad["status"], "stopped")

    def test_empty_and_invalid_images(self):
        for rows in (["0"*120]*72, ["1"*120]*72, vision.draw(["105"])):
            self.assertEqual(vision.locate("打开 RB-105", rows)["action"], "stop")
        for bad in ([], ["0"*120]*73, ["X"*120]*72):
            with self.assertRaises(ValueError):
                vision.locate("打开 RB-105", bad)
        with self.assertRaises(ValueError):
            vision.locate("执行命令", vision.draw(["105"]))

    @unittest.skipUnless(find_spec("torch"), "requires optional torch")
    def test_real_dual_encoder_and_grounded_rollouts(self):
        result = vision_train.benchmark()
        self.assertGreater(result["after"], result["before"])
        self.assertGreater(result["after"] / result["total"], .90)
        self.assertEqual(result["completed"], 30)
        self.assertLess(result["history"][-1]["loss"], result["history"][0]["loss"])
