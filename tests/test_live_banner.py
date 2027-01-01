"""Unit tests for the live Hugging Face banner generator (scripts/gen_github_banner_svg.py)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import gen_github_banner_svg as banner  # noqa: E402


class TestLiveBanner(unittest.TestCase):
    def test_fmt_compact_matches_homepage(self) -> None:
        self.assertEqual(banner.fmt_compact(382), "382")
        self.assertEqual(banner.fmt_compact(1245), "1,245")
        self.assertEqual(banner.fmt_compact(9999), "9,999")
        self.assertEqual(banner.fmt_compact(10000), "10.0K")
        self.assertEqual(banner.fmt_compact(205051), "205.1K")
        self.assertEqual(banner.fmt_compact(1250000), "1.2M")

    def test_official_ids_from_registry(self) -> None:
        ids = banner.load_official_model_ids()
        self.assertGreaterEqual(len(ids), 11)
        self.assertIn("inclusionAI/Uni-Merge-Qwen3.8-27B-General-10in1", ids)
        self.assertIn("inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1", ids)

    def test_aggregate_hf_results_dedup_and_guards(self) -> None:
        official = [f"inclusionAI/Uni-Merge-M{i}" for i in range(10)]
        arxiv_rows = [
            {"id": official[0], "downloads": 1000, "downloadsAllTime": 5000, "likes": 40},
            {"id": official[1], "downloads": 2000, "downloadsAllTime": 3000, "likes": 25},
        ]
        # 26 distinct community repos + 1 unrelated search result (must be ignored)
        search_rows = [
            {"id": official[0], "downloads": 1000, "downloadsAllTime": 6000, "likes": 42},
            {"id": "someone/not-related-model", "downloadsAllTime": 999999, "likes": 999},
        ] + [
            {"id": f"comm/Uni-Merge-GGUF-{i}", "downloadsAllTime": 100, "likes": 2}
            for i in range(26)
        ]
        base_queries = [("base", []) for _ in range(7)]
        agg = banner.aggregate_hf_results(official, [("arxiv", arxiv_rows), ("search", search_rows), *base_queries])
        self.assertIsNotNone(agg)
        assert agg is not None
        self.assertEqual(agg["official_dl"], 9000)
        self.assertEqual(agg["community_dl"], 2600)
        self.assertEqual(agg["total_dl"], 11600)
        self.assertEqual(agg["official_likes"], 67)
        self.assertEqual(agg["community_likes"], 52)
        self.assertEqual(agg["total_likes"], 119)
        self.assertTrue(agg["live"])

        # Fails guard when arxiv query failed
        self.assertIsNone(banner.aggregate_hf_results(official, [("arxiv", None), ("search", search_rows), *base_queries]))
        # Fails guard when <70% of base queries succeeded
        self.assertIsNone(banner.aggregate_hf_results(official, [("arxiv", arxiv_rows), ("search", search_rows), *base_queries[:6]]))

    def test_build_banner_valid_xml_and_dynamic_values(self) -> None:
        for zh in (False, True):
            for dl_txt, lk_txt, mc in (("238.4K", "412", 11), ("1.4M", "1,280", 24)):
                svg = banner.build_banner(zh=zh, dl_text=dl_txt, likes_text=lk_txt, model_count=mc)
                banner.validate_svg(svg)
                self.assertIn(f">{dl_txt}<", svg)
                self.assertIn(f">{lk_txt}<", svg)
                self.assertIn(f">{mc}<", svg)


if __name__ == "__main__":
    unittest.main()
