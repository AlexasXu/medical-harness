import json
import tempfile
import unittest
from pathlib import Path

import faiss

from evidence import (applicability_score, build_evidence_pack,
                      enrich_evidence_meta, infer_evidence_type)
from memory_store import GuidelineStore
from search_tool import SearchResult


class EvidenceTests(unittest.TestCase):
    def test_guideline_metadata_survives_index_dimension_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "guideline_meta.jsonl").write_text(
                json.dumps({"chunk_id": "g1", "source_name": "指南", "text": "高血压"},
                           ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            faiss.write_index(faiss.IndexFlatIP(1024), str(root / "guideline_index.faiss"))
            store = GuidelineStore(512, tmp)
            self.assertTrue(store.ready)
            self.assertEqual(len(store.metas), 1)
            self.assertEqual(store.retrieve([0.0] * 512), [])

    def test_interpretation_is_not_promoted_to_guideline(self):
        self.assertEqual(
            infer_evidence_type("高血压管理专家共识.pdf", "解读评论"),
            "evidence_summary",
        )
        meta = enrich_evidence_meta({
            "source": "高血压专家共识解读.pdf", "source_type": "解读评论",
            "level": "I级", "year": "2025"})
        self.assertEqual(meta["evidence_grade"], "moderate")

    def test_old_metadata_is_enriched(self):
        meta = enrich_evidence_meta({
            "source": "老年高血压诊疗指南.pdf",
            "level": "II级",
            "year": "2024",
        })
        self.assertEqual(meta["evidence_type"], "guideline")
        self.assertEqual(meta["evidence_grade"], "moderate")
        self.assertGreater(meta["evidence_quality"], 0.7)

    def test_applicability_avoids_single_bigram_false_positive(self):
        score, reason = applicability_score(
            "盐敏感性高血压患者", "高血压", ["慢性支气管炎"], [])
        self.assertNotIn("慢性支气管炎", reason)
        self.assertLess(score, 0.8)

    def test_specific_population_constraint_is_penalized(self):
        score, reason = applicability_score(
            "老年慢性肾脏病患者", "慢性肾脏病",
            ["高血压", "2型糖尿病", "老年"], ["营养"])
        self.assertEqual(score, 0.2)
        self.assertIn("慢性肾脏病", reason)

    def test_source_title_condition_is_checked_with_population(self):
        score, reason = applicability_score(
            "合用克拉霉素与格列本脲者", "糖尿病合并肺炎诊治路径",
            ["2型糖尿病", "高血压"], ["血糖监测"])
        self.assertEqual(score, 0.2)
        self.assertIn("肺炎", reason)

    def test_evidence_pack_assigns_stable_citation(self):
        result = SearchResult(
            domain="knowledge", kind="knowledge", title="高血压｜营养",
            content="建议限制钠摄入", source="高血压", confidence=0.7, score=0.8,
            doc_ref="指南.pdf", evidence_type="guideline", evidence_level="I级",
            evidence_grade="high", evidence_quality=1.0, publication_year="2025",
            population="老年高血压患者", applicability="匹配：高血压")
        text, refs = build_evidence_pack([result])
        self.assertEqual(refs[0]["citation_id"], "E1")
        self.assertIn("[E1]", text)


if __name__ == "__main__":
    unittest.main()
