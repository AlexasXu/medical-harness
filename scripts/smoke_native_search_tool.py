#!/usr/bin/env python3
"""Remote smoke test for native search tool calling with synthetic data only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import LLMClient  # noqa: E402
from search_agent import answer_with_search_tools  # noqa: E402
from search_tool import SearchResult  # noqa: E402


class SyntheticSearchEngine:
    def __init__(self):
        self.calls: list[dict] = []

    def search(self, keywords: list[str], domain: str) -> list[SearchResult]:
        self.calls.append({"keywords": keywords, "domain": domain})
        if domain == "user":
            return [SearchResult(
                domain="user", kind="episodic", title="[2026-08-15] 家庭血压记录",
                content="早晨血压152/94 mmHg，心率76次/分；晚间血压148/91 mmHg。",
                source="synthetic_event_bp_001.json", confidence=0.95, score=0.91,
                occurred_at="2026-08-15",
            )]
        return [SearchResult(
            domain="knowledge", kind="knowledge", title="老年高血压家庭血压监测",
            content="家庭血压应在安静休息后规范测量并连续记录；持续明显升高应联系医生评估。",
            source="synthetic_guideline_htn_001", doc_ref="虚构测试指南（仅用于协议测试）",
            citation_id="E1", confidence=0.9, score=0.88,
            evidence_grade="moderate", publication_year="2025",
            population="老年高血压居民", applicability="测试居民年龄和问题匹配",
        )]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    llm = LLMClient(model=args.model, mode="remote", mock_on_error=False)
    engine = SyntheticSearchEngine()
    turn = answer_with_search_tools(
        llm=llm,
        engine=engine,
        system_prompt=(
            "你是居民日常健康助手。以下均为虚构测试数据：测试居民，70岁，"
            "档案记录有高血压；回答应亲切简洁，不替医生调药。"
        ),
        history=[],
        query="我最近一次血压是多少？这个数值平时要注意什么？",
        problem_names=["高血压"],
        max_tokens=1200,
    )
    print(json.dumps({
        "model": turn.result.model,
        "mode": turn.result.mode,
        "native_tools": turn.native_tools,
        "fallback_reason": turn.fallback_reason,
        "tool_calls_executed": engine.calls,
        "retrieved_user": len(turn.user_results),
        "retrieved_knowledge": len(turn.knowledge_results),
        "answer": turn.result.text,
        "run_id": turn.result.run_id,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
