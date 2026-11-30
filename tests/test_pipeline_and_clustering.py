"""Offline unit tests for news_deframe.analysis.pipeline and scripts.fetch_and_cluster."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from news_deframe.analysis.pipeline import (  # noqa: E402
    EventArticleInput,
    analyze_event_articles,
    analyze_event_articles_json,
    generate_event_slug,
)
from news_deframe.schemas import EntityModifier, ParsedArticle, SVORecord  # noqa: E402
from scripts.fetch_and_cluster import (  # noqa: E402
    RawNewsItem,
    build_sample_events,
    clean_rss_title,
    cluster_news_events,
    extract_lead_paragraphs,
    is_within_window,
    normalize_source_name,
    write_events_output,
)


def _mock_embedder(groups: list[list[str]]):
    dim = max(len(groups) + 2, 8)

    def _embed(sentences: list[str]) -> np.ndarray:
        mat = np.zeros((len(sentences), dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            matched = False
            for j, kws in enumerate(groups):
                if any(k in s for k in kws):
                    mat[i, j] = 1.0
                    matched = True
            if not matched:
                mat[i, -1] = 1.0
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat

    return _embed


# ── Pipeline Tests ────────────────────────────────────────────────────────────


class TestPipelineAnalysis:
    def test_generate_event_slug_deterministic_and_safe(self):
        slug1 = generate_event_slug("2026-11-30", "立法院通過電價條例修正案！", ["立法院", "經濟部"])
        slug2 = generate_event_slug("2026-11-30", "立法院通過電價條例修正案！", ["立法院", "經濟部"])
        slug3 = generate_event_slug("2026-11-30", "完全不同的新聞標題", ["立法院", "經濟部"])

        assert slug1 == slug2
        assert slug1 != slug3
        assert slug1.startswith("2026-11-30-")
        assert "!" not in slug1 and "！" not in slug1
        assert len(slug1) <= 64

    def test_analyze_event_articles_requires_two_articles(self):
        single = [
            EventArticleInput(
                title="測試標題",
                lead="測試導言",
                source="中央社",
                url="https://example.com/1",
                published_at="2026-11-30T08:00:00+08:00",
            )
        ]
        with pytest.raises(ValueError, match="at least 2"):
            analyze_event_articles(single)

    def test_analyze_event_articles_structured_output(self):
        items = [
            EventArticleInput(
                title="立法院通過電價修正案 經濟部將公開公式",
                lead="立法院三讀通過電價條例修正案，經濟部將定期公開電價公式。",
                source="中央社",
                url="https://example.com/cna",
                published_at="2026-11-30T08:00:00+08:00",
            ),
            EventArticleInput(
                title="在野強推電價修法 經濟部權限遭限縮",
                lead="在野黨強勢通過電價修法，經濟部調整權限遭限縮。執政黨批評草率。",
                source="自由時報",
                url="https://example.com/ltn",
                published_at="2026-11-30T08:15:00+08:00",
            ),
            EventArticleInput(
                title="電價透明化修法過關 產業界籲穩定供電",
                lead="立法院通過電價條例修正案，工商團體肯定並呼籲穩定供電。",
                source="聯合新聞網",
                url="https://example.com/udn",
                published_at="2026-11-30T08:30:00+08:00",
            ),
        ]
        parsed = [
            ParsedArticle(
                article_id="中央社",
                sentences=["立法院三讀通過電價條例修正案，經濟部將定期公開電價公式。"],
                svo_records=[
                    SVORecord(sentence="立法院三讀通過電價條例修正案", verb="通過", subjects=["立法院"], objects=["修正案"], is_passive=False),
                ],
                entity_modifiers=[
                    EntityModifier(entity_name="經濟部", entity_type="ORG", modifiers=["定期"]),
                ],
            ),
            ParsedArticle(
                article_id="自由時報",
                sentences=["在野黨強勢通過電價修法，經濟部調整權限遭限縮。", "執政黨批評草率。"],
                svo_records=[
                    SVORecord(sentence="在野黨強勢通過電價修法", verb="通過", subjects=["在野黨"], objects=["修法"], is_passive=False),
                    SVORecord(sentence="經濟部調整權限遭限縮", verb="限縮", subjects=[], objects=["經濟部"], is_passive=True, voice_markers=["遭"]),
                ],
                entity_modifiers=[
                    EntityModifier(entity_name="經濟部", entity_type="ORG", modifiers=["限縮"]),
                ],
            ),
            ParsedArticle(
                article_id="聯合新聞網",
                sentences=["立法院通過電價條例修正案，工商團體肯定並呼籲穩定供電。"],
                svo_records=[
                    SVORecord(sentence="立法院通過電價條例修正案", verb="通過", subjects=["立法院"], objects=["修正案"], is_passive=False),
                ],
                entity_modifiers=[
                    EntityModifier(entity_name="經濟部", entity_type="ORG", modifiers=["透明"]),
                ],
            ),
        ]

        embed_fn = _mock_embedder([
            ["電價", "修正案", "修法", "通過"],
            ["草率", "批評"],
        ])

        result = analyze_event_articles(
            items,
            date="2026-11-30",
            parsed_articles=parsed,
            embed_fn=embed_fn,
        )

        # Must be cleanly JSON-serializable
        dumped = json.dumps(result, ensure_ascii=False)
        assert isinstance(dumped, str)

        assert result["date"] == "2026-11-30"
        assert result["slug"].startswith("2026-11-30-")
        assert result["source_count"] == 3
        assert result["article_count"] == 3
        assert result["neutral_summary"]
        assert len(result["articles"]) == 3
        assert len(result["wording_differences"]) >= 1
        assert result["wording_differences"][0]["target"] == "經濟部"
        assert len(result["claims"]) >= 1
        assert result["metrics"]["max_passive_ratio"] == pytest.approx(0.5)

        json_str = analyze_event_articles_json(items, date="2026-11-30", parsed_articles=parsed, embed_fn=embed_fn)
        assert json.loads(json_str)["slug"] == result["slug"]


# ── RSS & Clustering Tests ────────────────────────────────────────────────────


class TestFetchAndCluster:
    def test_normalize_source_and_clean_rss_title(self):
        assert normalize_source_name("中央通訊社") == "中央社"
        assert normalize_source_name("udn 聯合新聞網") == "聯合新聞網"

        title, src = clean_rss_title("央行利率連三凍 維持房市管制 - 中央通訊社", default_source="Google News")
        assert title == "央行利率連三凍 維持房市管制"
        assert src == "中央社"

    def test_extract_lead_paragraphs(self):
        html = """
        <html><body>
          <article>
            <p>立法院今日三讀通過電價審議條例修正案。</p>
            <p>經濟部表示將依規定公開電價公式與相關成本。</p>
            <p>第三段不應該被擷取進來，因為只需前兩段導言。</p>
          </article>
        </body></html>
        """
        lead = extract_lead_paragraphs(html, max_paragraphs=2)
        lines = lead.splitlines()
        assert len(lines) == 2
        assert "第一" not in lines[0]
        assert "立法院今日三讀通過" in lines[0]
        assert "第三段" not in lead

    def test_is_within_window(self):
        now = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)
        assert is_within_window(now - timedelta(hours=5), now=now, hours=24) is True
        assert is_within_window(now - timedelta(hours=30), now=now, hours=24) is False

    def test_cluster_news_events_filters_under_min_sources_and_dedupes_outlets(self):
        now = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)
        items = [
            # Event A: 3 distinct outlets + 1 duplicate outlet -> should survive with 3 articles
            RawNewsItem("台積電宣布高雄新廠擴建計畫", "台積電今日宣布擴大高雄二奈米廠投資。", "中央社", "https://ex.com/1", now),
            RawNewsItem("台積電加碼高雄二奈米廠", "台積電高雄新廠擴建計畫啟動，預計增加數千就業。", "自由時報", "https://ex.com/2", now - timedelta(minutes=10)),
            RawNewsItem("高雄二奈米廠擴建 台積電證實投資", "台積電正式證實高雄新廠擴建計畫與時程。", "聯合新聞網", "https://ex.com/3", now - timedelta(minutes=20)),
            RawNewsItem("台積電高雄廠再擴編", "短導言", "中央社", "https://ex.com/4", now - timedelta(minutes=30)),
            # Event B: only 2 outlets -> must be filtered out when min_sources=3
            RawNewsItem("台北捷運新線動工", "北捷新路線今日舉行開工典禮。", "ETtoday", "https://ex.com/5", now),
            RawNewsItem("北捷新線今日開工", "台北市政府宣布捷運新線正式動工。", "公視", "https://ex.com/6", now),
            # Event C: single outlet exclusive -> must be filtered out
            RawNewsItem("某縣市地方活動開幕", "地方特色市集週末登場。", "風傳媒", "https://ex.com/7", now),
        ]

        def _fake_entity_extractor(raw_list: list[RawNewsItem]) -> None:
            for it in raw_list:
                if "台積電" in it.title:
                    it.entities = ["台積電", "高雄"]
                elif "捷運" in it.title or "北捷" in it.title:
                    it.entities = ["台北捷運"]
                else:
                    it.entities = ["地方市集"]

        embed_fn = _mock_embedder([
            ["台積電", "高雄", "二奈米"],
            ["捷運", "北捷", "動工", "開工"],
            ["地方活動", "市集"],
        ])

        clusters = cluster_news_events(
            items,
            distance_threshold=0.30,
            min_sources=3,
            embed_fn=embed_fn,
            entity_extractor=_fake_entity_extractor,
        )

        assert len(clusters) == 1
        assert len(clusters[0]) == 3
        assert {it.source for it in clusters[0]} == {"中央社", "自由時報", "聯合新聞網"}
        # Kept the longer lead for 中央社
        cna_item = next(it for it in clusters[0] if it.source == "中央社")
        assert len(cna_item.lead) > len("短導言")

    def test_write_events_output_and_sample_builder(self, tmp_path: Path):
        events = build_sample_events(date_str="2026-11-30")
        assert len(events) >= 3

        out_file = tmp_path / "events.json"
        archive_dir = tmp_path / "archive"
        archive_file = write_events_output(
            events,
            output_path=out_file,
            archive_dir=archive_dir,
            date_str="2026-11-30",
        )

        assert out_file.exists()
        assert archive_file is not None and archive_file.exists()

        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["date"] == "2026-11-30"
        assert data["event_count"] == len(events)
        assert "2026-11-30" in data["available_dates"]
