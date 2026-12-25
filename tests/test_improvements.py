"""Unit tests covering bug fixes, security hardening, and edge cases."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from news_deframe.analysis.claims import cluster_claims
from news_deframe.analysis.pipeline import analyze_event_articles
from news_deframe.diff.coverage import compute_coverage
from news_deframe.formatters.console import render_diff_report
from news_deframe.parser.entities import _extract_ner_modifiers
from news_deframe.parser.spacy_loader import _restore_traditional_doc
from news_deframe.parser.svo import _detect_passive_zh
from news_deframe.schemas import DiffReport, EntityModifier, ParsedArticle, SVORecord, SentenceAlignment
from news_deframe.ui.server import _MAX_JOBS, _jobs, _new_job, _safe_article_stem


def test_cluster_claims_respects_threshold_parameter() -> None:
    articles = [
        ParsedArticle(article_id="a1", sentences=["行政院宣布今年度預算案正式通過審查。"]),
        ParsedArticle(article_id="a2", sentences=["行政院宣布今年度預算案今天正式通過審查。"]),
    ]

    def fake_embed(texts: list[str]) -> np.ndarray:
        # Two unit vectors with cosine similarity ~0.70
        if len(texts) == 1:
            return np.array([[1.0, 0.0]], dtype=np.float32)
        return np.array([[1.0, 0.0], [0.70, math.sqrt(1 - 0.70**2)]], dtype=np.float32)

    merged = cluster_claims(articles, threshold=0.60, embed_fn=fake_embed)
    assert any(c.coverage_count == 2 for c in merged)

    split = cluster_claims(articles, threshold=0.85, embed_fn=fake_embed)
    assert all(c.coverage_count == 1 for c in split)


def test_extract_ner_modifiers_rejects_unknown_ner_labels() -> None:
    tok = SimpleNamespace(pos_="NOUN", dep_="nsubj", i=0, children=[])
    ent_unknown = SimpleNamespace(
        label_="WORK_OF_ART",
        text="測試標籤",
        root=tok,
        __iter__=lambda self: iter([tok]),
        __len__=lambda self: 1,
        __getitem__=lambda self, idx: tok,
    )
    doc = SimpleNamespace(ents=[ent_unknown])
    assert _extract_ner_modifiers(doc) == []


def test_restore_traditional_doc_handles_multi_char_whitespace() -> None:
    spacy = pytest.importorskip("spacy")
    nlp = spacy.blank("zh")
    orig_text = "台灣\n\n新聞"

    class _Tok:
        def __init__(self, text: str, ws: str, i: int) -> None:
            self.text = text
            self.whitespace_ = ws
            self.i = i
            self.is_sent_start = i == 0
            self.pos = 0
            self.tag = 0
            self.dep = 0
            self.head = self
            self.lemma = 0
            self.lemma_ = text

    t0 = _Tok("台湾", " ", 0)  # collapsed whitespace length 1 vs "\n\n" length 2
    t1 = _Tok("新闻", "", 1)
    doc_t = _restore_traditional_doc(nlp, [t0, t1], orig_text)
    assert [t.text for t in doc_t] == ["台灣", "新聞"]


def test_detect_passive_zh_recognizes_traditional_marker() -> None:
    child = SimpleNamespace(text="經", dep_="prep")
    verb = SimpleNamespace(text="通過", head=None, i=1, children=[child])
    verb.head = verb
    is_passive, markers = _detect_passive_zh(verb, [child, verb])
    assert is_passive is True
    assert "經" in markers


def test_render_diff_report_escapes_rich_markup_brackets() -> None:
    art_a = ParsedArticle(
        article_id="[A] outlet",
        sentences=["測試句子一。"],
        svo_records=[SVORecord(sentence="測試句子一。", subject="甲", verb="說", is_passive=True)],
        entity_modifiers=[EntityModifier(entity_name="[機關]", entity_type="ORG", modifiers=["重要"])],
    )
    art_b = ParsedArticle(
        article_id="[B] outlet",
        sentences=["測試句子二。"],
        svo_records=[],
        entity_modifiers=[],
    )
    report = DiffReport(
        article_a_id=art_a.article_id,
        article_b_id=art_b.article_id,
        alignments=[SentenceAlignment(sent_a="測試句子一。", sent_b="測試句子二。", similarity_score=0.5)],
        unshared_claims_a=["[A] claim"],
        unshared_claims_b=["[B] claim"],
        passive_ratio_a=1.0,
        passive_ratio_b=0.0,
    )
    # Should not raise rich.errors.MarkupError
    render_diff_report(report, art_a, art_b)


def test_compute_coverage_rounds_passive_ratio_on_empty_article() -> None:
    art_a = ParsedArticle(
        article_id="a",
        sentences=["句子一。", "句子二。", "句子三。"],
        svo_records=[
            SVORecord(sentence="句子一。", verb="被查", is_passive=True),
            SVORecord(sentence="句子二。", verb="說明", is_passive=False),
            SVORecord(sentence="句子三。", verb="指出", is_passive=False),
        ],
    )
    art_b = ParsedArticle(article_id="b", sentences=[], svo_records=[])
    report = compute_coverage(art_a, art_b)
    assert report.passive_ratio_a == 0.3333
    assert report.passive_ratio_b == 0.0


def test_ui_server_job_validation_and_eviction() -> None:
    _jobs.clear()
    with pytest.raises(ValueError, match="Invalid job_id"):
        _new_job("bad id with spaces!")

    jid = _new_job("valid-job-1")
    with pytest.raises(ValueError, match="already exists"):
        _new_job(jid)

    for idx in range(_MAX_JOBS + 5):
        _new_job(f"job-{idx}")
    assert len(_jobs) <= _MAX_JOBS
    assert _safe_article_stem("../../etc/passwd.txt", "fallback") == "passwd"


def test_analyze_event_articles_supports_partial_cached_parsed() -> None:
    cached_a = ParsedArticle(article_id="A", sentences=["行政院今天正式宣布新政策。"])
    cached_b = ParsedArticle(article_id="B", sentences=["行政院今天正式宣布這項新政策。"])

    def fake_embed(texts: list[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    res = analyze_event_articles(
        [
            {"title": "標題A", "lead": "導言A", "source": "媒體A", "url": "https://a.test/1", "published_at": "2026-12-04T08:00:00+08:00"},
            {"title": "標題B", "lead": "導言B", "source": "媒體B", "url": "https://b.test/1", "published_at": "2026-12-04T08:00:00+08:00"},
        ],
        date="2026-12-04",
        parsed_articles=[cached_a, cached_b],
        embed_fn=fake_embed,
    )
    assert res["source_count"] == 2


def test_framing_clusters_scales_k_and_avoids_single_outlet_collapse() -> None:
    from news_deframe.analysis.framing_clusters import cluster_articles
    from news_deframe.analysis.schemas import ClaimCluster, EntityOutletMatrix, EntityOutletProfile

    aids = [f"o{i}" for i in range(12)]
    articles = [
        ParsedArticle(
            article_id=aid,
            sentences=[f"句{i}。"] * (2 + (i % 4)),
            svo_records=[
                SVORecord(sentence=f"句{i}。", verb="表示", is_passive=(i % 3 == 0))
            ],
        )
        for i, aid in enumerate(aids)
    ]
    matrix = EntityOutletMatrix(
        entity_names=["甲"],
        article_ids=aids,
        profiles=[
            EntityOutletProfile(
                entity_name="甲",
                article_id=aid,
                total_mentions=2,
                subject_count=1 + (i % 2),
                object_count=1,
                passive_count=1 if i % 3 == 0 else 0,
            )
            for i, aid in enumerate(aids)
        ],
    )
    # 5 shared claims creating distinct framing profiles
    shared_claims = [
        ClaimCluster(cluster_id=f"s{g}", representative=f"shared {g}", article_ids=group, coverage_count=len(group), total_articles=12, coverage_ratio=len(group) / 12)
        for g, group in enumerate([
            ["o0", "o1", "o2"],
            ["o3", "o4", "o5"],
            ["o6", "o7"],
            ["o8", "o9"],
            ["o10", "o11"],
        ])
    ]
    # Heavy single-outlet noise claims (would previously cause [10, 1, 1] collapse)
    noise_claims = [
        ClaimCluster(cluster_id=f"n{i}_{j}", representative=f"unique {i} {j}", article_ids=[aid], coverage_count=1, total_articles=12, coverage_ratio=1 / 12)
        for i, aid in enumerate(aids)
        for j in range(4)
    ]

    clusters = cluster_articles(articles, matrix, shared_claims + noise_claims, n_clusters=None)
    assert len(clusters) == 5
    assert max(len(c.article_ids) for c in clusters) <= 6
    assert [len(c.article_ids) for c in clusters] == sorted((len(c.article_ids) for c in clusters), reverse=True)

    # Small event (n=3) still caps cleanly at <= 3 clusters
    small_clusters = cluster_articles(articles[:3], matrix, [], n_clusters=None)
    assert len(small_clusters) <= 3


def test_analyze_event_articles_populates_cluster_focus_and_top_verbs() -> None:
    def fake_embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "開除" in t:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return np.array(vecs, dtype=np.float32)

    pa = [
        ParsedArticle(
            article_id="A",
            sentences=["國民黨強調一律開除黨籍。"],
            svo_records=[SVORecord(sentence="國民黨強調一律開除黨籍。", verb="開除", is_passive=False)],
        ),
        ParsedArticle(
            article_id="B",
            sentences=["國民黨表示違紀一律開除黨籍。"],
            svo_records=[SVORecord(sentence="國民黨表示違紀一律開除黨籍。", verb="開除", is_passive=False)],
        ),
        ParsedArticle(
            article_id="C",
            sentences=["議員強調自己是為落實藍白合作。"],
            svo_records=[SVORecord(sentence="議員強調自己是為落實藍白合作。", verb="落實", is_passive=False)],
        ),
    ]
    res = analyze_event_articles(
        [
            {"title": "標題A", "lead": "導言A", "source": "媒體A", "url": "https://a.test/1", "published_at": "2026-12-25T08:00:00+08:00"},
            {"title": "標題B", "lead": "導言B", "source": "媒體B", "url": "https://b.test/1", "published_at": "2026-12-25T08:05:00+08:00"},
            {"title": "標題C", "lead": "導言C", "source": "媒體C", "url": "https://c.test/1", "published_at": "2026-12-25T08:10:00+08:00"},
        ],
        date="2026-12-25",
        parsed_articles=pa,
        embed_fn=fake_embed,
    )
    assert len(res["framing_clusters"]) >= 1
    for fc in res["framing_clusters"]:
        assert "focus_claim" in fc
        assert "top_verbs" in fc
        assert isinstance(fc["top_verbs"], list)
    assert any(fc["focus_claim"] and "開除" in fc["focus_claim"] for fc in res["framing_clusters"])
