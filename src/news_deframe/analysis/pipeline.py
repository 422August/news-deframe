"""Structured multi-article event analysis pipeline for JSON export.

Wraps the existing spaCy + transformer framing pipeline (:func:`clean_article_text`,
:func:`get_nlp`, :func:`extract_svo`, :func:`extract_entity_modifiers`, and
:func:`run_event_analysis`) into a clean, JSON-serialisable API that accepts a
list of articles belonging to the same news event and returns a structured
framing comparison dictionary.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone, timedelta
from typing import Any, Callable, Sequence

import numpy as np
from pydantic import BaseModel, Field

from news_deframe.analysis.consensus import CoverageThresholds
from news_deframe.analysis.event import run_event_analysis
from news_deframe.analysis.schemas import (
    ClaimCluster,
    EntityOutletMatrix,
    EventAnalysis,
    FramingCluster,
)
from news_deframe.parser.article_loader import clean_article_text
from news_deframe.parser.entities import extract_entity_modifiers
from news_deframe.parser.spacy_loader import get_nlp
from news_deframe.parser.svo import extract_svo
from news_deframe.schemas import ParsedArticle

_TAIPEI_TZ = timezone(timedelta(hours=8))

# ── Public Input / Output Schemas ─────────────────────────────────────────────


class EventArticleInput(BaseModel):
    """Input metadata and text for one article in a news event."""

    title: str = Field(..., min_length=1)
    lead: str = Field(default="")
    source: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    published_at: str = Field(..., description="ISO-8601 timestamp")
    article_id: str | None = Field(
        default=None,
        description="Optional unique identifier; auto-derived from source if omitted",
    )


class OutletFramingComparison(BaseModel):
    """Framing profile for a single outlet's coverage of the event."""

    article_id: str
    source: str
    title: str
    lead: str
    url: str
    published_at: str
    passive_ratio: float = Field(ge=0.0, le=1.0)
    passive_count: int = Field(ge=0)
    svo_count: int = Field(ge=0)
    voice_markers: list[str] = Field(default_factory=list)
    framing_cluster_id: int | None = None
    framing_cluster_label: str | None = None
    key_verbs: list[str] = Field(default_factory=list)
    evaluative_modifiers: list[dict[str, Any]] = Field(default_factory=list)
    unique_claims: list[str] = Field(default_factory=list)


class WordingDifference(BaseModel):
    """Cross-outlet wording and evaluative modifier contrast for a shared target."""

    target: str
    target_type: str
    by_outlet: dict[str, list[str]] = Field(default_factory=dict)


class ActorFramingComparison(BaseModel):
    """Cross-outlet agency/patient framing comparison for a named actor."""

    entity_name: str
    agency_gap: float = Field(ge=0.0, le=1.0)
    outlets: list[dict[str, Any]] = Field(default_factory=list)


class ClaimComparisonItem(BaseModel):
    """Claim coverage comparison across outlets."""

    cluster_id: str
    representative: str
    coverage_count: int = Field(ge=0)
    total_articles: int = Field(ge=1)
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    coverage_category: str
    outlets_present: list[str] = Field(default_factory=list)
    outlets_absent: list[str] = Field(default_factory=list)
    source_sentences: list[dict[str, Any]] = Field(default_factory=list)


class StructuredEventResult(BaseModel):
    """Complete JSON-ready event framing comparison for static site rendering."""

    event_id: str
    slug: str
    date: str
    updated_at: str
    headline: str
    neutral_summary: str
    key_entities: list[str] = Field(default_factory=list)
    source_count: int = Field(ge=1)
    article_count: int = Field(ge=2)
    sources: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)
    articles: list[OutletFramingComparison] = Field(default_factory=list)
    wording_differences: list[WordingDifference] = Field(default_factory=list)
    actor_framing: list[ActorFramingComparison] = Field(default_factory=list)
    claims: list[ClaimComparisonItem] = Field(default_factory=list)
    framing_clusters: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


# ── Parsing & Slug Helpers ────────────────────────────────────────────────────


def parse_article_text(
    text: str,
    article_id: str,
    *,
    nlp: Any | None = None,
) -> ParsedArticle:
    """Run the full spaCy NLP pipeline on *text* and return a :class:`ParsedArticle`.

    Mirrors the CLI parsing logic (including decimal-split sentence reconnection
    for Chinese spaCy tokenization) while allowing callers to pass a pre-loaded
    ``nlp`` pipeline for batch efficiency.
    """
    cleaned_text = clean_article_text(text)
    pipeline = nlp if nlp is not None else get_nlp(cleaned_text)
    doc = pipeline(cleaned_text)

    # Reconnect decimal-split fragments in Chinese spaCy tokenization
    raw_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    sentences: list[str] = []
    for s in raw_sentences:
        if sentences and re.search(r"\d+\.$", sentences[-1]) and re.match(r"^\d+", s):
            sentences[-1] = sentences[-1] + s
        else:
            sentences.append(s)

    svo_records = extract_svo(doc)
    entity_modifiers = extract_entity_modifiers(doc)

    return ParsedArticle(
        article_id=article_id,
        svo_records=svo_records,
        entity_modifiers=entity_modifiers,
        sentences=sentences,
    )


def _sanitize_slug_token(token: str) -> str:
    """Keep only lowercase ASCII alphanumerics and CJK Unified Ideographs."""
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", token.lower())
    return cleaned.strip("-")


def generate_event_slug(
    date_str: str,
    headline: str,
    entities: Sequence[str] = (),
) -> str:
    """Generate a unique, SEO-friendly, filesystem-safe event slug.

    Format: ``YYYY-MM-DD-<keywords>-<6char-sha1>`` (capped at ~64 chars).
    """
    safe_date = re.sub(r"[^0-9-]", "", date_str)[:10] or datetime.now(_TAIPEI_TZ).strftime("%Y-%m-%d")
    digest = hashlib.sha1(f"{safe_date}:{headline}".encode("utf-8")).hexdigest()[:6]

    keyword_parts: list[str] = []
    for ent in entities:
        tok = _sanitize_slug_token(ent)
        if tok and tok not in keyword_parts:
            keyword_parts.append(tok)
        if len(keyword_parts) >= 3:
            break

    if not keyword_parts:
        head_tok = _sanitize_slug_token(headline)
        if head_tok:
            keyword_parts.append(head_tok[:24].strip("-"))

    body = "-".join(p for p in keyword_parts if p)
    # Reserve space for "<date>-" (11 chars) and "-<6char-sha1>" (7 chars) -> max 46 chars body
    if len(body) > 46:
        body = body[:46].rstrip("-")

    if body:
        return f"{safe_date}-{body}-{digest}"
    return f"{safe_date}-event-{digest}"


# ── Aggregation Helpers ───────────────────────────────────────────────────────


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = item.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _assign_unique_article_ids(items: Sequence[EventArticleInput]) -> list[EventArticleInput]:
    seen: dict[str, int] = {}
    normalized: list[EventArticleInput] = []
    for idx, item in enumerate(items, start=1):
        base = item.article_id or re.sub(r"\s+", "_", item.source.strip()) or f"outlet_{idx}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        aid = base if count == 1 else f"{base}_{count}"
        normalized.append(item.model_copy(update={"article_id": aid}))
    return normalized


def _pick_neutral_headline(
    items: Sequence[EventArticleInput],
    parsed_by_id: dict[str, ParsedArticle],
    analysis: EventAnalysis,
) -> str:
    """Pick a representative headline favouring low passive ratio & high shared claims."""
    shared_counts: dict[str, int] = {item.article_id or "": 0 for item in items}
    for claim in analysis.claim_clusters:
        if claim.coverage_count >= 2:
            for aid in claim.article_ids:
                shared_counts[aid] = shared_counts.get(aid, 0) + 1

    def _score(item: EventArticleInput) -> tuple[float, int, int]:
        aid = item.article_id or ""
        pa = parsed_by_id.get(aid)
        svo = pa.svo_records if pa else []
        passive = sum(1 for r in svo if r.is_passive) / len(svo) if svo else 0.0
        # Higher shared_counts, lower passive ratio, shorter clean headline
        return (-shared_counts.get(aid, 0), passive, len(item.title))

    best = min(items, key=_score)
    return best.title.strip()


def _build_neutral_summary(
    items: Sequence[EventArticleInput],
    analysis: EventAnalysis,
    lang: str = "zh",
) -> str:
    """Build a concise, neutral summary from shared claims or medoid lead."""
    max_len = 260 if lang == "en" else 180
    shared_reps: list[str] = []
    for claim in analysis.claim_clusters:
        if claim.coverage_count >= 2:
            rep = claim.representative.strip()
            if rep and rep not in shared_reps:
                shared_reps.append(rep)
        if len(shared_reps) >= 2:
            break

    if shared_reps:
        joined = " ".join(shared_reps)
        if len(joined) <= max_len:
            return joined
        return joined[: max_len - 3].rstrip("，、；,. ") + "…"

    # Fallback: first sentence of longest lead + outlet coverage note
    leads = [item.lead.strip() for item in items if item.lead.strip()]
    if leads:
        first_lead = max(leads, key=len)
        first_sent = re.split(r"(?<=[.!?])\s+|[。！？\n]", first_lead, maxsplit=1)[0].strip()
        if first_sent:
            if lang == "en":
                summary = first_sent if first_sent.endswith((".", "!", "?")) else f"{first_sent}."
            else:
                summary = first_sent if first_sent.endswith(("。", "！", "？")) else f"{first_sent}。"
            return summary if len(summary) <= max_len else summary[: max_len - 3].rstrip() + "…"

    if lang == "en":
        sources_str = ", ".join(_dedupe_preserve_order([i.source for i in items[:4]]))
        return f"This event was covered by {len({i.source for i in items})} outlets (including {sources_str})."
    sources_str = "、".join(_dedupe_preserve_order([i.source for i in items[:4]]))
    return f"本事件共有 {len({i.source for i in items})} 家媒體（{sources_str}等）報導相關進展。"


def _is_valid_target(target: str) -> bool:
    """Structural guard: require >=2 chars and reject URL/HTML markup fragments."""
    t = target.strip()
    if len(t) < 2:
        return False
    if any(tok in t.lower() for tok in ("http", "href", "target=", "<", ">", "oc=")):
        return False
    return True


def _is_valid_modifier(mod: str) -> bool:
    """Structural guard: require >=2 chars and reject URL/HTML markup fragments."""
    m = mod.strip()
    if len(m) < 2:
        return False
    if any(tok in m.lower() for tok in ("http", "href", "target=", "<", ">", "oc=")):
        return False
    return True


def _build_wording_differences(
    items: Sequence[EventArticleInput],
    parsed_by_id: dict[str, ParsedArticle],
    source_by_id: dict[str, str],
    matrix: EntityOutletMatrix,
) -> list[WordingDifference]:
    """Compare evaluative modifiers & action verbs across outlets for shared targets.

    Only retains targets that appear in >=2 distinct outlets with genuinely
    different modifiers or framing verbs (no identical-wording padding).
    """
    target_map: dict[str, dict[str, Any]] = {}

    for item in items:
        aid = item.article_id or ""
        source = source_by_id[aid]
        pa = parsed_by_id.get(aid)
        if not pa:
            continue
        for em in pa.entity_modifiers:
            target = em.entity_name.strip()
            if not _is_valid_target(target):
                continue
            valid_mods = [m.strip() for m in em.modifiers if _is_valid_modifier(m)]
            if not valid_mods:
                continue
            entry = target_map.setdefault(
                target,
                {"target_type": em.entity_type, "by_outlet": {}},
            )
            bucket = entry["by_outlet"].setdefault(source, [])
            for mod in valid_mods:
                if mod not in bucket:
                    bucket.append(mod)

    # Also incorporate differing framing verbs associated with canonical actors
    actor_verbs_by_entity: dict[str, dict[str, list[str]]] = {}
    for prof in matrix.profiles:
        if prof.total_mentions <= 0 or not _is_valid_target(prof.entity_name):
            continue
        src = source_by_id.get(prof.article_id, prof.article_id)
        verbs = [v.strip() for v in prof.associated_verbs if len(v.strip()) >= 2]
        if not verbs:
            continue
        bucket = actor_verbs_by_entity.setdefault(prof.entity_name, {}).setdefault(src, [])
        for v in verbs:
            if v not in bucket:
                bucket.append(v)

    for entity_name, src_verbs in actor_verbs_by_entity.items():
        if len(src_verbs) < 2:
            continue
        distinct_v = {tuple(sorted(v[:4])) for v in src_verbs.values()}
        if len(distinct_v) >= 2 and entity_name not in target_map:
            target_map[entity_name] = {
                "target_type": "ACTOR_VERB",
                "by_outlet": {src: v[:4] for src, v in src_verbs.items()},
            }

    differing: list[tuple[int, int, WordingDifference]] = []
    for target, data in target_map.items():
        by_outlet: dict[str, list[str]] = {
            src: _dedupe_preserve_order(mods)
            for src, mods in data["by_outlet"].items()
            if mods
        }
        if len(by_outlet) < 2:
            continue
        distinct_sets = {tuple(sorted(v)) for v in by_outlet.values()}
        if len(distinct_sets) < 2:
            continue

        wd = WordingDifference(
            target=target,
            target_type=data["target_type"],
            by_outlet=by_outlet,
        )
        differing.append((len(by_outlet), sum(len(v) for v in by_outlet.values()), wd))

    differing.sort(key=lambda x: (-x[0], -x[1], x[2].target))
    return [x[2] for x in differing[:12]]


def _build_actor_framing(
    matrix: EntityOutletMatrix,
    source_by_id: dict[str, str],
) -> list[ActorFramingComparison]:
    """Build cross-outlet actor framing comparison sorted by presence & agency gap."""
    profiles_by_entity: dict[str, dict[str, dict[str, Any]]] = {}
    for prof in matrix.profiles:
        src = source_by_id.get(prof.article_id, prof.article_id)
        bucket = profiles_by_entity.setdefault(prof.entity_name, {})
        if src not in bucket or prof.total_mentions > bucket[src]["total_mentions"]:
            bucket[src] = {
                "article_id": prof.article_id,
                "source": src,
                "total_mentions": prof.total_mentions,
                "subject_count": prof.subject_count,
                "object_count": prof.object_count,
                "passive_count": prof.passive_count,
                "agent_ratio": round(prof.agent_ratio, 4),
                "patient_ratio": round(prof.patient_ratio, 4),
                "passive_ratio": round(prof.passive_ratio, 4),
                "modifiers": list(prof.modifiers),
                "associated_verbs": list(prof.associated_verbs),
            }

    comparisons: list[tuple[int, float, ActorFramingComparison]] = []
    for entity_name in matrix.entity_names:
        if not _is_valid_target(entity_name):
            continue
        outlets = list(profiles_by_entity.get(entity_name, {}).values())
        active_outlets = [o for o in outlets if o["total_mentions"] > 0]
        if not active_outlets:
            continue
        ratios = [o["agent_ratio"] for o in active_outlets]
        agency_gap = round(max(ratios) - min(ratios), 4) if len(ratios) >= 2 else 0.0
        comp = ActorFramingComparison(
            entity_name=entity_name,
            agency_gap=agency_gap,
            outlets=active_outlets,
        )
        comparisons.append((len(active_outlets), agency_gap, comp))

    comparisons.sort(key=lambda x: (-x[0], -x[1], x[2].entity_name))
    return [c[2] for c in comparisons[:10]]


def _build_claims_comparison(
    analysis: EventAnalysis,
    source_by_id: dict[str, str],
) -> list[ClaimComparisonItem]:
    """Convert claim clusters + consensus metadata into display-ready items."""
    consensus_map = {cc.cluster_id: cc for cc in analysis.consensus_view.claims}
    items: list[ClaimComparisonItem] = []

    for cluster in analysis.claim_clusters[:15]:
        cc = consensus_map.get(cluster.cluster_id)
        present_ids = cc.outlets_present if cc else cluster.article_ids
        absent_ids = cc.outlets_absent if cc else [
            aid for aid in analysis.article_ids if aid not in cluster.article_ids
        ]
        category = cc.coverage_category if cc else (
            "Single-outlet" if cluster.coverage_count == 1 else "Minority coverage"
        )
        if cluster.coverage_count == 1:
            category = "Single-outlet"

        source_sentences = [
            {
                "article_id": s.article_id,
                "source": source_by_id.get(s.article_id, s.article_id),
                "text": s.text,
                "similarity": round(s.similarity, 4),
            }
            for s in cluster.sources
        ]

        items.append(
            ClaimComparisonItem(
                cluster_id=cluster.cluster_id,
                representative=cluster.representative,
                coverage_count=cluster.coverage_count,
                total_articles=cluster.total_articles,
                coverage_ratio=round(cluster.coverage_ratio, 4),
                coverage_category=category,
                outlets_present=_dedupe_preserve_order(
                    [source_by_id.get(aid, aid) for aid in present_ids]
                ),
                outlets_absent=_dedupe_preserve_order(
                    [source_by_id.get(aid, aid) for aid in absent_ids]
                ),
                source_sentences=source_sentences,
            )
        )

    return items


def _build_cluster_focus(
    fc: FramingCluster,
    analysis: EventAnalysis,
    parsed_by_id: dict[str, ParsedArticle],
    lang: str = "zh",
) -> tuple[str | None, list[str]]:
    """Derive objective, non-ideological focus claim and distinctive verbs for one framing cluster."""
    member_ids = set(fc.article_ids)
    n_in = len(member_ids)
    if n_in == 0:
        return None, []
    n_out = max(1, len(analysis.article_ids) - n_in)

    # 1. Highest-lift representative claim inside this cluster
    max_len = 110 if lang == "en" else 72
    best_claim: tuple[tuple[int, float, int, int], str] | None = None
    for cc in analysis.claim_clusters:
        in_cnt = sum(1 for aid in cc.article_ids if aid in member_ids)
        if in_cnt == 0:
            continue
        out_cnt = cc.coverage_count - in_cnt
        lift = (in_cnt / n_in) - (out_cnt / n_out)
        if lift <= 0:
            continue
        rep = cc.representative.strip()
        if not rep:
            continue
        score = (1 if (n_in >= 2 and in_cnt >= 2) else 0, round(lift, 4), in_cnt, -len(rep))
        if best_claim is None or score > best_claim[0]:
            best_claim = (score, rep)

    focus_claim: str | None = None
    if best_claim is not None:
        rep = best_claim[1]
        focus_claim = rep if len(rep) <= max_len else f"{rep[: max_len - 1].rstrip('，、；,. ')}…"

    # 2. Distinctive SVO verbs appearing more often inside this cluster than outside
    in_verb_counts: dict[str, int] = {}
    out_verb_counts: dict[str, int] = {}
    for aid in analysis.article_ids:
        pa = parsed_by_id.get(aid)
        if not pa:
            continue
        seen_verbs = {r.verb.strip() for r in pa.svo_records if r.verb and len(r.verb.strip()) >= 2}
        target_map = in_verb_counts if aid in member_ids else out_verb_counts
        for verb in seen_verbs:
            target_map[verb] = target_map.get(verb, 0) + 1

    ranked_verbs = sorted(
        in_verb_counts.items(),
        key=lambda kv: (kv[1] - 0.5 * out_verb_counts.get(kv[0], 0), kv[1], kv[0]),
        reverse=True,
    )
    top_verbs = [v for v, _ in ranked_verbs[:4]]
    return focus_claim, top_verbs


def _build_highlights(
    articles: Sequence[OutletFramingComparison],
    wording_diffs: Sequence[WordingDifference],
    actor_framing: Sequence[ActorFramingComparison],
    claims: Sequence[ClaimComparisonItem],
    lang: str = "zh",
) -> list[str]:
    """Generate 2–4 strictly objective structural framing observations."""
    highlights: list[str] = []

    # 1. Wording / framing verb contrasts across outlets
    for wd in wording_diffs[:2]:
        if lang == "en":
            parts = [
                f"{src} used {', '.join(repr(m) for m in mods[:2])}"
                for src, mods in list(wd.by_outlet.items())[:3]
                if mods
            ]
            if len(parts) >= 2:
                highlights.append(f"On \"{wd.target}\", {'; '.join(parts)}.")
        else:
            parts = [
                f"{src}使用「{'、'.join(mods[:2])}」"
                for src, mods in list(wd.by_outlet.items())[:3]
                if mods
            ]
            if len(parts) >= 2:
                highlights.append(f"針對「{wd.target}」的用語，{'；'.join(parts)}。")

    # 2. Shared vs single-outlet claim distribution
    shared_n = sum(1 for c in claims if c.coverage_count >= 2)
    single_n = sum(1 for c in claims if c.coverage_count == 1)
    if claims:
        if lang == "en":
            highlights.append(
                f"Of {len(claims)} identified claims, {shared_n} were reported by multiple outlets "
                f"and {single_n} appeared in a single outlet."
            )
        else:
            highlights.append(
                f"在識別出的 {len(claims)} 項事實陳述中，有 {shared_n} 項獲多家媒體共同報導，"
                f"{single_n} 項僅見於單一媒體報導。"
            )

    # 3. Framing cluster count across outlets
    cluster_labels = {
        a.framing_cluster_label for a in articles if a.framing_cluster_label
    }
    if len(cluster_labels) >= 2:
        if lang == "en":
            highlights.append(
                f"Based on verb choice and claim coverage structure, articles form {len(cluster_labels)} distinct framing clusters."
            )
        else:
            highlights.append(
                f"依各家報導動詞與事實覆蓋結構，可分為 {len(cluster_labels)} 種不同的敘事群組。"
            )

    return highlights[:4]


# ── Main Public Pipeline API ──────────────────────────────────────────────────


def analyze_event_articles(
    articles: Sequence[EventArticleInput | dict[str, Any]],
    *,
    event_id: str | None = None,
    slug: str | None = None,
    date: str | None = None,
    headline: str | None = None,
    threshold: float = 0.60,
    n_framing_clusters: int | None = None,
    coverage_thresholds: CoverageThresholds | None = None,
    parsed_articles: Sequence[ParsedArticle | None] | None = None,
    nlp: Any | None = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    lang: str | None = None,
) -> dict[str, Any]:
    """Analyze multiple articles covering the same news event and return JSON-ready dict.

    Parameters
    ----------
    articles:
        At least 2 articles (:class:`EventArticleInput` or matching dicts).
    event_id:
        Optional identifier for the event; defaults to generated slug.
    slug:
        Optional SEO slug; auto-generated from date, headline, and entities if omitted.
    date:
        Event date string (``YYYY-MM-DD``); defaults to today in ``Asia/Taipei``.
    headline:
        Optional neutral headline override.
    threshold:
        Cosine similarity threshold for claim clustering (default ``0.60``).
    n_framing_clusters:
        Number of unsupervised framing clusters (default ``min(3, len(articles))``).
    coverage_thresholds:
        Optional custom coverage frequency thresholds.
    parsed_articles:
        Optional pre-parsed :class:`ParsedArticle` list (must align by index or
        ``article_id``) to avoid re-running spaCy when already parsed during clustering.
    nlp:
        Optional pre-loaded spaCy ``Language`` instance.
    embed_fn:
        Optional embedding function override (for offline testing).

    Returns
    -------
    dict[str, Any]
        JSON-serialisable dictionary conforming to :class:`StructuredEventResult`.
    """
    if len(articles) < 2:
        raise ValueError(
            f"analyze_event_articles requires at least 2 articles; got {len(articles)}."
        )

    raw_inputs = [
        a if isinstance(a, EventArticleInput) else EventArticleInput.model_validate(a)
        for a in articles
    ]
    norm_inputs = _assign_unique_article_ids(raw_inputs)

    if parsed_articles is not None:
        if len(parsed_articles) != len(norm_inputs):
            raise ValueError(
                "parsed_articles length must match articles length "
                f"({len(parsed_articles)} != {len(norm_inputs)})."
            )
        parsed = [
            pa.model_copy(update={"article_id": item.article_id})
            if pa is not None
            else parse_article_text(
                f"{item.title}\n{item.lead}".strip(),
                item.article_id or f"outlet_{i}",
                nlp=nlp,
            )
            for i, (pa, item) in enumerate(zip(parsed_articles, norm_inputs), start=1)
        ]
    else:
        parsed = [
            parse_article_text(
                f"{item.title}\n{item.lead}".strip(),
                item.article_id or f"outlet_{i}",
                nlp=nlp,
            )
            for i, item in enumerate(norm_inputs, start=1)
        ]

    parsed_by_id = {pa.article_id: pa for pa in parsed}
    source_by_id = {item.article_id or "": item.source for item in norm_inputs}

    date_str = date or datetime.now(_TAIPEI_TZ).strftime("%Y-%m-%d")
    temp_event_id = event_id or "event"

    analysis = run_event_analysis(
        event_id=temp_event_id,
        articles=parsed,
        threshold=threshold,
        n_framing_clusters=n_framing_clusters,
        coverage_thresholds=coverage_thresholds,
        embed_fn=embed_fn,
    )

    resolved_headline = (
        headline.strip()
        if headline and headline.strip()
        else _pick_neutral_headline(norm_inputs, parsed_by_id, analysis)
    )

    # Key entities from entity_outlet_matrix, falling back to entity_modifiers
    key_entities = list(analysis.entity_outlet_matrix.entity_names[:8])
    if not key_entities:
        fallback_ents: list[str] = []
        for pa in parsed:
            for em in pa.entity_modifiers:
                if em.entity_type not in {"VERB_ACTION", "EVENT_NOUN"}:
                    fallback_ents.append(em.entity_name)
        key_entities = _dedupe_preserve_order(fallback_ents)[:8]

    resolved_slug = slug or generate_event_slug(date_str, resolved_headline, key_entities)
    resolved_event_id = event_id or resolved_slug

    from news_deframe.parser.spacy_loader import detect_language

    resolved_lang = lang or detect_language(
        " ".join(f"{item.title} {item.lead}" for item in norm_inputs[:3])
    )

    # Map article_id -> framing cluster
    cluster_by_aid: dict[str, FramingCluster] = {}
    framing_clusters_out: list[dict[str, Any]] = []
    for fc in analysis.framing_clusters:
        for aid in fc.article_ids:
            cluster_by_aid[aid] = fc
        focus_claim, top_verbs = _build_cluster_focus(
            fc, analysis, parsed_by_id, lang=resolved_lang
        )
        framing_clusters_out.append(
            {
                "cluster_id": fc.cluster_id,
                "label": fc.label,
                "article_ids": list(fc.article_ids),
                "sources": _dedupe_preserve_order(
                    [source_by_id.get(aid, aid) for aid in fc.article_ids]
                ),
                "centroid_description": dict(fc.centroid_description),
                "focus_claim": focus_claim,
                "top_verbs": top_verbs,
            }
        )

    # Single-outlet claims per article_id
    unique_claims_by_aid: dict[str, list[str]] = {}
    for cc in analysis.claim_clusters:
        if cc.coverage_count == 1 and cc.article_ids:
            sole_aid = cc.article_ids[0]
            unique_claims_by_aid.setdefault(sole_aid, []).append(cc.representative)

    # Per-outlet framing comparison records
    article_comparisons: list[OutletFramingComparison] = []
    for item in norm_inputs:
        aid = item.article_id or ""
        pa = parsed_by_id[aid]
        svo = pa.svo_records
        passive_count = sum(1 for r in svo if r.is_passive)
        svo_count = len(svo)
        passive_ratio = round(passive_count / svo_count, 4) if svo_count else 0.0
        voice_markers = _dedupe_preserve_order(
            [m for r in svo for m in r.voice_markers]
        )
        key_verbs = _dedupe_preserve_order([r.verb for r in svo if r.verb])[:8]

        seen_mods: dict[tuple[str, str], list[str]] = {}
        for em in pa.entity_modifiers:
            if not _is_valid_target(em.entity_name):
                continue
            valid_mods = [m.strip() for m in em.modifiers if _is_valid_modifier(m)]
            if not valid_mods:
                continue
            key = (em.entity_name.strip(), em.entity_type)
            bucket = seen_mods.setdefault(key, [])
            for m in valid_mods:
                if m not in bucket:
                    bucket.append(m)

        evaluative_modifiers = [
            {"target": target, "target_type": ttype, "modifiers": mods}
            for (target, ttype), mods in seen_mods.items()
        ][:12]

        fc = cluster_by_aid.get(aid)
        article_comparisons.append(
            OutletFramingComparison(
                article_id=aid,
                source=item.source,
                title=item.title,
                lead=item.lead,
                url=item.url,
                published_at=item.published_at,
                passive_ratio=passive_ratio,
                passive_count=passive_count,
                svo_count=svo_count,
                voice_markers=voice_markers,
                framing_cluster_id=fc.cluster_id if fc else None,
                framing_cluster_label=fc.label if fc else None,
                key_verbs=key_verbs,
                evaluative_modifiers=evaluative_modifiers,
                unique_claims=unique_claims_by_aid.get(aid, [])[:5],
            )
        )

    wording_diffs = _build_wording_differences(
        norm_inputs, parsed_by_id, source_by_id, analysis.entity_outlet_matrix
    )
    actor_framing = _build_actor_framing(analysis.entity_outlet_matrix, source_by_id)
    claims_out = _build_claims_comparison(analysis, source_by_id)
    neutral_summary = _build_neutral_summary(norm_inputs, analysis, lang=resolved_lang)
    highlights = _build_highlights(
        article_comparisons, wording_diffs, actor_framing, claims_out, lang=resolved_lang
    )

    sources_list = _dedupe_preserve_order([item.source for item in norm_inputs])
    passive_ratios = [a.passive_ratio for a in article_comparisons]
    metrics = {
        "avg_passive_ratio": round(sum(passive_ratios) / len(passive_ratios), 4)
        if passive_ratios
        else 0.0,
        "max_passive_ratio": round(max(passive_ratios), 4) if passive_ratios else 0.0,
        "min_passive_ratio": round(min(passive_ratios), 4) if passive_ratios else 0.0,
        "shared_claim_count": sum(1 for c in claims_out if c.coverage_count >= 2),
        "single_outlet_claim_count": sum(1 for c in claims_out if c.coverage_count == 1),
        "entity_count": len(analysis.entity_outlet_matrix.entity_names),
        "framing_cluster_count": len(analysis.framing_clusters),
    }

    result = StructuredEventResult(
        event_id=resolved_event_id,
        slug=resolved_slug,
        date=date_str,
        updated_at=datetime.now(_TAIPEI_TZ).isoformat(timespec="seconds"),
        headline=resolved_headline,
        neutral_summary=neutral_summary,
        key_entities=key_entities,
        source_count=len(sources_list),
        article_count=len(article_comparisons),
        sources=sources_list,
        highlights=highlights,
        articles=article_comparisons,
        wording_differences=wording_diffs,
        actor_framing=actor_framing,
        claims=claims_out,
        framing_clusters=framing_clusters_out,
        metrics=metrics,
    )
    return result.model_dump(mode="json")


def analyze_event_articles_json(
    articles: Sequence[EventArticleInput | dict[str, Any]],
    *,
    indent: int = 2,
    **kwargs: Any,
) -> str:
    """Convenience wrapper returning a formatted UTF-8 JSON string."""
    payload = analyze_event_articles(articles, **kwargs)
    return json.dumps(payload, ensure_ascii=False, indent=indent)
