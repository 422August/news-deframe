"""Event-level multi-article analysis package.

Modules
-------
claims            Claim clustering across articles.
entity_matrix     Entity × outlet framing matrix.
framing_clusters  Unsupervised article framing clusters.
consensus         Consensus / outlier view per claim cluster.
event             Top-level event analysis orchestrator.
pipeline          JSON-ready multi-article framing comparison pipeline.
"""
from news_deframe.analysis.pipeline import (
    EventArticleInput,
    StructuredEventResult,
    analyze_event_articles,
    analyze_event_articles_json,
    generate_event_slug,
    parse_article_text,
)

__all__ = [
    "EventArticleInput",
    "StructuredEventResult",
    "analyze_event_articles",
    "analyze_event_articles_json",
    "generate_event_slug",
    "parse_article_text",
]
