"""news_deframe – public API surface."""
from news_deframe.schemas import (
    SVORecord,
    EntityModifier,
    FramingDescriptor,
    SentenceAlignment,
    ParsedArticle,
    DiffReport,
    SourceSentence,
    ClaimCluster,
    EntityOutletProfile,
    EntityOutletMatrix,
    ArticleFramingFeatures,
    FramingCluster,
    ClaimConsensus,
    ConsensusView,
    EventAnalysis,
)

from news_deframe.analysis.pipeline import (
    EventArticleInput,
    StructuredEventResult,
    analyze_event_articles,
    analyze_event_articles_json,
    parse_article_text,
)

__all__ = [
    "SVORecord",
    "EntityModifier",
    "FramingDescriptor",
    "SentenceAlignment",
    "ParsedArticle",
    "DiffReport",
    "SourceSentence",
    "ClaimCluster",
    "EntityOutletProfile",
    "EntityOutletMatrix",
    "ArticleFramingFeatures",
    "FramingCluster",
    "ClaimConsensus",
    "ConsensusView",
    "EventAnalysis",
    "EventArticleInput",
    "StructuredEventResult",
    "analyze_event_articles",
    "analyze_event_articles_json",
    "parse_article_text",
]
