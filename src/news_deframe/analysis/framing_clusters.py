"""Unsupervised article framing cluster construction.

Approach
--------
1.  Build a numeric feature vector for each article from available structural
    signals (passive ratio, mean entity agency, claim coverage participation,
    sentence count, entity count).
2.  Normalise the feature matrix to zero mean, unit variance.
3.  Cluster articles using k-means (via ``sklearn``) or a deterministic
    agglomerative fallback when sklearn is unavailable.
4.  Return neutral labels: "Framing Cluster 1", "Framing Cluster 2", \u2026

No ideological labels are inferred.  The centroid description exposes mean
feature values so a human analyst can understand why articles were grouped.

The algorithm is intentionally modular \u2014 the ``cluster_fn`` parameter of
:func:`cluster_articles` can accept any callable with the signature::

    def cluster_fn(feature_matrix: np.ndarray, n_clusters: int) -> list[int]: ...

which maps the ``(n_articles, n_features)`` matrix to a list of integer
cluster assignments (0-indexed).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from news_deframe.schemas import ParsedArticle
from news_deframe.analysis.schemas import (
    ArticleFramingFeatures,
    ClaimCluster,
    EntityOutletMatrix,
    FramingCluster,
)

# Feature names in the order they appear in the feature vector
_FEATURE_NAMES = [
    "passive_ratio",
    "mean_agent_ratio",
    "mean_patient_ratio",
    "entity_count_norm",
    "sentence_count_norm",
]


def _build_feature_vector(
    article: ParsedArticle,
    matrix: EntityOutletMatrix,
    claim_clusters: list[ClaimCluster],
    all_article_ids: list[str],
) -> ArticleFramingFeatures:
    """Extract a numeric framing feature record for *article*."""
    # Passive ratio from SVO records
    svo = article.svo_records
    passive_ratio = (
        sum(1 for r in svo if r.is_passive) / len(svo) if svo else 0.0
    )

    # Mean agent / patient ratios across profiles for this article
    profiles = [p for p in matrix.profiles if p.article_id == article.article_id]
    if profiles:
        mean_agent = sum(p.agent_ratio for p in profiles) / len(profiles)
        mean_patient = sum(p.patient_ratio for p in profiles) / len(profiles)
    else:
        mean_agent = 0.0
        mean_patient = 0.0

    # Claim coverage participation: 1.0 if article appears in cluster, else 0.0
    claim_vec = [
        1.0 if article.article_id in c.article_ids else 0.0
        for c in claim_clusters
    ]

    return ArticleFramingFeatures(
        article_id=article.article_id,
        passive_ratio=round(passive_ratio, 4),
        mean_agent_ratio=round(mean_agent, 4),
        mean_patient_ratio=round(mean_patient, 4),
        entity_count=len({p.entity_name for p in profiles}),
        sentence_count=len(article.sentences),
        claim_coverage_vector=claim_vec,
    )


def _build_feature_matrix(
    features: list[ArticleFramingFeatures],
) -> np.ndarray:
    """Convert feature records into a numeric ``(n_articles, n_features)`` matrix."""
    rows = []
    for f in features:
        # Normalise counts by dividing by a scale factor (max possible value)
        # so they are approximately in [0, 1] without fitting a scaler.
        entity_norm = f.entity_count / max(f.entity_count, 10)
        sent_norm = f.sentence_count / max(f.sentence_count, 30)
        base = [
            f.passive_ratio,
            f.mean_agent_ratio,
            f.mean_patient_ratio,
            entity_norm,
            sent_norm,
        ]
        row = base + f.claim_coverage_vector
        rows.append(row)
    return np.array(rows, dtype=np.float32)


def _default_n_clusters(n: int) -> int:
    """Choose a balanced default cluster count (aligned with 5 UI color slots)."""
    if n <= 5:
        return min(3, n)
    if n <= 8:
        return 4
    return 5


def _standardize_and_l2_normalize(feature_matrix: np.ndarray) -> np.ndarray:
    """Standardize columns (zero-variance -> 0.0) and L2-normalize each row."""
    mean = feature_matrix.mean(axis=0)
    std = feature_matrix.std(axis=0)
    zero_var = std <= 1e-8
    safe_std = np.where(zero_var, 1.0, std)
    scaled = ((feature_matrix - mean) / safe_std).astype(np.float32)
    if np.any(zero_var):
        scaled[:, zero_var] = 0.0

    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    return (scaled / safe_norms).astype(np.float32)


def _kmeans_cluster(feature_matrix: np.ndarray, n_clusters: int) -> list[int]:
    """Spherical k-means clustering (standardized + L2-normalized rows)."""
    n = len(feature_matrix)
    if n <= 1:
        return [0] * n

    normalized = _standardize_and_l2_normalize(feature_matrix)
    unique_rows = len({tuple(float(v) for v in row) for row in np.round(normalized, 6)})
    effective_k = max(1, min(n_clusters, unique_rows))
    if effective_k == 1:
        return [0] * n

    try:
        from sklearn.cluster import KMeans  # type: ignore[import]

        km = KMeans(
            n_clusters=effective_k,
            random_state=42,
            n_init="auto",
        )
        km.fit(normalized)
        return [int(label) for label in km.labels_]
    except ImportError:
        pass

    # Deterministic fallback: farthest-first initialization + spherical k-means updates
    centroid_indices = [0]
    for _ in range(1, effective_k):
        best_idx = max(
            range(n),
            key=lambda i: min(
                float(np.sum((normalized[i] - normalized[c]) ** 2))
                for c in centroid_indices
            ),
        )
        centroid_indices.append(best_idx)
    centroids = normalized[centroid_indices].copy()

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(50):  # max iterations
        diffs = normalized[:, None, :] - centroids[None, :, :]  # (n, k, d)
        dists = np.sum(diffs ** 2, axis=-1)                     # (n, k)
        labels = np.argmin(dists, axis=1)                       # (n,)
        new_rows = []
        for k in range(effective_k):
            if np.any(labels == k):
                mean_vec = normalized[labels == k].mean(axis=0)
                norm = float(np.linalg.norm(mean_vec))
                new_rows.append(mean_vec / norm if norm > 1e-8 else centroids[k])
            else:
                new_rows.append(centroids[k])
        new_centroids = np.array(new_rows, dtype=np.float32)
        if np.allclose(centroids, new_centroids, atol=1e-6):
            break
        centroids = new_centroids

    return [int(label) for label in labels]


def cluster_articles(
    articles: list[ParsedArticle],
    matrix: EntityOutletMatrix,
    claim_clusters: list[ClaimCluster],
    *,
    n_clusters: int | None = None,
    cluster_fn: Callable[[np.ndarray, int], list[int]] | None = None,
) -> list[FramingCluster]:
    """Cluster articles into framing groups based on structural features.

    Parameters
    ----------
    articles:
        Parsed articles in the event corpus.
    matrix:
        Entity \u00d7 outlet matrix (used for agent/patient ratio features).
    claim_clusters:
        Claim clusters (used for coverage participation features).
    n_clusters:
        Number of framing clusters to produce.  Defaults to
        ``_default_n_clusters(len(articles))`` (3 for <=5, 4 for 6-8, 5 for >=9).
    cluster_fn:
        Optional clustering algorithm override with signature
        ``(feature_matrix, n_clusters) -> list[int]``.

    Returns
    -------
    list[FramingCluster]
        Clusters sorted by descending size (tie-broken by member IDs),
        each with a neutral label.
    """
    n = len(articles)
    if n < 2:
        return []

    k = n_clusters if n_clusters is not None else _default_n_clusters(n)
    k = max(1, min(k, n))

    all_article_ids = [a.article_id for a in articles]

    # Use only discriminative shared claims (2 <= coverage < n) when available so
    # single-outlet one-hot dimensions cannot force degenerate [N-2, 1, 1] splits.
    informative_claims = [c for c in claim_clusters if 2 <= c.coverage_count < n]
    claims_for_features = informative_claims if informative_claims else claim_clusters

    feature_records = [
        _build_feature_vector(a, matrix, claims_for_features, all_article_ids)
        for a in articles
    ]
    feature_matrix = _build_feature_matrix(feature_records)

    fn = cluster_fn or _kmeans_cluster
    labels = fn(feature_matrix, k)

    # Build cluster objects sorted by descending size, then sorted member IDs
    clusters_map: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        clusters_map.setdefault(label, []).append(i)

    ordered_groups = sorted(
        clusters_map.values(),
        key=lambda idxs: (-len(idxs), sorted(articles[i].article_id for i in idxs)),
    )

    result: list[FramingCluster] = []
    for cluster_idx, indices in enumerate(ordered_groups, start=1):
        member_ids = [articles[i].article_id for i in indices]

        # Centroid description: mean of base features for this cluster
        members = feature_matrix[indices]
        n_features = len(_FEATURE_NAMES)
        base = members[:, :n_features].mean(axis=0) if len(members) else np.zeros(n_features)
        centroid_desc = {
            name: round(float(val), 4)
            for name, val in zip(_FEATURE_NAMES, base)
        }

        result.append(
            FramingCluster(
                cluster_id=cluster_idx,
                label=f"Framing Cluster {cluster_idx}",
                article_ids=sorted(member_ids),
                centroid_description=centroid_desc,
            )
        )

    result.sort(key=lambda fc: fc.cluster_id)
    return result
