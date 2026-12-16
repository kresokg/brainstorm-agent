"""Near-duplicate removal (the co-scientist's Proximity agent, simplified).

Uses a local sentence-transformers model when installed (`pip install brainstorm-agent[embeddings]`),
otherwise a TF-IDF cosine fallback with no extra dependencies.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .models import Idea

EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_THRESHOLD = 0.80  # the threshold Si et al. used for duplicate ideas
TFIDF_THRESHOLD = 0.45

_STOP = set("a an the and or for to of in on with by from your you it is are be this that as at into via when then each per".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 2]


def tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    docs = [Counter(_tokens(t)) for t in texts]
    df = Counter(w for d in docs for w in d)
    n = len(docs)
    vecs = []
    for d in docs:
        v = {w: (c / max(sum(d.values()), 1)) * (math.log((1 + n) / (1 + df[w])) + 1) for w, c in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({w: x / norm for w, x in v.items()})
    return vecs


def _cos_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def similarity_matrix(texts: list[str]) -> tuple[list[list[float]], float]:
    """Returns (matrix, duplicate threshold appropriate for the method used)."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer(EMBED_MODEL)
        emb = model.encode(texts, normalize_embeddings=True)
        m = (emb @ emb.T).tolist()
        return m, EMBED_THRESHOLD
    except Exception:
        vecs = tfidf_vectors(texts)
        m = [[_cos_sparse(a, b) for b in vecs] for a in vecs]
        return m, TFIDF_THRESHOLD


def dedupe(ideas: list[Idea], threshold: float | None = None) -> tuple[list[Idea], int]:
    """Greedy clustering. Keeps the least-probable (most novel) idea of each cluster.

    Returns (representatives, number of duplicates removed).
    """
    if not ideas:
        return [], 0
    order = sorted(range(len(ideas)), key=lambda i: ideas[i].probability)
    m, default_t = similarity_matrix([ideas[i].text() for i in range(len(ideas))])
    t = threshold if threshold is not None else default_t
    reps: list[int] = []
    for i in order:
        for c, r in enumerate(reps):
            if m[i][r] >= t:
                ideas[i].cluster = c
                break
        else:
            ideas[i].cluster = len(reps)
            reps.append(i)
    kept = [ideas[r] for r in reps]
    return kept, len(ideas) - len(kept)


def duplicate_share(texts: list[str]) -> float:
    """Share of items that are near-duplicates of an earlier item. Used by the bench."""
    if len(texts) < 2:
        return 0.0
    m, t = similarity_matrix(texts)
    dup = sum(1 for i in range(1, len(texts)) if any(m[i][j] >= t for j in range(i)))
    return dup / len(texts)
