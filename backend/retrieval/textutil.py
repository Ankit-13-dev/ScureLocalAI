"""Small, dependency-free text helpers shared by retrieval code (keywords, overlap)."""

from __future__ import annotations

import re

_STOP = frozenset(
    """a an the of in on at to for from with and or but is are was were be been being this that these those
    it its me my you your we our can could would should will please any some all there here about into out
    do does did have has had what which where when who whom how why tell show give find get see his her
    him she he they them their theirs hers i as by than then also just very more most much many not no yes
    whats image images picture pictures pic pics photo photos photograph photographs figure figures fig figs
    visual visuals illustration illustrations drawing drawings screenshot screenshots""".split()
)


# Words about *how something looks*.  They describe almost every picture ("wearing a ...", "colour"),
# so they say nothing about WHICH picture is meant and must never decide a match on their own.
GENERIC_VISUAL = frozenset(
    """wear wearing wore dressed cloth clothe clothing outfit colour color look looking appearance appear
    hair holding hold carrying carry shown depicted drawn expression smiling standing sitting""".split()
)


def _stem(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def keywords(text: str) -> set[str]:
    """Content words of a question or passage (lower-case, plural stripped, stop words removed)."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(w) for w in words if len(w) >= 3 and w not in _STOP and not w.isdigit()}


def overlap_ratio(query_terms: set[str], text: str) -> float:
    """Share of the query's content words that also occur in ``text`` (0..1)."""
    if not query_terms:
        return 0.0
    return len(query_terms & keywords(text)) / len(query_terms)


def rarity_weights(texts: list[str]) -> dict[str, float]:
    """Weight each word by how rare it is across ``texts`` (a word in every text weighs ~0)."""
    import math

    n = max(1, len(texts))
    df: dict[str, int] = {}
    for text in texts:
        for word in keywords(text):
            df[word] = df.get(word, 0) + 1
    return {word: math.log((1 + n) / (1 + count)) + 0.05 for word, count in df.items()}


def weighted_overlap(query_terms: set[str], text: str, weights: dict[str, float]) -> float:
    """Like :func:`overlap_ratio` but common words count for little: "mother" (rare) outweighs
    "wearing" (appears in every picture description)."""
    # A question word that occurs in none of the texts says nothing about WHICH text is meant, so it is
    # left out of the comparison (otherwise one unusual word would sink every candidate).
    known = {t for t in query_terms if t in weights}
    if not known:
        return 0.0
    total = sum(weights[t] for t in known)
    if total <= 0:
        return 0.0
    present = keywords(text)
    return sum(weights[t] for t in known if t in present) / total


def content_keywords(text: str) -> set[str]:
    """Like :func:`keywords` without the generic appearance words (unless nothing else is left)."""
    words = keywords(text)
    return (words - GENERIC_VISUAL) or words


def cosine(u: list[float], v: list[float]) -> float:
    """Cosine similarity of two vectors (0 if either is empty / zero)."""
    import math

    if not u or not v or len(u) != len(v):
        return 0.0
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    return dot / (nu * nv) if nu and nv else 0.0


def tfidf_cosine(a: str, b: str, weights: dict[str, float]) -> float:
    """TF-IDF-style cosine between two texts (rare words weigh more, see :func:`rarity_weights`)."""
    import math
    from collections import Counter

    ca, cb = Counter(keywords(a)), Counter(keywords(b))
    if not ca or not cb:
        return 0.0
    wa = {w: c * weights.get(w, 1.0) for w, c in ca.items()}
    wb = {w: c * weights.get(w, 1.0) for w, c in cb.items()}
    dot = sum(wa[w] * wb[w] for w in wa.keys() & wb.keys())
    na = math.sqrt(sum(x * x for x in wa.values()))
    nb = math.sqrt(sum(x * x for x in wb.values()))
    return dot / (na * nb) if na and nb else 0.0
