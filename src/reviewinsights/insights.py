"""Turn raw reviews into a seller-ready summary: what people talk about, and what they complain about."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .data import Sentence
from .extract import STOP, AspectExtractor
from .sentiment import ContextLogReg

_TOK = re.compile(r"n't|[A-Za-z]+(?=n't)|\$?\d+(?:[.,]\d+)*%?|[A-Za-z]+(?:[-'][A-Za-z]+)*|[^\sA-Za-z\d]")
_SENT = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    """Penn-Treebank-like tokens, matching the training data (e.g. "wasn't" -> "was", "n't")."""
    return _TOK.findall(text)


def sentences(review: str) -> list[list[str]]:
    return [t for t in (tokenize(s) for s in _SENT.split(review.strip())) if t]


def norm_term(term: str) -> str:
    """Lowercase, drop filler words, singularize plain plurals. Capitalised words are names ("Windows") and keep their s."""
    out = []
    for w in term.split():
        lw = w.lower()
        if lw in STOP:
            continue
        if w.islower() and len(lw) > 3 and lw.endswith("s") and not lw.endswith(("ss", "us", "is")):
            lw = lw[:-1]
        out.append(lw)
    return " ".join(out) or term.lower()


def group_terms(terms: list[str]) -> dict[str, str]:
    """Map each normalized term to a group: multi-word terms join the most frequent single-word aspect they contain
    ("battery life" -> "battery" if "battery" is itself a common aspect)."""
    counts = Counter(terms)
    single = {t: n for t, n in counts.items() if " " not in t}
    mapping = {}
    for t in counts:
        if " " in t:
            cands = [(single[w], w) for w in t.split() if single.get(w, 0) >= 2]
            mapping[t] = max(cands)[1] if cands else t
        else:
            mapping[t] = t
    return mapping


@dataclass
class Mention:
    review_id: int
    sentence: str
    term: str
    polarity: str


class ReviewInsights:
    def __init__(self, extractor: AspectExtractor | None = None, classifier: ContextLogReg | None = None):
        self.extractor = extractor
        self.classifier = classifier

    def fit(self, train: list[Sentence], C: float = 0.5):
        from .data import aspect_examples
        self.extractor = AspectExtractor().fit(train)
        self.classifier = ContextLogReg(C).fit(aspect_examples(train))
        return self

    def mentions_from_tokens(self, token_lists: list[list[str]], review_ids: list[int]) -> list[Mention]:
        spans = self.extractor.predict_spans(token_lists)
        rows, meta = [], []
        for toks, sp, rid in zip(token_lists, spans, review_ids):
            for s, e in sorted(sp):
                rows.append((toks, s, e))
                meta.append((rid, " ".join(toks), " ".join(toks[s:e])))
        pols = self.classifier.predict(rows) if rows else []
        return [Mention(r, sent, term, p) for (r, sent, term), p in zip(meta, pols)]

    def analyze(self, reviews: list[str], min_mentions: int = 1, examples: int = 2) -> dict:
        toks, ids = [], []
        for i, r in enumerate(reviews):
            for s in sentences(r):
                toks.append(s)
                ids.append(i)
        return summarize(self.mentions_from_tokens(toks, ids), len(reviews), min_mentions, examples)


def summarize(mentions: list[Mention], n_reviews: int, min_mentions: int = 1, examples: int = 2) -> dict:
    normed = [norm_term(m.term) for m in mentions]
    groups = group_terms(normed)
    agg: dict[str, dict] = defaultdict(lambda: {"mentions": 0, "positive": 0, "neutral": 0, "negative": 0,
                                                "terms": Counter(), "neg_examples": [], "pos_examples": []})
    for m, t in zip(mentions, normed):
        g = agg[groups[t]]
        g["mentions"] += 1
        g[m.polarity] += 1
        g["terms"][m.term.lower()] += 1
        key = "neg_examples" if m.polarity == "negative" else "pos_examples" if m.polarity == "positive" else None
        if key and len(g[key]) < examples:
            g[key].append(m.sentence)
    aspects = []
    for name, g in agg.items():
        if g["mentions"] < min_mentions:
            continue
        aspects.append({
            "aspect": name,
            "mentions": g["mentions"],
            "positive": g["positive"], "neutral": g["neutral"], "negative": g["negative"],
            "negative_share": round(g["negative"] / g["mentions"], 3),
            "net_score": round((g["positive"] - g["negative"]) / g["mentions"], 3),
            "phrasings": [t for t, _ in g["terms"].most_common(3)],
            "complaint_examples": g["neg_examples"],
            "praise_examples": g["pos_examples"],
        })
    aspects.sort(key=lambda a: -a["mentions"])
    complaints = sorted([a for a in aspects if a["negative"] > 0], key=lambda a: (-a["negative"], -a["negative_share"]))
    return {"reviews": n_reviews, "aspect_mentions": len(mentions), "aspects": aspects,
            "top_complaints": [a["aspect"] for a in complaints[:5]]}
