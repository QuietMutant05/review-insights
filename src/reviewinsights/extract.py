"""Aspect term extraction as BIO sequence labelling with a linear-chain CRF.

Features are hand-built (word identity, shape, affixes, a +/-2 window) plus a
domain lexicon: how often each word was part of an aspect in training. No
pretrained embeddings are used, so the model trains in under a minute on CPU.
"""
from __future__ import annotations

import re
from collections import Counter

import sklearn_crfsuite

from .data import Sentence

STOP = set("a an the and or but of to in on at for with is was are were be been it this that these those my our your their i we you they he she very so too not n't".split())


def bio(sent: Sentence) -> list[str]:
    tags = ["O"] * len(sent.tokens)
    for a in sent.aspects:
        tags[a.start] = "B"
        for j in range(a.start + 1, a.end):
            tags[j] = "I"
    return tags


def spans(tags: list[str]) -> set[tuple[int, int]]:
    out, start = set(), None
    for i, t in enumerate(tags + ["O"]):
        if t == "B" or t == "O" or (t == "I" and start is None):
            if start is not None:
                out.add((start, i))
                start = None
            if t == "B" or (t == "I"):
                start = i
    return out


def _shape(w: str) -> str:
    return re.sub(r"[a-z]+", "a", re.sub(r"[A-Z]+", "A", re.sub(r"\d+", "0", w)))


class AspectExtractor:
    def __init__(self, c1: float = 0.05, c2: float = 0.05, max_iter: int = 200):
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iter,
                                        all_possible_transitions=True)
        self.lex: dict[str, float] = {}

    def _build_lexicon(self, sents: list[Sentence]):
        in_aspect, total = Counter(), Counter()
        for s in sents:
            inside = {j for a in s.aspects for j in range(a.start, a.end)}
            for j, w in enumerate(s.tokens):
                total[w.lower()] += 1
                if j in inside:
                    in_aspect[w.lower()] += 1
        # smoothed rate, only for words seen at least twice
        self.lex = {w: (in_aspect[w] + 0.1) / (n + 1) for w, n in total.items() if n >= 2}

    def _word_feats(self, w: str, prefix: str) -> dict:
        lw = w.lower()
        rate = self.lex.get(lw, -1.0)
        return {
            f"{prefix}w": lw,
            f"{prefix}suf3": lw[-3:],
            f"{prefix}shape": _shape(w),
            f"{prefix}stop": lw in STOP,
            f"{prefix}lex": "unk" if rate < 0 else ("hi" if rate > 0.5 else "mid" if rate > 0.15 else "lo"),
        }

    def features(self, tokens: list[str]) -> list[dict]:
        out = []
        for i, w in enumerate(tokens):
            f = {"bias": 1.0, "pre3": w.lower()[:3], "suf2": w.lower()[-2:], "is_title": w.istitle(),
                 "is_digit": w.isdigit(), "len": min(len(w), 10), "lex_rate": max(self.lex.get(w.lower(), 0.0), 0.0)}
            f.update(self._word_feats(w, ""))
            for d in (-2, -1, 1, 2):
                j = i + d
                if 0 <= j < len(tokens):
                    f.update(self._word_feats(tokens[j], f"{d}:"))
                    if abs(d) == 1:
                        f[f"{d}:bigram"] = f"{tokens[min(i, j)].lower()}_{tokens[max(i, j)].lower()}"
                else:
                    f[f"{d}:pad"] = True
            out.append(f)
        return out

    def fit(self, sents: list[Sentence]):
        self._build_lexicon(sents)
        self.crf.fit([self.features(s.tokens) for s in sents], [bio(s) for s in sents])
        return self

    def predict_tags(self, token_lists: list[list[str]]) -> list[list[str]]:
        return [list(t) for t in self.crf.predict([self.features(t) for t in token_lists])]

    def predict_spans(self, token_lists):
        return [spans(t) for t in self.predict_tags(token_lists)]


def span_f1(gold: list[set], pred: list[set]) -> dict:
    tp = sum(len(g & p) for g, p in zip(gold, pred))
    ng, np_ = sum(map(len, gold)), sum(map(len, pred))
    prec = tp / np_ if np_ else 0.0
    rec = tp / ng if ng else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
