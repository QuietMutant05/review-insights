"""SemEval-2014 Task 4 (aspect-based sentiment) in the widely used tokenized `.seg` format.

Each example is three lines: the sentence with the aspect replaced by `$T$`,
the aspect term, and its polarity (-1, 0, 1). Sentences can appear several
times, once per aspect; we regroup them so each sentence carries all its
aspect spans (for extraction) and each aspect keeps its polarity (for sentiment).

Note: this release drops sentences with no aspect and aspects labelled
"conflict", so extraction scores here are not directly comparable to the
official SemEval leaderboard, which also scores aspect-free sentences.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/songyouwei/ABSA-PyTorch/master/datasets/semeval14/"
FILES = {
    ("laptops", "train"): "Laptops_Train.xml.seg",
    ("laptops", "test"): "Laptops_Test_Gold.xml.seg",
    ("restaurants", "train"): "Restaurants_Train.xml.seg",
    ("restaurants", "test"): "Restaurants_Test_Gold.xml.seg",
}
POLARITY = {-1: "negative", 0: "neutral", 1: "positive"}


@dataclass
class Aspect:
    start: int            # token index, inclusive
    end: int              # token index, exclusive
    term: str
    polarity: str


@dataclass
class Sentence:
    tokens: list[str]
    aspects: list[Aspect] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.tokens)


def _path(domain: str, split: str, root: Path, download: bool) -> Path:
    p = root / FILES[(domain, split)]
    if not p.exists():
        if not download:
            raise FileNotFoundError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL + FILES[(domain, split)], p)
    return p


def load(domain: str, split: str, root: str | Path = "data/raw", download: bool = True) -> list[Sentence]:
    lines = _path(domain, split, Path(root), download).read_text(encoding="utf-8").splitlines()
    by_text: dict[str, Sentence] = {}
    order: list[str] = []
    for i in range(0, len(lines) - 2, 3):
        templ, term, pol = lines[i].strip(), lines[i + 1].strip(), int(lines[i + 2])
        left, _, right = templ.partition("$T$")
        lt, tt, rt = left.split(), term.split(), right.split()
        tokens = lt + tt + rt
        key = " ".join(tokens)
        if key not in by_text:
            by_text[key] = Sentence(tokens)
            order.append(key)
        s = by_text[key]
        a = Aspect(len(lt), len(lt) + len(tt), term, POLARITY[pol])
        if all((x.start, x.end) != (a.start, a.end) for x in s.aspects):
            s.aspects.append(a)
    return [by_text[k] for k in order]


def aspect_examples(sentences: list[Sentence]):
    """Flatten to (tokens, start, end, polarity) rows for sentiment classification."""
    return [(s.tokens, a.start, a.end, a.polarity) for s in sentences for a in s.aspects]
