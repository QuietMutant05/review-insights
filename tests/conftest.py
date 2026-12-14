import pytest

from reviewinsights.data import Aspect, Sentence

RAW = [
    ("The food was great but the service was slow .", [(1, 2, "positive"), (6, 7, "negative")]),
    ("Great food and friendly staff .", [(1, 2, "positive"), (4, 5, "positive")]),
    ("The service was terrible .", [(1, 2, "negative")]),
    ("The battery life is not good .", [(1, 3, "negative")]),
    ("I love the screen .", [(3, 4, "positive")]),
    ("The price is ok .", [(1, 2, "neutral")]),
    ("Slow service , cold food .", [(1, 2, "negative"), (4, 5, "negative")]),
    ("The keyboard feels cheap but the screen is gorgeous .", [(1, 2, "negative"), (6, 7, "positive")]),
]


@pytest.fixture
def sents():
    out = []
    for text, asp in RAW * 4:
        toks = text.split()
        out.append(Sentence(toks, [Aspect(s, e, " ".join(toks[s:e]), p) for s, e, p in asp]))
    return out
