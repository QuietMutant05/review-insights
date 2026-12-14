"""Aspect sentiment: is the customer positive, negative or neutral about *this* aspect?

The same sentence can praise one thing and criticise another ("great food but
the service was slow"), so a sentence-level sentiment model is not enough.

Two models:
  * ContextLogReg: logistic regression over features built around the aspect:
    words in the same clause, words by distance, negation scope, the aspect
    term itself, and a whole-sentence bag of words.
  * AspectBiLSTM: a bidirectional LSTM over the sentence with relative-position
    embeddings and attention pooled around the aspect (trained from scratch).
"""
from __future__ import annotations

import random
import re
import warnings

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# scikit-learn 1.10 renamed C to alpha=1/C; keep C so older versions still work
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

LABELS = ["negative", "neutral", "positive"]
NEGATORS = {"not", "n't", "no", "never", "nothing", "nobody", "none", "hardly", "without", "nor", "cannot"}
CLAUSE_BREAK = {"but", "however", "although", "though", "while", "whereas", "yet", ";", ".", "!", "?"}
PUNCT = re.compile(r"^\W+$")


def _load_lexicon() -> dict[str, float]:
    """VADER's human-rated valence lexicon (7,500 words, -4..4), shipped inside the vaderSentiment package.
    Gives the model a prior for opinion words it never saw in the small training set."""
    try:
        import os

        import vaderSentiment
        path = os.path.join(os.path.dirname(vaderSentiment.__file__), "vader_lexicon.txt")
        out = {}
        for line in open(path, encoding="utf-8"):
            parts = line.split("\t")
            if len(parts) >= 2:
                out[parts[0].lower()] = float(parts[1]) / 4.0
        return out
    except Exception:  # lexicon is optional
        return {}


LEXICON = _load_lexicon()


def _clause_bounds(tokens, s, e):
    lo = s
    while lo > 0 and tokens[lo - 1].lower() not in CLAUSE_BREAK:
        lo -= 1
    hi = e
    while hi < len(tokens) and tokens[hi].lower() not in CLAUSE_BREAK:
        hi += 1
    return lo, hi


def _negated(tokens):
    out, left = [], 0
    for w in tokens:
        lw = w.lower()
        if lw in NEGATORS:
            left = 3
            out.append(False)
            continue
        if PUNCT.match(w):
            left = 0
        out.append(left > 0)
        left = max(left - 1, 0)
    return out


def aspect_features(tokens, s, e, use_lexicon: bool = True) -> dict:
    f: dict[str, float] = {}
    neg = _negated(tokens)
    lo, hi = _clause_bounds(tokens, s, e)
    for j, w in enumerate(tokens):
        lw = w.lower()
        if PUNCT.match(w) and lw not in {"!", "?"}:
            continue
        word = ("NEG_" + lw) if neg[j] else lw
        f[f"S_{word}"] = 1.0                          # whole sentence
        if s <= j < e:
            f[f"ASP_{lw}"] = 1.0                      # the aspect itself
            continue
        d = s - j if j < s else j - e + 1
        if lo <= j < hi:
            f[f"CL_{word}"] = 1.0                     # same clause as the aspect
        if d <= 5:
            f[f"W_{word}"] = f.get(f"W_{word}", 0.0) + 1.0 / d   # distance-weighted window
            f[f"{'L' if j < s else 'R'}_{word}"] = 1.0
    if not use_lexicon:
        f["n_tokens"] = min(len(tokens), 60) / 60
        return f
    # opinion-lexicon prior: valence in the clause and near the aspect, flipped under negation
    lc = {"cl_pos": 0.0, "cl_neg": 0.0, "win_pos": 0.0, "win_neg": 0.0, "sent_pos": 0.0, "sent_neg": 0.0}
    nearest, nearest_d = 0.0, 99
    for j, w in enumerate(tokens):
        if s <= j < e:
            continue
        v = LEXICON.get(w.lower(), 0.0)
        if not v:
            continue
        v = -v if neg[j] else v
        d = s - j if j < s else j - e + 1
        side = "pos" if v > 0 else "neg"
        lc[f"sent_{side}"] += abs(v)
        if lo <= j < hi:
            lc[f"cl_{side}"] += abs(v)
            if d < nearest_d:
                nearest, nearest_d = v, d
        if d <= 5:
            lc[f"win_{side}"] += abs(v) / d
    f.update({f"LEX_{k}": v for k, v in lc.items()})
    f["LEX_nearest"] = nearest
    f["LEX_clause_net"] = lc["cl_pos"] - lc["cl_neg"]
    f["clause_has_but_after"] = float(hi < len(tokens) and tokens[hi].lower() in {"but", "however"})
    f["clause_has_but_before"] = float(lo > 0 and tokens[lo - 1].lower() in {"but", "however"})
    f["n_tokens"] = min(len(tokens), 60) / 60
    return f


class ContextLogReg:
    def __init__(self, C: float = 0.5, use_lexicon: bool = True):
        self.use_lexicon = use_lexicon
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(C=C, max_iter=4000)

    def fit(self, rows):
        X = self.vec.fit_transform([aspect_features(t, s, e, self.use_lexicon) for t, s, e, _ in rows])
        self.clf.fit(X, [p for *_, p in rows])
        return self

    def predict(self, rows):
        return list(self.clf.predict(self.vec.transform([aspect_features(t, s, e, self.use_lexicon) for t, s, e, *_ in rows])))

    def predict_proba(self, rows):
        P = self.clf.predict_proba(self.vec.transform([aspect_features(t, s, e, self.use_lexicon) for t, s, e, *_ in rows]))
        return [dict(zip(self.clf.classes_, map(float, p))) for p in P]


def scores(gold, pred) -> dict:
    return {"accuracy": round(accuracy_score(gold, pred), 4),
            "macro_f1": round(f1_score(gold, pred, average="macro", labels=LABELS), 4)}


# ---------------------------------------------------------------- BiLSTM
class AspectBiLSTM:
    """BiLSTM + relative-position embedding + aspect-centred attention. Needs torch."""

    def __init__(self, emb=100, hidden=100, epochs=25, lr=2e-3, dropout=0.5, seed=0, patience=5):
        self.cfg = dict(emb=emb, hidden=hidden, epochs=epochs, lr=lr, dropout=dropout, seed=seed, patience=patience)

    def _encode(self, rows, max_len=80):
        ids, pos, mask = [], [], []
        for t, s, e, *_ in rows:
            t = t[:max_len]
            x = [self.vocab.get(w.lower(), 1) for w in t]
            p = [min(abs(j - s) if j < s else (0 if j < e else j - e + 1), 40) for j in range(len(t))]
            pad = max_len - len(t)
            ids.append(x + [0] * pad)
            pos.append(p + [41] * pad)
            mask.append([1] * len(t) + [0] * pad)
        return np.array(ids), np.array(pos), np.array(mask)

    def _build(self, n_vocab):
        import torch
        from torch import nn

        c = self.cfg

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(n_vocab, c["emb"], padding_idx=0)
                self.pemb = nn.Embedding(42, 25)
                self.drop = nn.Dropout(c["dropout"])
                self.lstm = nn.LSTM(c["emb"] + 25, c["hidden"], batch_first=True, bidirectional=True)
                self.att = nn.Linear(2 * c["hidden"] + 25, 1)
                self.out = nn.Linear(2 * c["hidden"], 3)

            def forward(self, x, p, m):
                pe = self.pemb(p)
                h, _ = self.lstm(self.drop(torch.cat([self.emb(x), pe], -1)))
                a = self.att(torch.cat([h, pe], -1)).squeeze(-1).masked_fill(m == 0, -1e9)
                ctx = (torch.softmax(a, -1).unsqueeze(-1) * h).sum(1)
                return self.out(self.drop(ctx))

        return Net()

    def fit(self, rows, dev_rows=None):
        import torch

        c = self.cfg
        torch.manual_seed(c["seed"]); random.seed(c["seed"]); np.random.seed(c["seed"])
        torch.set_num_threads(4)
        from collections import Counter
        cnt = Counter(w.lower() for t, *_ in rows for w in t)
        self.vocab = {w: i + 2 for i, (w, n) in enumerate(cnt.most_common()) if n >= 2}
        self.net = self._build(len(self.vocab) + 2)
        X = [torch.tensor(a) for a in self._encode(rows)]
        y = torch.tensor([LABELS.index(r[3]) for r in rows])
        opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"], weight_decay=1e-5)
        lossf = torch.nn.CrossEntropyLoss()
        best, best_state, bad = -1, None, 0
        for ep in range(c["epochs"]):
            self.net.train()
            perm = torch.randperm(len(y))
            for i in range(0, len(y), 32):
                b = perm[i:i + 32]
                opt.zero_grad()
                loss = lossf(self.net(X[0][b], X[1][b], X[2][b]), y[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
            if dev_rows:
                f = scores([r[3] for r in dev_rows], self.predict(dev_rows))["macro_f1"]
                if f > best:
                    best, bad = f, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= c["patience"]:
                        break
        if best_state:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, rows):
        import torch

        self.net.eval()
        with torch.no_grad():
            X = [torch.tensor(a) for a in self._encode(rows)]
            return [LABELS[i] for i in self.net(*X).argmax(-1).tolist()]
