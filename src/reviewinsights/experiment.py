"""Full evaluation on SemEval-2014 laptops and restaurants: extraction, sentiment, and the end-to-end seller summary."""
from __future__ import annotations

import json
import pickle
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

from .data import aspect_examples, load
from .extract import AspectExtractor, span_f1
from .insights import Mention, ReviewInsights, summarize
from .sentiment import AspectBiLSTM, ContextLogReg, scores


def gold_spans(sents):
    return [{(a.start, a.end) for a in s.aspects} for s in sents]


class DictionaryBaseline:
    """Tag any phrase that was an aspect in training (longest match first). The usual sanity baseline."""

    def fit(self, sents):
        c = Counter(tuple(w.lower() for w in s.tokens[a.start:a.end]) for s in sents for a in s.aspects)
        self.terms = sorted(c, key=len, reverse=True)
        self.maxlen = max(map(len, self.terms))
        self.set = set(self.terms)
        return self

    def predict_spans(self, token_lists):
        out = []
        for toks in token_lists:
            low, i, sp = [w.lower() for w in toks], 0, set()
            while i < len(low):
                for L in range(min(self.maxlen, len(low) - i), 0, -1):
                    if tuple(low[i:i + L]) in self.set:
                        sp.add((i, i + L))
                        i += L - 1
                        break
                i += 1
            out.append(sp)
        return out


def tune_crf(train, grid, folds=3, seed=0):
    best, best_cfg, rows = -1, None, []
    for c1, c2 in grid:
        f = []
        for a, b in KFold(folds, shuffle=True, random_state=seed).split(train):
            m = AspectExtractor(c1=c1, c2=c2).fit([train[i] for i in a])
            f.append(span_f1(gold_spans([train[i] for i in b]), m.predict_spans([train[i].tokens for i in b]))["f1"])
        rows.append({"c1": c1, "c2": c2, "cv_f1": round(float(np.mean(f)), 4)})
        if np.mean(f) > best:
            best, best_cfg = np.mean(f), (c1, c2)
    return best_cfg, rows


def tune_C(rows, grid, use_lexicon=True, folds=5, seed=0):
    res = {}
    for C in grid:
        f = []
        for a, b in KFold(folds, shuffle=True, random_state=seed).split(rows):
            m = ContextLogReg(C, use_lexicon).fit([rows[i] for i in a])
            f.append(scores([rows[i][3] for i in b], m.predict([rows[i] for i in b]))["macro_f1"])
        res[C] = float(np.mean(f))
    return max(res, key=res.get), {str(k): round(v, 4) for k, v in res.items()}


def summary_agreement(gold: dict, pred: dict, min_mentions: int = 5) -> dict:
    """How well the predicted seller summary matches the one built from human labels."""
    g = {a["aspect"]: a for a in gold["aspects"] if a["mentions"] >= min_mentions}
    p = {a["aspect"]: a for a in pred["aspects"]}
    found = [k for k in g if k in p]
    rho = spearmanr([g[k]["net_score"] for k in found], [p[k]["net_score"] for k in found]).statistic if len(found) > 2 else float("nan")
    mae = float(np.mean([abs(g[k]["negative_share"] - p[k]["negative_share"]) for k in found])) if found else float("nan")
    return {
        "frequent_gold_aspects": len(g),
        "found_by_model": len(found),
        "spearman_net_score": round(float(rho), 4),
        "mean_abs_error_negative_share": round(mae, 4),
        "top5_complaints_gold": gold["top_complaints"],
        "top5_complaints_pred": pred["top_complaints"],
        "top5_complaint_overlap": len(set(gold["top_complaints"]) & set(pred["top_complaints"])),
    }


def run(cfg: dict, out: Path, artifacts: Path) -> dict:
    t0 = time.time()
    random.seed(cfg.get("seed", 0))
    summary = {}
    for domain in cfg["domains"]:
        tr_s, te_s = load(domain, "train", cfg["data_root"]), load(domain, "test", cfg["data_root"])
        tr, te = aspect_examples(tr_s), aspect_examples(te_s)
        d = {"data": {"train_sentences": len(tr_s), "test_sentences": len(te_s), "train_aspects": len(tr),
                      "test_aspects": len(te), "test_polarity": dict(Counter(r[3] for r in te))}}

        # ---- aspect extraction
        (c1, c2), grid_rows = tune_crf(tr_s, [tuple(x) for x in cfg["crf_grid"]])
        crf = AspectExtractor(c1=c1, c2=c2).fit(tr_s)
        gold = gold_spans(te_s)
        d["extraction"] = {
            "dictionary_baseline": span_f1(gold, DictionaryBaseline().fit(tr_s).predict_spans([s.tokens for s in te_s])),
            "crf": span_f1(gold, crf.predict_spans([s.tokens for s in te_s])),
            "crf_params": {"c1": c1, "c2": c2}, "crf_cv": grid_rows,
        }

        # ---- aspect sentiment (gold aspects)
        g = [r[3] for r in te]
        maj = Counter(r[3] for r in tr).most_common(1)[0][0]
        C0, cv0 = tune_C(tr, cfg["C_grid"], use_lexicon=False)
        C1, cv1 = tune_C(tr, cfg["C_grid"], use_lexicon=True)
        lr = ContextLogReg(C1, True).fit(tr)
        sent = {
            "majority_class": scores(g, [maj] * len(g)),
            "context_logreg_no_lexicon": {**scores(g, ContextLogReg(C0, False).fit(tr).predict(te)), "C": C0},
            "context_logreg_with_lexicon": {**scores(g, lr.predict(te)), "C": C1},
            "C_cv_macro_f1": {"no_lexicon": cv0, "with_lexicon": cv1},
        }
        if cfg.get("bilstm_seeds"):
            accs, f1s = [], []
            for seed in cfg["bilstm_seeds"]:
                idx = list(range(len(tr)))
                random.Random(seed).shuffle(idx)
                k = len(idx) // 10
                m = AspectBiLSTM(seed=seed).fit([tr[i] for i in idx[k:]], [tr[i] for i in idx[:k]])
                s = scores(g, m.predict(te))
                accs.append(s["accuracy"]); f1s.append(s["macro_f1"])
            sent["bilstm_from_scratch"] = {"accuracy": round(float(np.mean(accs)), 4), "accuracy_std": round(float(np.std(accs)), 4),
                                           "macro_f1": round(float(np.mean(f1s)), 4), "macro_f1_std": round(float(np.std(f1s)), 4),
                                           "seeds": len(accs)}
        d["sentiment"] = sent

        # ---- end to end: raw test sentences -> seller summary, compared with the summary from human labels
        ri = ReviewInsights(crf, lr)
        pred_m = ri.mentions_from_tokens([s.tokens for s in te_s], list(range(len(te_s))))
        gold_m = [Mention(i, s.text, a.term, a.polarity) for i, s in enumerate(te_s) for a in s.aspects]
        gs, ps = summarize(gold_m, len(te_s)), summarize(pred_m, len(te_s))
        pairs_g = [{(a.start, a.end, a.polarity) for a in s.aspects} for s in te_s]
        pred_spans = crf.predict_spans([s.tokens for s in te_s])
        pairs_p, k = [], 0
        for sp in pred_spans:
            pp = set()
            for s_, e_ in sorted(sp):
                pp.add((s_, e_, pred_m[k].polarity)); k += 1
            pairs_p.append(pp)
        d["end_to_end"] = {"aspect_and_sentiment_pair_f1": span_f1(pairs_g, pairs_p),
                           "seller_summary": summary_agreement(gs, ps, cfg.get("min_mentions", 5))}
        (out / f"summary_{domain}_predicted.json").parent.mkdir(parents=True, exist_ok=True)
        (out / f"summary_{domain}_predicted.json").write_text(json.dumps({**ps, "aspects": ps["aspects"][:15]}, indent=2))
        summary[domain] = d

        artifacts.mkdir(parents=True, exist_ok=True)
        with open(artifacts / f"review_insights_{domain}.pkl", "wb") as f:
            pickle.dump(ri, f)
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary
