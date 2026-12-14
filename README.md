# Review Insights: what customers love and complain about, per product feature

A seller with hundreds of reviews cannot read them all. Star ratings say *how* happy customers are, not *why*. This project reads raw review text, finds the product features people talk about (battery, screen, service, food, price...), decides whether each mention is positive, negative or neutral, and rolls everything up into a seller report: each feature's share of complaints, the top complaints, and example sentences for each.

It is built and evaluated on the public **SemEval-2014 Task 4** aspect-based sentiment data (laptop and restaurant reviews labelled by humans).

## Results (official SemEval-2014 test sets)

**1. Finding the features people mention** (exact span match F1)

| | Laptops | Restaurants |
|---|---|---|
| Dictionary of training terms (baseline) | 0.575 | 0.647 |
| CRF sequence tagger (this project) | **0.691** | **0.790** |

**2. Sentiment towards each feature** (3 classes: positive, negative, neutral)

| | Laptops acc / macro-F1 | Restaurants acc / macro-F1 |
|---|---|---|
| Always predict the majority class | 0.535 / 0.232 | 0.650 / 0.263 |
| BiLSTM with position attention, trained from scratch (3 seeds) | 0.642 ± 0.014 / 0.581 | 0.757 ± 0.009 / 0.639 |
| Context logistic regression, no lexicon | 0.651 / 0.581 | 0.755 / 0.627 |
| **Context logistic regression + sentiment lexicon** | **0.699 / 0.633** | **0.780 / 0.661** |

For reference, the published ATAE-LSTM model, which uses pretrained GloVe word vectors, reports 68.7% (laptops) and 77.2% (restaurants) accuracy on the same test sets. This project matches it with a small, fast, explainable model and no pretrained embeddings.

**3. Full pipeline: features found *and* sentiment right** (pair F1): laptops 0.486, restaurants 0.634.

**4. The seller report vs the same report built from human labels** (features mentioned at least 5 times in the test reviews)

| | Laptops | Restaurants |
|---|---|---|
| Frequent features found | 23 of 27 | 45 of 45 |
| Rank correlation of feature scores (Spearman) | 0.81 | 0.76 |
| Mean error in "share of mentions that are complaints" | 16 points | 7 points |
| Top-5 complaints that match the human top 5 | 2 | 4 |

Restaurants top 5 complaints, human labels: food, service, waiter, price, staff. Predicted: food, service, waiter, staff, drink.

## How it works

1. **Aspect extraction** (`extract.py`): a CRF tags each word as Begin / Inside / Outside of a feature mention. Features: the word, its shape, prefixes and suffixes, ±2 neighbouring words, and how often the word was a feature in training. Regularisation is tuned with 3-fold cross-validation.
2. **Aspect sentiment** (`sentiment.py`): for each mention, a logistic regression reads
   - the words in the same clause (split at "but", "however", "although", full stops...),
   - the words just left and right of the feature,
   - negation ("not good" becomes `NEG_good`),
   - lexicon scores from VADER for the clause, the window and the nearest opinion word.
   The lexicon fixed the most common early error, e.g. "battery life is terrible" predicted positive because "battery life" usually appears in positive training sentences. Adding it gave +4.8 points accuracy on laptops and +2.6 on restaurants. `C` is tuned with 5-fold CV on macro-F1.
3. **Seller report** (`insights.py`): split reviews into sentences, extract and classify mentions, group phrasings of the same feature ("battery", "battery life", "Battery"), then rank features by complaint share with example sentences.

The BiLSTM is kept as a comparison. Trained from scratch on about 2,000 sentences it does not beat the linear model; with this little data, pretrained representations matter more than architecture.

## Run it

```bash
make install
make train     # downloads SemEval-2014 from a public GitHub mirror, runs every experiment (~15 min on CPU)
make test      # 10 tests
make serve     # http://localhost:8004/docs
```

```bash
curl -X POST localhost:8004/analyze -H 'content-type: application/json' -d '{
  "domain": "restaurants", "min_mentions": 1,
  "reviews": ["The food was amazing but the service was painfully slow.",
              "Great pasta, rude waiter, and the prices are too high."]}'
# returns {"aspects": [{"aspect": "service", "negative_share": ..., "complaint_examples": [...]}, ...], "top_complaints": [...]}
```

## Layout

| Path | What it does |
|---|---|
| `src/reviewinsights/data.py` | Downloads SemEval-2014 and turns it into sentences with labelled feature spans |
| `src/reviewinsights/extract.py` | CRF feature tagger, BIO tags, span F1 |
| `src/reviewinsights/sentiment.py` | Context + lexicon logistic regression, and the BiLSTM comparison |
| `src/reviewinsights/insights.py` | Tokeniser, phrasing grouping, the seller report |
| `src/reviewinsights/experiment.py` | Every number in this README |
| `src/reviewinsights/api.py` | FastAPI service: `POST /analyze`, `GET /health` |
| `results/metrics.json` | All results |
| `results/summary_*_predicted.json` | The seller report built on the test reviews |

## Limitations

- **2014 English reviews, two domains.** A new domain (say fashion or groceries) needs some labelled sentences for the feature tagger; the sentiment model transfers better.
- **No pretrained language model.** Published fine-tuned BERT-style models report roughly 78% (laptops) and 84% (restaurants) accuracy. This project chose a CPU-only, explainable model; the next step below is the obvious upgrade.
- **Extraction scores are not leaderboard numbers.** The public mirror used here drops sentences that have no labelled feature, so extraction F1 is not directly comparable to the official SemEval ranking.
- **Phrasing grouping is rule-based**, so "windows 8" and "windows" stay separate features.

## Next steps

- Fine-tune a small transformer (DeBERTa-v3-small) for aspect sentiment and compare cost vs accuracy.
- Group feature phrasings with sentence embeddings instead of rules.
- Track complaint share week by week so a seller sees when a problem starts.

## License

MIT for the code. SemEval-2014 data belongs to its authors and is downloaded at run time, not stored in this repo.
