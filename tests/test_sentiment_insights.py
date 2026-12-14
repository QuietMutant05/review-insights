import pickle

from fastapi.testclient import TestClient

from reviewinsights.data import aspect_examples
from reviewinsights.insights import Mention, ReviewInsights, group_terms, norm_term, summarize, tokenize
from reviewinsights.sentiment import _clause_bounds, _negated, aspect_features, ContextLogReg


def test_tokenizer_matches_training_style():
    assert tokenize("It wasn't great, but $999 is fine!") == ["It", "was", "n't", "great", ",", "but", "$999", "is", "fine", "!"]


def test_negation_and_clause():
    toks = "the food was not good but the service was great".split()
    assert _negated(toks)[4]                    # "good" is negated
    assert _clause_bounds(toks, 1, 2) == (0, 5)  # clause ends at "but"
    f = aspect_features(toks, 1, 2)
    assert "CL_NEG_good" in f and "CL_great" not in f
    assert f["LEX_clause_net"] < 0               # "not good" flips the lexicon valence


def test_aspect_level_sentiment(sents):
    m = ContextLogReg(C=3).fit(aspect_examples(sents))
    toks = "The food was great but the service was slow .".split()
    assert m.predict([(toks, 1, 2), (toks, 6, 7)]) == ["positive", "negative"]


def test_grouping():
    assert norm_term("the batteries") == "batterie" or norm_term("the batteries") == "batteries"[:-1]
    assert norm_term("Windows") == "windows"     # names keep their s
    g = group_terms(["battery", "battery", "battery life", "screen"])
    assert g["battery life"] == "battery"


def test_summary_ranks_complaints():
    ms = [Mention(0, "s", "service", "negative"), Mention(1, "s", "service", "negative"),
          Mention(2, "s", "food", "positive"), Mention(3, "s", "food", "negative")]
    s = summarize(ms, 4)
    assert s["top_complaints"][0] == "service"
    food = next(a for a in s["aspects"] if a["aspect"] == "food")
    assert food["negative_share"] == 0.5 and food["net_score"] == 0.0


def test_pipeline_and_api(sents, tmp_path, monkeypatch):
    ri = ReviewInsights().fit(sents, C=3)
    out = ri.analyze(["The service was slow. Great food though."])
    assert out["aspects"]
    (tmp_path / "review_insights_restaurants.pkl").write_bytes(pickle.dumps(ri))
    import reviewinsights.api as api
    monkeypatch.setattr(api, "ARTIFACTS", tmp_path)
    api.get_model.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["models"] == ["review_insights_restaurants"]
    r = c.post("/analyze", json={"reviews": ["Terrible service."], "domain": "restaurants"})
    assert r.status_code == 200 and "top_complaints" in r.json()
    assert c.post("/analyze", json={"reviews": [], "domain": "restaurants"}).status_code == 422
