from reviewinsights.data import aspect_examples, load
from reviewinsights.extract import AspectExtractor, bio, span_f1, spans


def test_seg_parser_regroups_sentences(tmp_path):
    (tmp_path / "Laptops_Train.xml.seg").write_text(
        "The $T$ is great but the screen is dim .\nbattery\n1\n"
        "The battery is great but the $T$ is dim .\nscreen\n-1\n"
        "I like the $T$ .\nbattery life\n0\n")
    s = load("laptops", "train", tmp_path, download=False)
    assert len(s) == 2
    assert [(a.term, a.polarity) for a in s[0].aspects] == [("battery", "positive"), ("screen", "negative")]
    assert (s[1].aspects[0].start, s[1].aspects[0].end) == (3, 5)
    assert len(aspect_examples(s)) == 3


def test_bio_roundtrip(sents):
    for s in sents:
        assert spans(bio(s)) == {(a.start, a.end) for a in s.aspects}
    assert spans(["O", "I", "I", "O"]) == {(1, 3)}   # stray I starts a span


def test_span_f1():
    assert span_f1([{(0, 1), (2, 3)}], [{(0, 1)}]) == {"precision": 1.0, "recall": 0.5, "f1": 0.6667}


def test_crf_learns_simple_aspects(sents):
    m = AspectExtractor(max_iter=50).fit(sents)
    pred = m.predict_spans([["The", "service", "was", "slow", "."]])[0]
    assert (1, 2) in pred
