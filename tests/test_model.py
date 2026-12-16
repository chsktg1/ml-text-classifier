"""Offline tests on a tiny in-memory corpus (no dataset download needed)."""
from textclf import model as m

SPACE = ["rocket launch orbit nasa", "astronaut space station orbit", "satellite orbit launch window",
         "nasa mission to mars rocket", "space shuttle astronaut crew", "lunar lander orbit moon"]
AUTOS = ["engine oil change car", "car dealer price sedan", "brake pads tires engine",
         "v8 engine horsepower car", "transmission repair car shop", "tires wheels sedan dealer"]
TEXTS = SPACE + AUTOS
LABELS = ["space"] * len(SPACE) + ["autos"] * len(AUTOS)


def small_pipeline():
    pipe = m.build_pipeline()
    pipe.set_params(tfidf__min_df=1, tfidf__stop_words=None)
    return pipe.fit(TEXTS, LABELS)


def test_pipeline_learns_separable_topics():
    pipe = small_pipeline()
    assert list(pipe.predict(["rocket orbit nasa launch", "car engine tires"])) == ["space", "autos"]


def test_evaluate_reports_metrics():
    res = m.evaluate(small_pipeline(), TEXTS, LABELS)
    assert res.accuracy == 1.0 and res.macro_f1 == 1.0
    assert "space" in res.report


def test_save_and_load_roundtrip(tmp_path):
    pipe = small_pipeline()
    path = tmp_path / "model.joblib"
    m.save(pipe, str(path))
    assert list(m.load(str(path)).predict(TEXTS)) == list(pipe.predict(TEXTS))
