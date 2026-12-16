# ml-text-classifier

> **Demo / portfolio project.** A clean, end-to-end scikit-learn text classification pipeline with a small train / eval / predict CLI, the kind of baseline I build before reaching for larger models.

## What it does
- **Pipeline:** `TfidfVectorizer` (unigrams + bigrams, sublinear TF, English stop words) → `LogisticRegression`.
- **Data:** 4 topics from the public 20 Newsgroups dataset (`comp.graphics`, `rec.autos`, `sci.med`, `sci.space`), headers/footers/quotes stripped so the model learns from body text. scikit-learn downloads it once (~14 MB) and caches it.
- **Evaluation:** accuracy, macro F1 and a per-class report on the held-out test split.
- **Persistence:** saves/loads the fitted pipeline with joblib.
- **Tests:** pytest on a tiny in-memory corpus, so tests run offline in about a second.

## Layout
```
textclf/
  model.py   build_pipeline(), load_newsgroups(), evaluate(), save()/load()
  cli.py     train | eval | predict
tests/       pytest suite
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m textclf.cli train                 # trains, saves models/textclf.joblib, then evaluates
python -m textclf.cli eval
python -m textclf.cli predict "The shuttle reached orbit after launch" "My car needs new brake pads"
python -m textclf.cli --categories sci.space rec.autos train   # any 20 Newsgroups categories
pytest -q
```

Measured result (scikit-learn 1.10):
```
trained on 2365 docs in 2.5s -> models/textclf.joblib
test docs: 1575
accuracy:  0.864
macro F1:  0.865
```
```
sci.space        The shuttle reached orbit after launch
rec.autos        My car needs new brake pads
sci.med          The doctor prescribed antibiotics for the infection
comp.graphics    Rendering 3D polygons with OpenGL shaders
```

## Next steps a real project would add
Hyperparameter search (`GridSearchCV` over `C` and n-grams), a calibrated confidence threshold, and a small FastAPI endpoint for serving.

## License
MIT
