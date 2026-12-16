"""CLI: `train`, `eval` and `predict` subcommands."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import model as m


def cmd_train(args) -> None:
    texts, labels = m.load_newsgroups("train", args.categories)
    t0 = time.perf_counter()
    pipe = m.build_pipeline(C=args.C).fit(texts, labels)
    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    m.save(pipe, args.model)
    print(f"trained on {len(texts)} docs in {time.perf_counter() - t0:.1f}s -> {args.model}")
    if not args.skip_eval:
        cmd_eval(args)


def cmd_eval(args) -> None:
    pipe = m.load(args.model)
    texts, labels = m.load_newsgroups("test", args.categories)
    res = m.evaluate(pipe, texts, labels)
    print(f"test docs: {len(texts)}")
    print(f"accuracy:  {res.accuracy:.3f}")
    print(f"macro F1:  {res.macro_f1:.3f}")
    print(res.report)


def cmd_predict(args) -> None:
    pipe = m.load(args.model)
    for text, label in zip(args.text, pipe.predict(args.text)):
        print(f"{label:<16} {text}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TF-IDF + logistic regression text classifier (demo)")
    ap.add_argument("--model", default="models/textclf.joblib")
    ap.add_argument("--categories", nargs="+", default=m.DEFAULT_CATEGORIES)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="train on the 20 Newsgroups train split, then evaluate")
    tr.add_argument("--C", type=float, default=10.0, help="inverse regularisation strength")
    tr.add_argument("--skip-eval", action="store_true")
    tr.set_defaults(func=cmd_train)
    sub.add_parser("eval", help="evaluate a saved model on the test split").set_defaults(func=cmd_eval)
    pr = sub.add_parser("predict", help="classify one or more texts")
    pr.add_argument("text", nargs="+")
    pr.set_defaults(func=cmd_predict)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
