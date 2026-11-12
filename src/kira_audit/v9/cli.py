"""V9 commands: external inputs, official day CV, and checked submission."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from ..cv import baseline_confidence, leave_one_day_out
from .bundle import Bundle, prepare_bundle
from .model import V9Predictor, reproduce, write_checked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "cv", "predict", "reproduce"])
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/v9"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.archive is None:
            parser.error("prepare requires --archive /path/to/rascar_v9_solution.zip")
        bundle = prepare_bundle(args.archive.expanduser(), args.bundle.expanduser())
        print(f"Feature bundle ready: {bundle.root}")
        return 0
    bundle = Bundle(args.bundle.expanduser())
    bundle.verify()
    if args.command == "cv":
        model = V9Predictor(bundle)
        baseline = leave_one_day_out(model.train, baseline_confidence)
        result = leave_one_day_out(model.train, model.fit_predict)
        comparison = result.merge(baseline[["day", "ap"]], on="day", suffixes=("_v9", "_baseline"))
        output = args.out or bundle.root / "results/day_cv.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(output, index=False)
        print(comparison.to_string(index=False))
        print(f"Saved: {output}")
        return 0
    output = args.out or Path("submissions/submission_v9.csv")
    if args.command == "reproduce":
        submission = reproduce(bundle, output)
    else:
        model = V9Predictor(bundle)
        scores = model.fit_predict(model.train, model.test)
        submission = write_checked(model.test.id, scores, model.template, output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    expected = bundle.json("manifest.json")["submission_sha256"]
    if digest != expected:
        raise ValueError("Submission differs from frozen v9; check inputs and dependency versions")
    print(f"OK: {len(submission)} rows; {output}; SHA256={digest}")
    return 0
