"""Reproduce frozen v8 from the original archive; no GPU or third-party packages."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

ARCHIVE_SHA256 = "b4846f1e9e2a7d9aac14b0f6e8ee96b3fc83d2eb535fd3149c71173a893e1927"


def rank(values):
    values = [round(float(v), 12) for v in values]
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[i]] == values[order[j]]:
            j += 1
        for k in order[i:j]:
            result[k] = (i + 1 + j) / (2 * len(order))
        i = j
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Not the original rascar_v8_solution.zip")
    with zipfile.ZipFile(args.archive) as z:
        hashes = json.loads(z.read("input_hashes.json"))
        for name, expected in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError("Changed input: " + name)

        def rows(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode())))

        sample = rows("inputs/sample_submission.csv")
        v4_rows = rows("inputs/submission_v4.csv")
        pose_rows = rows("inputs/pose_features_test.csv")
    ids = [r["id"] for r in sample]
    v4 = {r["id"]: r for r in v4_rows}
    pose = {r["id"]: r for r in pose_rows}
    if (
        len(ids) != 362
        or len(set(ids)) != 362
        or len(v4_rows) != 362
        or len(pose_rows) != 362
        or set(ids) != set(v4)
        or set(ids) != set(pose)
    ):
        raise ValueError("Invalid IDs")
    rules = ["duplicate", "person_bottom", "hand_edge", "cup_unsupported", "spike"]
    pose_scores = []
    for id_ in ids:
        r = pose[id_]
        pose_scores.append(float(r["base"]) + sum(float(r[c]) for c in rules) + float(r["pose_continuous"]))
    a = rank([v4[id_]["score"] for id_ in ids])
    b = rank(pose_scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "score"])
        for id_, x, y in zip(ids, a, b):
            writer.writerow([id_, f"{(x + y) / 2:.12f}"])
    print("rows=362 sha256=" + hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
