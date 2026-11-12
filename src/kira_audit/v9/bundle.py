"""Local feature bundle. Competition data and model outputs never enter Git."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pandas as pd

from ..data import add_day, scored

BUNDLE_SHA256 = "bde3549c646b258ad517ad13d0910bd1302bf762ad15678a13e96e0e377932b9"


@dataclass(frozen=True)
class Bundle:
    root: Path

    def csv(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.root / name)

    def json(self, name: str) -> dict:
        return json.loads((self.root / name).read_text())

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train = scored(add_day(self.csv("data/train.csv")))
        test = scored(add_day(self.csv("data/test.csv")))
        template = self.csv("data/sample_submission.csv")
        if not train.id.is_unique or not test.id.is_unique or set(train.id) & set(test.id):
            raise ValueError("Train/test IDs must be unique and disjoint")
        if "error" in test or set(test.id) != set(template.id):
            raise ValueError("Unexpected test schema or template IDs")
        return train, test, template

    def verify(self) -> None:
        manifest = self.json("manifest.json")
        if manifest.get("version") != "rascar_v9" or manifest.get("selected") != "dual_visual":
            raise ValueError("Expected the frozen rascar_v9 feature bundle")
        for name, expected in manifest["input_sha256"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid bundle path")
            actual = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Changed feature input: {name}")


def prepare_bundle(archive: Path, destination: Path) -> Bundle:
    """Extract checked numeric inputs only; never execute code from the archive."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != BUNDLE_SHA256:
        raise ValueError("Expected the original rascar_v9_solution.zip; archive SHA256 differs")
    if destination.exists() and any(destination.iterdir()):
        bundle = Bundle(destination)
        bundle.verify()
        return bundle
    with zipfile.ZipFile(archive) as source:
        manifests = [n for n in source.namelist() if n.endswith("/manifest.json")]
        if len(manifests) != 1:
            raise ValueError("Expected one manifest.json in rascar_v9_solution.zip")
        manifest_name = manifests[0]
        prefix = manifest_name.removesuffix("manifest.json")
        manifest = json.loads(source.read(manifest_name))
        if manifest.get("version") != "rascar_v9":
            raise ValueError("Wrong feature archive")
        wanted = set(manifest["input_sha256"])
        wanted.update(
            {
                "manifest.json",
                "person_v7/output/pose.json",
                "solution_v3/experiment_manifest.json",
                "solution_v9/grounding_config.json",
                "solution_v9/world_config.json",
            }
        )
        for name in sorted(wanted):
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid archive path")
            if relative.suffix not in {".csv", ".npz", ".json"}:
                raise ValueError("Only feature/data files may be extracted")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(prefix + name) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    bundle = Bundle(destination)
    bundle.verify()
    return bundle
