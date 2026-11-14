"""Признаки серии для person (идея Гоши) и их оценка по дням.

python scripts/person_series.py [--data-root ПУТЬ] [--out-dir artifacts/series]

Два варианта:

* stream (основной, для Гоши): серия из stream-файлов, ±35 с, то есть предыдущий и следующий кадр.
  Считается одинаково для train и test. Файл ``person_series_stream.csv``, все id train и test.
* pool (диагностика, только train): серия из машинного пула за ±5 и ±15 минут. Пула за дни теста нет,
  поэтому для сабмита этот вариант не годится: он показывает потолок идеи при длинной серии.
  Файл ``person_series_pool_train.csv``.

Оценка без подбора по метке: AP признака среди person по каждому дню и AP E03 без YOLO
с добавкой ``w · (1 − h_ratio_max)`` для person, где вес выбран на другом дне.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.data import find_data_root, load_data, scored  # noqa: E402
from kira_audit.rules import E03N, load_context, normalize_classes, raw_score  # noqa: E402
from kira_audit.series import COLUMNS, SeriesConfig, series_features  # noqa: E402

WEIGHTS = [0.05, 0.1, 0.2, 0.3, 0.5]


def _ap(y, s) -> float:
    return float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def evaluate(name: str, train: pd.DataFrame, feats: pd.DataFrame, base: np.ndarray) -> None:
    days = sorted(train["day"].unique())
    person = (train["class_name"] == "person").to_numpy()
    y = train["error"].to_numpy()
    by_day = {d: (train["day"] == d).to_numpy() for d in days}
    n = feats["series_n"].to_numpy()
    print(f"\n== {name}")
    print(
        "   series_n у person, медиана по дням: "
        + " / ".join(f"{np.nanmedian(n[person & by_day[d]]):.0f}" for d in days)
        + "; доля person с серией > 1: "
        + " / ".join(f"{np.mean(n[person & by_day[d]] > 1):.2f}" for d in days)
    )
    print(
        "   AP внутри person (выше = вероятнее ошибка), доля ошибок: "
        + " / ".join(f"{y[person & by_day[d]].mean():.2f}" for d in days)
    )
    signals = {
        "1 − confidence": 1 - train["confidence"].to_numpy(),
        "1 − h_ratio_max": 1 - feats["h_ratio_max"].to_numpy(),
        "1 − h_ratio_med": 1 - feats["h_ratio_med"].to_numpy(),
        "y2_gap_max": feats["y2_gap_max"].to_numpy(),
    }
    for label, s in signals.items():
        aps = [_ap(y[person & by_day[d]], np.nan_to_num(s[person & by_day[d]])) for d in days]
        print(f"   {label:18s} " + " / ".join(f"{a:.3f}" for a in aps))

    add = np.where(person, np.nan_to_num(1 - feats["h_ratio_max"].to_numpy()), 0.0)
    for d in days:
        fit = [o for o in days if o != d][0]
        best = max(WEIGHTS, key=lambda w: _ap(y[by_day[fit]], (base + w * add)[by_day[fit]]))
        gain_fit = _ap(y[by_day[fit]], (base + best * add)[by_day[fit]]) - _ap(
            y[by_day[fit]], base[by_day[fit]]
        )
        w = best if gain_fit > 0 else 0.0
        ap0, ap1 = _ap(y[by_day[d]], base[by_day[d]]), _ap(y[by_day[d]], (base + w * add)[by_day[d]])
        print(
            f"   E03 без YOLO + w·(1 − h_ratio_max), проверка {d}: {ap0:.4f} → {ap1:.4f} "
            f"({ap1 - ap0:+.4f}), w={w} выбран на {fit}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out-dir", default="artifacts/series")
    args = parser.parse_args()

    root = find_data_root(args.data_root)
    data = load_data(root)
    context, stream = load_context(root)
    train, test = scored(normalize_classes(data["train"])), normalize_classes(data["test"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = SeriesConfig()
    both = pd.concat([train.drop(columns="error"), test], ignore_index=True)
    stream_feats = series_features(both, stream, cfg)
    pd.concat([both[["id"]], stream_feats], axis=1).to_csv(
        out_dir / "person_series_stream.csv", index=False, float_format="%.4f"
    )

    base = raw_score(train, context, stream, E03N)
    evaluate(
        "stream ±35 с (train и test одинаково)",
        train,
        stream_feats.iloc[: len(train)].reset_index(drop=True),
        base,
    )

    pool = normalize_classes(pd.read_csv(root / "machine_predictions.csv"))
    source = pd.concat([pool, stream], ignore_index=True).drop_duplicates(
        ["frame_id", "x1", "y1", "x2", "y2"]
    )
    for minutes in (5, 15):
        feats = series_features(train, source, replace(cfg, window_s=minutes * 60.0))
        evaluate(f"пул ±{minutes} мин (только train, диагностика)", train, feats, base)
        if minutes == 5:
            pd.concat([train[["id"]], feats], axis=1).to_csv(
                out_dir / "person_series_pool_train.csv", index=False
            )

    print(
        f"\nфайлы: {out_dir / 'person_series_stream.csv'} (train+test), "
        f"{out_dir / 'person_series_pool_train.csv'}"
    )
    n_test = stream_feats.iloc[len(train) :]["series_n"]
    print(
        f"test: person {n_test.notna().sum()}, из них с серией > 1: {(n_test > 1).sum()}; колонки {COLUMNS}"
    )


if __name__ == "__main__":
    main()
