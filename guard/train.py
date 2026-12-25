"""Train the detector on synthetic contests and save it for the server.

Writes guard/model.txt (LightGBM) and guard/model.json (threshold, provenance).
The threshold is the score that lets through all but 1% of genuine votes on contests the
model did not train on.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from guard import features  # noqa: E402
from guard.evaluate import featurize, fit, threshold_at_fpr  # noqa: E402
from sim.simulate import simulate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--contests', type=int, default=16)
    ap.add_argument('--holdout', type=int, default=4)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--fpr', type=float, default=0.01)
    a = ap.parse_args()

    df = simulate(a.contests, a.seed)
    X, y = featurize(df), df.label
    test = (df.contest >= a.contests - a.holdout).to_numpy()
    model = fit(X[~test], y[~test])
    p = model.predict_proba(X[test])[:, 1]
    thr = threshold_at_fpr(p, y[test].to_numpy(), a.fpr)
    model.booster_.save_model(str(HERE / 'model.txt'))
    meta = dict(threshold=thr, target_fpr=a.fpr, features=features.FEATURES,
                trained_on='synthetic', contests=a.contests, holdout=a.holdout, seed=a.seed,
                events=int(len(df)), holdout_recall=float((p[y[test].to_numpy() == 1] > thr).mean()))
    (HERE / 'model.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in meta.items() if k != 'features'}, indent=1))


if __name__ == '__main__':
    main()
