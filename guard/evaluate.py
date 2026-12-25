"""Train the detector and compare it with the rule baseline.

Pass line, fixed before the first run (2026-12-22):
  at the false-positive rate the rules actually produce, the model must catch at least as
  much as the rules on every attack type, AND still catch an attack type it never saw in
  training (leave-one-attack-out) better than the rules do. Where it does not, the table
  says so; nothing is tuned to hide it.

Split is by contest, so no account, device, subnet or card appears on both sides.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from guard import baseline, features  # noqa: E402
from sim.simulate import ATTACKS, simulate  # noqa: E402

PARAMS = dict(objective='binary', n_estimators=300, learning_rate=0.05, num_leaves=15,
              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=1.0, verbose=-1, random_state=0)


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([features.build(g) for _, g in df.groupby('contest', sort=False)]).loc[df.index]


def fit(X: pd.DataFrame, y: pd.Series) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**PARAMS).fit(X, y)


def threshold_at_fpr(scores: np.ndarray, y: np.ndarray, fpr: float) -> float:
    """Smallest threshold whose false-positive rate on genuine events is <= fpr."""
    neg = np.sort(scores[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    return float(neg[k]) if k < len(neg) else float('-inf')


def recall(scores, mask, thr) -> float:
    return float((scores[mask] > thr).mean()) if mask.any() else float('nan')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--contests', type=int, default=12)
    ap.add_argument('--test-contests', type=int, default=4)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', type=pathlib.Path, default=pathlib.Path('out/eval.md'))
    a = ap.parse_args()

    df = simulate(a.contests, a.seed)
    X = featurize(df)
    y = df.label
    test = df.contest >= a.contests - a.test_contests
    Xtr, ytr, Xte, yte = X[~test], y[~test], X[test], y[test].to_numpy()
    actor_te = df.actor[test].to_numpy()
    genuine = yte == 0

    rules = baseline.score(Xte)
    rules_fpr = float((rules[genuine] >= 1).mean())

    model = fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    thr_rules_fpr = threshold_at_fpr(p, yte, rules_fpr)
    thr_1pct = threshold_at_fpr(p, yte, 0.01)

    lines = [
        '# PawVote Guard detector vs rule baseline (SYNTHETIC data)',
        '',
        f'{len(df)} events, {a.contests} contests ({a.test_contests} held out), seed {a.seed}. '
        f'Test set: {int(genuine.sum())} genuine, {int((~genuine).sum())} abuse.',
        '',
        'Every number below is measured on attacks we wrote ourselves. It shows the harness works '
        'and where the model adds something over rules; it is not a claim about real abuse.',
        '',
        f'Rules block {rules_fpr:.2%} of genuine votes. Model PR-AUC {average_precision_score(yte, p):.3f}.',
        '',
        '## Catch rate by attack type',
        '',
        f'| attack | events | rules | model at the rules\' FPR ({rules_fpr:.2%}) | model at 1% FPR | '
        'model at 1% FPR, never trained on this attack |',
        '|---|---|---|---|---|---|',
    ]
    verdict = []
    for name in ATTACKS:
        m = actor_te == name
        keep = (df.actor[~test] != name).to_numpy()
        p_loo = fit(Xtr[keep], ytr[keep]).predict_proba(Xte)[:, 1]
        # threshold from genuine events only, so the unseen attack cannot leak into it
        thr_loo = threshold_at_fpr(p_loo, yte, 0.01)
        thr_loo_rules = threshold_at_fpr(p_loo, yte, rules_fpr)
        r_rules = recall(rules, m, 0.5)
        r_model = recall(p, m, thr_rules_fpr)
        r_loo_rules = recall(p_loo, m, thr_loo_rules)
        lines.append(f'| {name} | {int(m.sum())} | {r_rules:.1%} | {r_model:.1%} | '
                     f'{recall(p, m, thr_1pct):.1%} | {recall(p_loo, m, thr_loo):.1%} |')
        verdict.append((name, r_model >= r_rules, r_loo_rules > r_rules, r_loo_rules))
    lines += ['', '## Genuine votes wrongly blocked', '',
              '| genuine group | events | rules | model at 1% FPR |', '|---|---|---|---|']
    for name in ('human', 'human_burst'):
        m = actor_te == name
        lines.append(f'| {name} | {int(m.sum())} | {(rules[m] >= 1).mean():.1%} | {(p[m] > thr_1pct).mean():.1%} |')
    lines += ['', '## Pass line', '']
    for name, seen_ok, unseen_ok, r in verdict:
        lines.append(f'- {name}: seen {"PASS" if seen_ok else "FAIL"}; '
                     f'unseen {"PASS" if unseen_ok else "FAIL"} (catches {r:.1%} at the rules\' FPR)')
    imp = pd.Series(model.booster_.feature_importance('gain'), index=features.FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False).head(8)
    lines += ['', '## What the model leans on (share of gain)', '']
    lines += [f'- {k}: {v:.1%}' for k, v in imp.items()]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
