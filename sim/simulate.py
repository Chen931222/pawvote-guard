"""Synthetic vote-event generator for PawVote Guard.

Everything here is SYNTHETIC. It exists so the detector, the rule baseline and the
evaluation harness can be built and stress-tested before real vote logs exist.
Numbers produced from this data say how the detector behaves on the attacks we wrote,
not how it behaves on real abuse. Real human logs (a sandbox mini-contest) replace the
"human" half later; the attack half stays synthetic and is always reported per type,
including one type the model never saw in training.

Product model the events assume:
- free vote: one per verified account per day; a sponsor matches each counted free vote.
- paid vote pack: 5 / 10 / 20 / 50 votes, sandbox checkout.

Event row (one vote action):
  ts, contest, entry, account, device, subnet, card, kind(free|paid), pack, pay_failed,
  account_created_ts, dwell_ms, referrer(share|direct), label, actor
label: 0 = genuine, 1 = abuse.  actor: human | human_burst | script | farm | cardtest | proxy
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

DAY = 86400
DURATION = 7 * DAY
PACKS = np.array([5, 10, 20, 50])
PACK_P = np.array([0.45, 0.35, 0.15, 0.05])

COLS = ['ts', 'contest', 'entry', 'account', 'device', 'subnet', 'card', 'kind', 'pack',
        'pay_failed', 'account_created_ts', 'dwell_ms', 'referrer', 'label', 'actor']


class Ids:
    """Namespaced id factory so entities never collide across contests."""

    def __init__(self, contest: int):
        self.c = contest
        self.n = {}

    def new(self, kind: str) -> str:
        self.n[kind] = self.n.get(kind, 0) + 1
        return f'{kind}{self.c}_{self.n[kind]}'


def _row(ts, contest, entry, account, device, subnet, card, kind, pack, failed, created,
         dwell, referrer, label, actor):
    return (float(ts), contest, entry, account, device, subnet, card, kind, int(pack),
            int(failed), float(created), float(dwell), referrer, label, actor)


def _human_time(rng, share_times):
    """Humans vote shortly after the owner shares the link, or in the closing surge."""
    if rng.random() < 0.45:
        return DURATION - min(rng.exponential(0.9 * DAY), DURATION - 60)
    t0 = rng.choice(share_times)
    return min(t0 + rng.exponential(3 * 3600), DURATION - 1)


def humans(rng, contest, ids, entries, rows):
    for entry in entries:
        popularity = rng.lognormal(0, 0.8)
        circle = max(3, rng.poisson(14 * popularity))
        share_times = np.sort(rng.uniform(0, DURATION * 0.9, size=rng.integers(2, 6)))
        office_subnet = ids.new('sub')  # a workplace / campus shared by part of the circle
        household = None
        for _ in range(circle):
            account = ids.new('acc')
            # shared household device / connection for ~10% of people
            if household is not None and rng.random() < 0.10:
                device, subnet, card = household
            else:
                device = ids.new('dev')
                subnet = office_subnet if rng.random() < 0.15 else ids.new('sub')
                card = ids.new('card')
                household = (device, subnet, card)
            first = _human_time(rng, share_times)
            # many genuine supporters sign up only to vote, so young accounts are normal
            if rng.random() < 0.55:
                created = first - rng.exponential(240)
            else:
                created = first - rng.lognormal(np.log(40 * DAY), 1.2)
            referrer = 'share' if rng.random() < 0.7 else 'direct'
            # daily free vote with decaying return probability
            day0 = int(first // DAY)
            p_return = rng.beta(2, 4)
            t = first
            for day in range(day0, 7):
                if day > day0:
                    if rng.random() > p_return:
                        continue
                    t = day * DAY + rng.uniform(7 * 3600, 23.5 * 3600)
                    if t >= DURATION:
                        break
                # 6% of people look around and vote for a second entry on other days
                target = entry if rng.random() > 0.06 else rng.choice(entries)
                rows.append(_row(t, contest, target, account, device, subnet, None, 'free', 1, 0,
                                 created, rng.lognormal(np.log(24000), 0.7), referrer, 0, 'human'))
                # some buy a pack right after voting
                if rng.random() < 0.12:
                    failed = rng.random() < 0.04
                    tp = t + rng.uniform(20, 240)
                    rows.append(_row(tp, contest, target, account, device, subnet, card, 'paid',
                                     rng.choice(PACKS, p=PACK_P), failed, created,
                                     rng.lognormal(np.log(45000), 0.6), referrer, 0, 'human'))
                    if failed and rng.random() < 0.7:  # retry once
                        rows.append(_row(tp + rng.uniform(30, 120), contest, target, account, device,
                                         subnet, card, 'paid', rng.choice(PACKS, p=PACK_P), 0, created,
                                         rng.lognormal(np.log(20000), 0.6), referrer, 0, 'human'))


def human_bursts(rng, contest, ids, entries, rows):
    """The false-positive trap: an owner rallies a class / office in the final hours.
    Dozens of brand-new accounts on one subnet vote for one entry within minutes. Genuine."""
    for entry in rng.choice(entries, size=3, replace=False):
        subnet = ids.new('sub')
        t0 = DURATION - rng.uniform(1800, 10 * 3600)
        for _ in range(rng.integers(20, 45)):
            t = t0 + rng.exponential(600)
            if t >= DURATION:
                continue
            account, device = ids.new('acc'), ids.new('dev')
            rows.append(_row(t, contest, entry, account, device, subnet, None, 'free', 1, 0,
                             t - rng.exponential(150), rng.lognormal(np.log(15000), 0.6),
                             'share', 0, 'human_burst'))
            if rng.random() < 0.15:
                rows.append(_row(t + rng.uniform(20, 200), contest, entry, account, device, subnet,
                                 ids.new('card'), 'paid', rng.choice(PACKS, p=PACK_P), 0,
                                 t - 150, rng.lognormal(np.log(40000), 0.6), 'share', 0, 'human_burst'))


def bot_script(rng, contest, ids, entries, rows):
    """One machine cycling throwaway accounts on a timer to farm the daily free vote."""
    entry = rng.choice(entries)
    devices = [ids.new('dev') for _ in range(rng.integers(1, 3))]
    subnets = [ids.new('sub') for _ in range(rng.integers(1, 3))]
    for day in rng.choice(np.arange(2, 7), size=rng.integers(1, 4), replace=False):
        t = day * DAY + rng.uniform(0, 20 * 3600)
        period = rng.uniform(15, 45)
        for _ in range(rng.integers(40, 120)):
            t += period + rng.normal(0, 1.5)
            if t >= DURATION:
                break
            rows.append(_row(t, contest, entry, ids.new('acc'), rng.choice(devices), rng.choice(subnets),
                             None, 'free', 1, 0, t - rng.uniform(5, 60), rng.uniform(300, 1500),
                             'direct', 1, 'script'))


def bot_farm(rng, contest, ids, entries, rows):
    """Paid click farm: real phones, a few accounts each, human-ish dwell, accounts aged a
    day or two, comes back every single day. Slow and patient on purpose."""
    entry = rng.choice(entries)
    subnets = [ids.new('sub') for _ in range(rng.integers(2, 5))]
    start_day = int(rng.integers(1, 4))
    for _ in range(rng.integers(12, 30)):  # phones
        device, subnet = ids.new('dev'), rng.choice(subnets)
        for _ in range(rng.integers(3, 8)):  # accounts per phone
            account = ids.new('acc')
            created = start_day * DAY - rng.uniform(0.5 * DAY, 3 * DAY)
            for day in range(start_day, 7):
                if rng.random() < 0.05:
                    continue
                t = day * DAY + rng.uniform(9 * 3600, 22 * 3600)
                rows.append(_row(t, contest, entry, account, device, subnet, None, 'free', 1, 0,
                                 created, rng.lognormal(np.log(9000), 0.5), 'direct', 1, 'farm'))


def bot_cardtest(rng, contest, ids, entries, rows):
    """Stolen-card testing through the smallest pack. Mostly declines."""
    device, subnet = ids.new('dev'), ids.new('sub')
    t = rng.uniform(DAY, 6.5 * DAY)
    account = ids.new('acc')
    created = t - rng.uniform(60, 900)
    for i in range(rng.integers(25, 80)):
        t += rng.exponential(25)
        if t >= DURATION:
            break
        if i % 12 == 11:  # rotates account now and then
            account, created = ids.new('acc'), t - rng.uniform(10, 120)
        rows.append(_row(t, contest, rng.choice(entries), account, device, subnet, ids.new('card'),
                         'paid', 5, rng.random() < 0.72, created, rng.uniform(800, 4000),
                         'direct', 1, 'cardtest'))


def bot_proxy(rng, contest, ids, entries, rows):
    """Script behind rotating residential proxies with spoofed device ids: every vote looks
    like a new person on a new connection. Only timing, dwell and account age give it away."""
    entry = rng.choice(entries)
    for day in rng.choice(np.arange(2, 7), size=rng.integers(1, 3), replace=False):
        t = day * DAY + rng.uniform(0, 20 * 3600)
        for _ in range(rng.integers(40, 100)):
            t += rng.uniform(20, 90)
            if t >= DURATION:
                break
            rows.append(_row(t, contest, entry, ids.new('acc'), ids.new('dev'), ids.new('sub'), None,
                             'free', 1, 0, t - rng.uniform(10, 300), rng.uniform(500, 3000),
                             'direct', 1, 'proxy'))


ATTACKS = {'script': bot_script, 'farm': bot_farm, 'cardtest': bot_cardtest, 'proxy': bot_proxy}


def simulate(n_contests: int, seed: int, n_entries: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[tuple] = []
    for c in range(n_contests):
        ids = Ids(c)
        entries = np.array([f'e{c}_{i}' for i in range(n_entries)])
        humans(rng, c, ids, entries, rows)
        human_bursts(rng, c, ids, entries, rows)
        for name, fn in ATTACKS.items():
            for _ in range(rng.integers(1, 3)):
                fn(rng, c, ids, entries, rows)
    df = pd.DataFrame(rows, columns=COLS)
    df = df[(df.ts >= 0) & (df.ts < DURATION)]
    return df.sort_values(['contest', 'ts'], kind='stable').reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--contests', type=int, default=12)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', type=pathlib.Path, default=pathlib.Path('data/votes_synth.parquet'))
    a = ap.parse_args()
    df = simulate(a.contests, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out.with_suffix('.csv'), index=False)
    print(f'{len(df)} events, {df.contest.nunique()} contests -> {a.out.with_suffix(".csv")}')
    print(df.groupby('actor').size().to_string())


if __name__ == '__main__':
    main()
