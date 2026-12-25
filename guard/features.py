"""Online features for one vote event.

Every feature uses only events strictly before the current one (plus the current event's
own fields), so the same code can score a live vote. Windows are kept per device, subnet,
card and account. Nothing is kept per entry: if it were, junk votes sent to a rival's entry
would get that rival's genuine votes held too.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

M10, H24 = 600, 86400
DURATION = 7 * 86400

FEATURES = [
    'kind_paid', 'pack', 'pay_failed',
    'log_account_age', 'log_dwell', 'log_secs_to_deadline',
    'dev_events_10m', 'dev_events_24h', 'dev_accounts_24h', 'dev_cards_24h', 'dev_gap_cv',
    'sub_events_10m', 'sub_accounts_24h',
    'card_n_24h', 'card_fail_rate_24h',
    'acct_events', 'acct_entries', 'acct_return_rate',
]

COL = {name: i for i, name in enumerate(FEATURES)}


class Window:
    """Events for one key, pruned to the last 24 hours."""

    __slots__ = ('q',)

    def __init__(self):
        self.q: deque = deque()

    def prune(self, now: float):
        q = self.q
        while q and q[0][0] < now - H24:
            q.popleft()

    def since(self, now: float, span: float):
        return [x for x in self.q if x[0] >= now - span]


def _gap_cv(times: list[float]) -> float:
    """Coefficient of variation of the last gaps. Timers give values near 0; people don't."""
    if len(times) < 4:
        return -1.0
    gaps = np.diff(times[-6:])
    m = gaps.mean()
    return float(gaps.std() / m) if m > 0 else 0.0


class FeatureState:
    """Rolling state for one contest. `observe` returns the features of an event computed
    from everything seen before it, then records the event. Batch training and the live
    server share this code; the inputs still differ, because training events are simulated."""

    def __init__(self, duration: float = DURATION):
        self.duration = duration
        self.dev = defaultdict(Window)
        self.sub = defaultdict(Window)
        self.card = defaultdict(Window)
        self.acct_n = defaultdict(int)
        self.acct_entries = defaultdict(set)
        self.acct_days = defaultdict(set)

    def observe(self, r) -> np.ndarray:
        """r has: ts, entry, account, device, subnet, card, kind, pack, pay_failed,
        account_created_ts, dwell_ms. The referrer is left out on purpose: the client writes it,
        and in the simulator it gave the answer away."""
        col = COL
        f = np.zeros(len(FEATURES), dtype=np.float32)
        t = r.ts
        age = max(t - r.account_created_ts, 1.0)
        paid = r.kind == 'paid'
        # pandas 3 turns a missing card into NaN, which `is not None` would count as a card
        card = r.card if isinstance(r.card, str) else None
        f[col['kind_paid']] = paid
        f[col['pack']] = r.pack
        f[col['pay_failed']] = r.pay_failed
        f[col['log_account_age']] = np.log10(age)
        f[col['log_dwell']] = np.log10(max(r.dwell_ms, 1.0))
        f[col['log_secs_to_deadline']] = np.log10(max(self.duration - t, 1.0))

        d = self.dev[r.device]
        d.prune(t)
        f[col['dev_events_10m']] = len(d.since(t, M10))
        f[col['dev_events_24h']] = len(d.q)
        f[col['dev_accounts_24h']] = len({x[1] for x in d.q} | {r.account})
        f[col['dev_cards_24h']] = len({x[2] for x in d.q if x[2] is not None})
        f[col['dev_gap_cv']] = _gap_cv([x[0] for x in d.q] + [t])

        s = self.sub[r.subnet]
        s.prune(t)
        f[col['sub_events_10m']] = len(s.since(t, M10))
        f[col['sub_accounts_24h']] = len({x[1] for x in s.q} | {r.account})

        if paid and card is not None:
            c = self.card[card]
            c.prune(t)
            f[col['card_n_24h']] = len(c.q)
            f[col['card_fail_rate_24h']] = np.mean([x[1] for x in c.q]) if c.q else 0.0
            # declines seen on this device matter more than per-card history when cards rotate
            fails = [x[3] for x in d.q if x[3] is not None]
            if len(fails) >= 2:
                f[col['card_fail_rate_24h']] = max(f[col['card_fail_rate_24h']], float(np.mean(fails)))

        f[col['acct_events']] = self.acct_n[r.account]
        f[col['acct_entries']] = len(self.acct_entries[r.account] | {r.entry})
        days_known = max(min(age, max(t, 1.0)) / 86400.0, 1.0)
        f[col['acct_return_rate']] = len(self.acct_days[r.account]) / days_known

        # record after reading
        d.q.append((t, r.account, card, r.pay_failed if paid else None))
        s.q.append((t, r.account))
        if paid and card is not None:
            self.card[card].q.append((t, r.pay_failed))
        self.acct_n[r.account] += 1
        self.acct_entries[r.account].add(r.entry)
        self.acct_days[r.account].add(int(t // 86400))
        return f


def build(df: pd.DataFrame) -> pd.DataFrame:
    """df is one contest sorted by ts. Returns one feature row per event."""
    state = FeatureState()
    out = np.vstack([state.observe(r) for r in df.itertuples(index=False)])
    return pd.DataFrame(out, columns=FEATURES, index=df.index)
