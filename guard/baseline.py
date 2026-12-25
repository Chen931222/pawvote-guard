"""Rate-limit rules.

RULES are the limits the project started with; nobody tuned them. They stay as a reference.
TUNED are the limits the website runs for free votes. Their cut-offs come from the search in
notebooks/pawvote_guard.ipynb, and one firing is enough to hold a vote.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RULES = {
    'device burst (>=3 votes / 10 min)': lambda f: f.dev_events_10m >= 3,
    'device farms accounts (>=3 accounts / 24 h)': lambda f: f.dev_accounts_24h >= 3,
    'subnet crowd (>=8 accounts / 24 h)': lambda f: f.sub_accounts_24h >= 8,
    'card declines (>=50% over >=3 tries)': lambda f: (f.card_fail_rate_24h >= 0.5) & (f.card_n_24h + f.dev_cards_24h >= 3),
    'new account, instant vote': lambda f: (f.log_account_age < np.log10(600)) & (f.log_dwell < np.log10(2000)),
}

TUNED = {
    'Rapid repeat votes from one device': lambda f: f.dev_events_10m >= 3,
    'Many accounts voting from one device': lambda f: f.dev_accounts_24h >= 3,
    'Many new accounts on one network': lambda f: f.sub_accounts_24h >= 40,
    'Voted within moments of opening the page': lambda f: f.log_dwell < np.log10(3000),
}


def flags(feat: pd.DataFrame, rules: dict = RULES) -> pd.DataFrame:
    return pd.DataFrame({name: rule(feat).astype(int) for name, rule in rules.items()}, index=feat.index)


def score(feat: pd.DataFrame, rules: dict = RULES) -> np.ndarray:
    """Number of rules triggered; blocking at >=1 is the usual deployment."""
    return flags(feat, rules).sum(axis=1).to_numpy()
