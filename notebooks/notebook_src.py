# %% [markdown]
# # PawVote Guard: does the vote filter need a model?
#
# PawVote Guard is a pet photo contest that raises money for shelters. Everyone gets one free
# vote a day, and a sponsor pays the shelter for every free vote that counts. So a fake free vote
# is stolen sponsor money, and a genuine vote held by mistake is an angry supporter.
#
# This notebook asks one question: **is a trained model better than a few well-tuned limits at
# holding fake free votes?**
#
# **All data here is simulated, including the genuine voters.** We have no real vote logs. The
# results compare methods on attacks we wrote ourselves. They are not a claim about real fraud.
#
# ### Result in short
#
# **No, not as a replacement.** The model alone fails two of three pass lines, and so does the
# model combined with rules.
#
# - On attacks it was trained on, LightGBM holds all fake votes. Tuned rules already hold 96%.
# - On a click farm it never saw, LightGBM holds 2%. Tuned rules hold 88%.
# - When attackers copy people, every method here gets much worse. The best holds about a third.
#
# So the limits and the per-network cap have to carry the system, and the model is an extra.
#
# ### Pass lines, written before the final run
#
# The model earns its place only if all three hold on contests nobody tuned on:
#
# 1. **Known attacks.** It catches at least 5 percentage points more than tuned rules, averaged
#    over attack types, and the 95% interval of that difference stays above zero.
# 2. **Unknown attacks.** With one attack type removed from training, its worst result is at
#    least as good as the worst result of rules tuned without that type.
# 3. **Genuine voters.** It holds at most 2% of all genuine votes and at most 5% of the votes
#    from a class or office voting together.
#
# While building this notebook on separate practice contests, the model alone failed line 2. So a
# fifth contender was added before the final run: **rules and model together**, sharing the same 1%
# budget. It is judged on the same three lines, and the lines were not changed.

# %%
import importlib, os, pathlib, sys, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', category=UserWarning)
STARTED = time.time()
for d in ('sim', 'guard'):
    pathlib.Path(d).mkdir(exist_ok=True)
    pathlib.Path(d, '__init__.py').touch()
sys.path.insert(0, os.getcwd())
print('python', sys.version.split()[0], '| pandas', pd.__version__, '| numpy', np.__version__,
      '| lightgbm', lgb.__version__)

# %% [markdown]
# ## 1. The code the website runs
#
# The next three cells are copied from the project repository by its build script. The website
# computes its features with this same `features.py`.
#
# **The simulator** writes seven-day contests: ordinary supporters, a class or office that votes
# together in the last hours, and four attacks. Three attacks cast free votes: a script on one
# machine, a click farm with real phones, and a script behind rotating connections.

# %% include sim/simulate.py

# %% [markdown]
# **The features.** Each one uses only what happened before the vote being judged.

# %% include guard/features.py

# %% [markdown]
# **The limits.** `RULES` are the five the project started with, which nobody tuned. `TUNED` are the
# ones the website runs now. Section 3 repeats the search they came from.

# %% include guard/baseline.py

# %% [markdown]
# ## 2. Data and split
#
# Three separate sets of contests, each from its own random seed. No account, phone or network
# appears in two sets.
#
# - **Train**: fit the models and search the rules.
# - **Validation**: choose every cut-off, so that 1% of genuine votes are held.
# - **Test**: measure once.
#
# Only free votes are scored, because on the website the model decides nothing else. Paid votes
# have their own limits. Paid events still count as history in the features.

# %%
from sim import simulate as sim
from guard import baseline, features

SEEDS = dict(train=101, valid=202, test=303)
CONTESTS = dict(train=16, valid=16, test=24)
BUDGET = 0.01                                  # share of genuine votes we accept to hold
ATTACKS = ['script', 'farm', 'proxy']
GENUINE = ['human', 'human_burst']
NAMES = {'script': 'Script, one machine', 'farm': 'Click farm', 'proxy': 'Script, rotating connections',
         'human': 'Ordinary supporters', 'human_burst': 'Class voting together'}

def with_features(events):
    """Features for every event, then keep the free votes."""
    X = pd.concat([features.build(g) for _, g in events.groupby('contest', sort=False)]).loc[events.index]
    free = (events.kind == 'free').to_numpy()
    return events[free].reset_index(drop=True), X[free].reset_index(drop=True)

raw = {k: sim.simulate(CONTESTS[k], SEEDS[k]) for k in SEEDS}
E, X = {}, {}
for k in raw:
    E[k], X[k] = with_features(raw[k])
y = {k: E[k].label.to_numpy() for k in E}
actor = {k: E[k].actor.to_numpy() for k in E}

pd.DataFrame({k: E[k].actor.value_counts() for k in E}).loc[GENUINE + ATTACKS].rename(index=NAMES)

# %% [markdown]
# ### How easy is this data?
#
# If one column alone separates fake from genuine, a high score says more about the simulator
# than about the detector. Below, 0.5 means a column is useless and 1.0 means it gives the
# answer away.

# %%
from sklearn.metrics import roc_auc_score

auc = pd.Series({c: roc_auc_score(y['train'], X['train'][c]) for c in features.FEATURES})
auc = np.maximum(auc, 1 - auc).sort_values(ascending=False)
auc.head(6).rename('single-column AUC').round(3).to_frame()

# %% [markdown]
# ## 3. The contenders
#
# - **Starting rules**: the five limits as they were, hold when any one fires.
# - **Tuned rules**: the same kinds of limits, with cut-offs searched over about 30,000
#   combinations. This is the fair opponent. A model gets fitted, so the rules must be too.
# - **Logistic regression**: the simplest model.
# - **LightGBM**: the kind of model the website runs.
# - **Rules + LightGBM**: hold when either one says so. Each gets half of the 1% budget, so the
#   pair is not allowed more mistakes than the others.
#
# The rule search uses train and validation together. That gives rules slightly more data than
# the models get.

# %%
OFF = np.inf
GRID = dict(burst=[3, 4, 6, 8, OFF], per_phone=[2, 3, 4, 5, 6, 8, OFF],
            network=[8, 12, 20, 30, 40, 60, OFF],
            fast_ms=[0, 1000, 2000, 3000, 5000, 8000], fast_age_s=[60, 300, 600, 3600, OFF],
            timer=[-2, 0.05, 0.10, 0.20])

def parts(F):
    """Each limit, at each cut-off, as a true/false column."""
    dwell, age, cv = 10 ** F.log_dwell.to_numpy(), 10 ** F.log_account_age.to_numpy(), F.dev_gap_cv.to_numpy()
    return dict(
        burst={k: F.dev_events_10m.to_numpy() >= k for k in GRID['burst']},
        per_phone={k: F.dev_accounts_24h.to_numpy() >= k for k in GRID['per_phone']},
        network={k: F.sub_accounts_24h.to_numpy() >= k for k in GRID['network']},
        fast={(d, a): (dwell < d) & (age < a) for d in GRID['fast_ms'] for a in GRID['fast_age_s']},
        timer={k: (cv >= 0) & (cv < k) for k in GRID['timer']})

def apply_rules(F, r):
    p = parts(F)
    return p['burst'][r['burst']] | p['per_phone'][r['per_phone']] | p['network'][r['network']] \
        | p['fast'][r['fast']] | p['timer'][r['timer']]

def search_rules(F, who):
    """Every combination once: share held in each group. Which attacks count is decided later."""
    order = np.argsort(who, kind='stable')
    groups, starts, sizes = np.unique(who[order], return_index=True, return_counts=True)
    p = {k: {c: v[order] for c, v in d.items()} for k, d in parts(F).items()}
    rows = []
    for b, vb in p['burst'].items():
        for a, va in p['per_phone'].items():
            x1 = vb | va
            for n, vn in p['network'].items():
                x2 = x1 | vn
                for f, vf in p['fast'].items():
                    x3 = x2 | vf
                    for t, vt in p['timer'].items():
                        held = np.add.reduceat(x3 | vt, starts, dtype=np.int64)
                        rows.append((b, a, n, f, t, *(held / sizes)))
    out = pd.DataFrame(rows, columns=['burst', 'per_phone', 'network', 'fast', 'timer', *groups])
    n = dict(zip(groups, sizes))
    out['genuine'] = (out.human * n['human'] + out.human_burst * n['human_burst']) / (n['human'] + n['human_burst'])
    return out

def best_rules(table, attacks, budget=BUDGET):
    ok = table[table.genuine <= budget]
    return ok.loc[ok[attacks].mean(axis=1).idxmax(), ['burst', 'per_phone', 'network', 'fast', 'timer']].to_dict()

pool_X = pd.concat([X['train'], X['valid']], ignore_index=True)
pool_actor = np.concatenate([actor['train'], actor['valid']])
table = search_rules(pool_X, pool_actor)
tuned = best_rules(table, ATTACKS)
print(f'{len(table):,} rule sets tried on {len(pool_X):,} votes')
print('chosen:', tuned)
assert (apply_rules(pool_X, tuned) == (baseline.score(pool_X, baseline.TUNED) >= 1)).all(), \
    'the website runs different limits from the ones found here'

# %%
LGB = dict(objective='binary', n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0)

def fit_lgb(F, t):
    return lgb.LGBMClassifier(**LGB).fit(F, t)

def fit_logit(F, t):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(F, t)

def cutoff(model, budget):
    """Chosen on validation, from genuine votes only. The test set is not involved."""
    s = np.sort(model.predict_proba(X['valid'])[y['valid'] == 0, 1])[::-1]
    return s[int(budget * len(s))]

def detector(fit, without=None, budget=BUDGET):
    keep = actor['train'] != without
    m = fit(X['train'][keep], y['train'][keep])
    c = cutoff(m, budget)
    return lambda F: m.predict_proba(F)[:, 1] > c

def rules(without=None, budget=BUDGET):
    r = best_rules(table, [a for a in ATTACKS if a != without], budget)
    return lambda F: apply_rules(F, r)

def together(without=None):
    r, m = rules(without, BUDGET / 2), detector(fit_lgb, without, BUDGET / 2)
    return lambda F: r(F) | m(F)

known = {
    'Starting rules': lambda F: baseline.score(F) >= 1,
    'Tuned rules': rules(),
    'Logistic regression': detector(fit_logit),
    'LightGBM': detector(fit_lgb),
    'Rules + LightGBM': together(),
}
held = {k: f(X['test']) for k, f in known.items()}

# %% [markdown]
# ## 4. Result on known attacks
#
# Share of votes held, on test contests. High is good for attacks, low is good for genuine voters.

# %%
def share_held(h, who):
    r = {NAMES[a]: h[who == a].mean() for a in ATTACKS}
    r['Average over attacks'] = np.mean(list(r.values()))
    r['All genuine votes'] = h[np.isin(who, GENUINE)].mean()
    r['Class voting together'] = h[who == 'human_burst'].mean()
    return r

result = pd.DataFrame({k: share_held(h, actor['test']) for k, h in held.items()}).T
result.style.format('{:.1%}')

# %% [markdown]
# ### Is the difference bigger than luck?
#
# The test contests are resampled 2,000 times as whole contests, because votes inside one contest
# are not independent. Both methods are compared on the same resampled contests.

# %%
def per_contest(h, attack):
    m = actor['test'] == attack
    g = pd.DataFrame({'c': E['test'].contest[m], 'h': h[m]}).groupby('c').h.agg(['sum', 'count'])
    return g.reindex(range(CONTESTS['test']), fill_value=0).to_numpy()

rng = np.random.default_rng(0)
draws = rng.integers(0, CONTESTS['test'], size=(2000, CONTESTS['test']))

def boot_average(h):
    out = []
    for a in ATTACKS:
        t = per_contest(h, a)[draws].sum(axis=1)
        out.append(t[:, 0] / t[:, 1])
    return np.mean(out, axis=0)

avg = result['Average over attacks']
gain = {}
for k in ('LightGBM', 'Rules + LightGBM'):
    lo, hi = np.quantile(boot_average(held[k]) - boot_average(held['Tuned rules']), [0.025, 0.975])
    gain[k] = (avg[k] - avg['Tuned rules'], lo, hi)
    print(f'{k} minus tuned rules: {100*gain[k][0]:+.1f} points (95% interval {100*lo:+.1f} to {100*hi:+.1f})')

# %% [markdown]
# ## 5. Attacks nobody prepared for
#
# Real attackers do not send us their method first. Here each attack type is removed in turn.
# The models are refitted and the rules are searched again without it. Then the missing attack
# arrives.

# %%
unprepared = {a: {
    'Tuned rules': rules(without=a),
    'Logistic regression': detector(fit_logit, without=a),
    'LightGBM': detector(fit_lgb, without=a),
    'Rules + LightGBM': together(without=a),
} for a in ATTACKS}

def catch_unknown(ev, F):
    who = ev.actor.to_numpy()
    return pd.DataFrame({NAMES[a]: {k: f(F[who == a]).mean() for k, f in d.items()} for a, d in unprepared.items()})

unknown = catch_unknown(E['test'], X['test'])
unknown['Worst case'] = unknown.min(axis=1)
unknown.style.format('{:.1%}')

# %%
INK, MUTED, GRIDC = '#191919', '#666666', '#e4e4e4'
COLOR = {'Tuned rules': '#257de0', 'LightGBM': '#f47230', 'Rules + LightGBM': '#00b894'}
MARK = {'Tuned rules': 'o', 'LightGBM': 's', 'Rules + LightGBM': 'D'}
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': INK, 'axes.edgecolor': GRIDC, 'figure.facecolor': 'white'})

fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
order = [NAMES[a] for a in ATTACKS][::-1]
for ax, (title, t) in zip(axes, [('Attack seen in training', result), ('Attack not seen in training', unknown)]):
    for i, name in enumerate(order):
        for j, k in enumerate(COLOR):
            pos = i + 0.22 * (1 - j)
            v = 100 * t.loc[k, name]
            ax.plot([0, v], [pos, pos], color=GRIDC, lw=1, zorder=1)
            ax.plot(v, pos, MARK[k], color=COLOR[k], ms=8, mec='white', mew=1.5, zorder=3,
                    label=k if i == 0 else None, clip_on=False)
            ax.text(v + 3, pos, f'{v:.0f}%', va='center', fontsize=8.5, color=INK)
    ax.set_title(title, loc='left', fontsize=11, color=INK)
    ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_yticks(range(len(order)), order); ax.tick_params(length=0)
    ax.set_xlabel('Fake votes held (%)')
    ax.spines[['top', 'right', 'left']].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(0.01, 1.08), ncol=3, frameon=False)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Attackers who copy people
#
# The simulated attackers are lazy: they vote fast from new accounts. This test lets them improve
# one step at a time, with nothing retrained. Each step keeps the ones before it.
#
# 1. As simulated.
# 2. Reading time drawn from the same distribution as genuine voters.
# 3. Account age drawn from genuine voters as well.
# 4. A different phone for every account.
#
# After step 4, only the shared network and the timing still differ from genuine voters.

# %%
STEPS = ['As simulated', '+ human reading time', '+ human account age', '+ one phone per account']

def improve(events, step, seed=9):
    ev, r = events.copy(), np.random.default_rng(seed)
    bad = ((ev.label == 1) & (ev.kind == 'free')).to_numpy()
    n = int(bad.sum())
    if step >= 1:
        ev.loc[bad, 'dwell_ms'] = r.lognormal(np.log(24000), 0.7, n)
    if step >= 2:                                   # one age per account, same mix as genuine voters
        first = ev[bad].groupby(['contest', 'account']).ts.transform('min')
        keys = pd.factorize(ev.loc[bad, 'account'])[0]
        k = keys.max() + 1
        age = np.where(r.random(k) < 0.55, r.exponential(240, k), r.lognormal(np.log(40 * 86400), 1.2, k))
        ev.loc[bad, 'account_created_ts'] = first.to_numpy() - age[keys]
    if step >= 3:
        ev.loc[bad, 'device'] = 'own_' + ev.loc[bad, 'account']
    return ev

ladder, stepped = {}, {}
for s, name in enumerate(STEPS):
    ev, F = with_features(improve(raw['test'], s))
    stepped[s] = (ev, F)
    who = ev.actor.to_numpy()
    ladder[name] = {k: np.mean([known[k](F)[who == a].mean() for a in ATTACKS]) for k in COLOR}
ladder = pd.DataFrame(ladder).T
ladder.style.format('{:.1%}')

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.6))
for k in COLOR:
    v = 100 * ladder[k].to_numpy()
    ax.plot(range(4), v, color=COLOR[k], lw=2, marker=MARK[k], ms=8, mec='white', mew=1.5, label=k, clip_on=False)
ax.set_xlim(-0.35, 3.35); ax.set_ylim(0, 105); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xticks(range(4), STEPS)
ax.grid(axis='y', color=GRIDC, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.set_ylabel('Fake votes held (%)'); ax.spines[['top', 'right', 'left']].set_visible(False)
ax.legend(loc='upper left', bbox_to_anchor=(0, 1.16), ncol=3, frameon=False)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Where the misses are
#
# The last step again, split by attack. The first table is for attacks seen in training. The
# second is the hardest case here: an attack type nobody prepared for, by attackers who copy people.

# %%
ev, F = stepped[3]
who = ev.actor.to_numpy()
last_known = pd.DataFrame({NAMES[a]: {k: f(F)[who == a].mean() for k, f in known.items() if k != 'Starting rules'}
                           for a in ATTACKS})
last_known.style.format('{:.1%}')

# %%
last_unknown = catch_unknown(ev, F)
last_unknown.style.format('{:.1%}')

# %% [markdown]
# Which columns carry the model at that point? Each column is shuffled among the test votes, and
# the table shows how many points of catch rate are lost.

# %%
r = np.random.default_rng(1)
base = np.mean([known['LightGBM'](F)[who == a].mean() for a in ATTACKS])
drop = {}
for c in features.FEATURES:
    G = F.copy(); G[c] = r.permutation(G[c].to_numpy())
    h = known['LightGBM'](G)
    drop[c] = 100 * (base - np.mean([h[who == a].mean() for a in ATTACKS]))
pd.Series(drop).sort_values(ascending=False).head(5).round(1).rename('points lost when shuffled').to_frame()

# %% [markdown]
# ## 7. The whole system, in votes
#
# A detector is only one part. The website also counts at most 40 free votes per network in 24
# hours, whatever the detector says. The rest wait for a person. This table adds that cap and
# counts what the sponsor would pay for, per contest.
#
# *Website* is the live decision: hold when any tuned rule fires, or when LightGBM flags the vote
# and the crowd does not look like one gathering. *First website* asked for two untuned rules or
# LightGBM. It was replaced after the first full run of this notebook showed that rules should lead.
# The replacement was chosen among four variants on three sets of practice contests, not on the
# test contests below.

# %%
CAP, DAY = 40, 86400

def cap(ev, h):
    """Hold everything beyond 40 counted free votes per network in 24 hours."""
    h, seen = h.copy(), {}
    for i, (c, s, t) in enumerate(zip(ev.contest, ev.subnet, ev.ts)):
        if h[i]:
            continue
        q = [x for x in seen.get((c, s), []) if x >= t - DAY]
        if len(q) >= CAP:
            h[i] = True
        else:
            q.append(t)
        seen[(c, s)] = q
    return h

def one_gathering(ev):
    """About one account per phone, and the network quiet until an hour ago."""
    ok, seen = np.zeros(len(ev), bool), {}
    for i, (c, s, t, a, d) in enumerate(zip(ev.contest, ev.subnet, ev.ts, ev.account, ev.device)):
        q = [x for x in seen.get((c, s), []) if x[0] >= t - DAY]
        accounts, phones = len({x[1] for x in q}), len({x[2] for x in q})
        ok[i] = accounts <= 1.25 * phones and (not q or q[0][0] >= t - 3600)
        q.append((t, a, d))
        seen[(c, s)] = q
    return ok

def crowd_aware(model, ev, F):
    """The model, minus votes it only flags because their network is one busy gathering."""
    alone = F.copy()
    alone['sub_events_10m'], alone['sub_accounts_24h'] = 0.0, 1.0
    return model(F) & ~(one_gathering(ev) & ~model(alone))

def first_website(ev, F, model=known['LightGBM']):
    return crowd_aware(model, ev, F) | (baseline.score(F) >= 2)

def website(ev, F, model=known['LightGBM'], limits=known['Tuned rules']):
    return crowd_aware(model, ev, F) | limits(F)

systems = {
    'No filter': lambda ev, F: np.zeros(len(ev), bool),
    'Cap only': lambda ev, F: cap(ev, np.zeros(len(ev), bool)),
    'Tuned rules + cap': lambda ev, F: cap(ev, known['Tuned rules'](F)),
    'LightGBM + cap': lambda ev, F: cap(ev, known['LightGBM'](F)),
    'Rules + LightGBM + cap': lambda ev, F: cap(ev, known['Rules + LightGBM'](F)),
    'First website + cap': lambda ev, F: cap(ev, first_website(ev, F)),
    'Website + cap': lambda ev, F: cap(ev, website(ev, F)),
}
rows = {}
for name, f in systems.items():
    row = {}
    for s in (0, 3):
        ev, F = stepped[s]
        h, bad = f(ev, F), ev.label.to_numpy() == 1
        tag = 'lazy attackers' if s == 0 else 'attackers who copy people'
        row[f'Fake votes paid for, {tag}'] = (~h & bad).sum() / CONTESTS['test']
        if s == 0:
            row['Genuine votes held'] = (h & ~bad).sum() / CONTESTS['test']
            row['Class votes held (%)'] = 100 * h[(ev.actor == 'human_burst').to_numpy()].mean()
    rows[name] = row
system = pd.DataFrame(rows).T
print(f'Average per contest: {(y["test"] == 0).sum() / CONTESTS["test"]:.0f} genuine and '
      f'{(y["test"] == 1).sum() / CONTESTS["test"]:.0f} fake free votes')
system.style.format('{:.1f}')

# %% [markdown]
# The same website logic when an attack type is missing from training and from the rule search,
# without the cap:

# %%
ev, F = stepped[0]
who = ev.actor.to_numpy()
site_unknown = pd.DataFrame({NAMES[a]: {
    'First website': first_website(ev, F, unprepared[a]['LightGBM'])[who == a].mean(),
    'Website': website(ev, F, unprepared[a]['LightGBM'], unprepared[a]['Tuned rules'])[who == a].mean(),
} for a in ATTACKS})
site_unknown['Worst case'] = site_unknown.min(axis=1)
site_unknown.style.format('{:.1%}')

# %% [markdown]
# ## 8. Verdict against the pass lines

# %%
def verdict(k):
    d, lo, hi = gain[k]
    w, w0 = unknown.loc[k, 'Worst case'], unknown.loc['Tuned rules', 'Worst case']
    g, c = result.loc[k, 'All genuine votes'], result.loc[k, 'Class voting together']
    checks = [('1. Known attacks', d >= 0.05 and lo > 0, f'{100*d:+.1f} points ({100*lo:+.1f} to {100*hi:+.1f}), needs +5'),
              ('2. Unknown attacks', w >= w0, f'worst case {w:.1%}, tuned rules {w0:.1%}'),
              ('3. Genuine voters', g <= 0.02 and c <= 0.05, f'{g:.1%} held overall, {c:.1%} in a class')]
    print(k)
    for name, ok, detail in checks:
        print('  ', 'PASS' if ok else 'FAIL', '|', name, '|', detail)
    print('   =>', 'passes all three' if all(ok for _, ok, _ in checks) else 'does not pass', '\n')

verdict('LightGBM')
verdict('Rules + LightGBM')
print(f"Most that line 1 could show: {100 * (1 - avg['Tuned rules']):+.1f} points, because tuned rules already hold {avg['Tuned rules']:.1%}.")
print(f'Whole notebook: {time.time() - STARTED:.0f} s')

# %% [markdown]
# ## 9. What this means for the product
#
# **Rules first.** Limits can be explained to a voter, and they still work on an attack type
# nobody planned for. The model alone does not. The website now works this way: any one limit
# holds a vote, and the model adds to that. Against an attack type nobody prepared for, its worst
# case rose from 68% to 88%. It holds about 19 genuine votes per contest for review, up from 14.
#
# **What the model adds.** Against the simulated attackers as written, tuned rules plus the cap
# let about 95 fake votes per contest through. That is roughly RM 47 of sponsor money at our demo
# rate of RM 0.50 a vote. With the model it is close to zero, at the price of holding about 5 more
# genuine votes for review. It also helps against a known click farm that starts copying people.
#
# **What nothing here stops.** A script with human timing, human account ages and a new
# connection for every vote passes every method. Catching it needs something outside the vote log,
# such as verifying an email address or phone number.
#
# ### Limits of this evidence
#
# - Genuine voters are simulated too. The 1% of genuine votes held is a property of the simulator.
# - One column alone reaches an AUC of 0.91, so the basic attacks are easy. The 100% results
#   should be read that way.
# - The advantage of the model against attackers who copy people is unstable. LightGBM held 53% on
#   the practice contests and 31% on the test contests. Much of it comes from how busy the network
#   is, so it depends on how the simulated farms share networks.
# - Pass line 1 asked for 5 points, but tuned rules left room for only 4.1. The line was set
#   before we knew that, and it stays.
# - The website gives every browser its own device id. A limit on accounts per device therefore
#   cannot catch a real visitor who clears cookies. Live, the last step of section 6 is the
#   realistic case, not the first.
# - The 95% intervals cover luck between simulated contests. They do not cover the simulator being
#   wrong.
#
# **Next:** collect votes from real people in a small sandbox contest and repeat this notebook with
# them as the genuine half.
