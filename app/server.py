"""PawVote Guard demo server: one contest, free daily vote, sandbox vote packs, live abuse
filter, review queue. Single process, SQLite, model scored in-process.

Run:  uv run python -m app.server --port 8791
Start it this way, not with a bare `uvicorn` command: uvicorn trusts X-Forwarded-For from local
clients by default, which lets anyone on the machine invent a new network for every vote.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import io
import ipaddress
import json
import os
import pathlib
import re
import secrets
import sqlite3
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from types import SimpleNamespace

# Votes are scored one at a time. With more threads LightGBM spends about ten times the processor time
# on the same answer, and a small rented machine has one slow core. Must be set before the import.
os.environ.setdefault('OMP_NUM_THREADS', '1')

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guard import baseline, features  # noqa: E402
from sim import simulate as sim  # noqa: E402

DAY = 86400
DURATION = 7 * DAY
MATCH_PER_FREE_VOTE = 0.50   # RM, paid by the sponsor for each counted free vote (demo value)
PRICE_PER_VOTE = 1.00        # RM per vote inside a pack (demo value)
PACKS = (5, 10, 20, 50)
# Card fee assumed for the "reaches the shelter" figure: Stripe Malaysia, reported not verified.
CARD_FEE_RATE, CARD_FEE_FIXED = 0.03, 1.00
# Free votes one network may have counted in 24 h. Cookies are free to throw away, so this cap,
# not the visitor id, is what bounds a flood from one connection. The rest wait for review.
# 40 is about one school class. Raised from 20 on 2026-12-22, because 20 held a third of a real class.
NETWORK_FREE_CAP = 40
# A network with more accounts per device than this is not read as a crowd of separate people.
ACCOUNTS_PER_DEVICE = 1.25
# An IPv6 /48 holds 256 of the /56 networks the limits are counted on, and one person can rent a whole
# /48. So the block as a whole gets this many times one network's limit, not 256 times.
BLOCK_FACTOR = 5
GATHERING = 3600   # seconds; votes spread wider than this are not one gathering
# Bought votes move the ranking (owner's decision, 2026-12-22), so they are limited. The network
# limit backs up the personal one, because a new cookie makes a new person. Checked before the
# card is charged: nobody pays for votes that will not be accepted.
PERSON_PAID_CAP = 50     # per person, whole contest
NETWORK_PAID_CAP = 100   # per network, 24 h
CAP_REASON = 'More free votes from one network than we count without a check'
TEST_CARD_OK = '4242424242424242'
TEST_CARD_DECLINE = '4000000000000002'
DB_PATH = pathlib.Path(os.environ.get('PAWVOTE_DB', ROOT / 'data' / 'app.db'))

PHOTO_DIR = DB_PATH.parent / 'photos'

# Entering a pet. A new photo is seen only by its owner and the review desk until it is approved.
MAX_BODY = 3_500_000        # bytes; the page shrinks a photo to well under this before sending
MAX_PIXELS = 4_000_000      # refused before decoding; the page never sends more than 1600 x 1600
MIN_SIDE = 400
NETWORK_ENTRY_CAP = 10      # entries per network, 24 h
PENDING_CAP = 200           # photos waiting at once; bounds the disk an attacker can fill

# The bill. A host that has no spending limit gets one here: when the month's traffic, both ways, reaches
# PAWVOTE_MONTHLY_GB the server records that and exits with code 0, and fly.toml leaves it stopped. Unset
# means no limit. One network may use only a part of it per day, so one person cannot close the site.
MONTHLY_BYTES = float(os.environ.get('PAWVOTE_MONTHLY_GB') or 0) * 1e9
NETWORK_DAILY_BYTES = 300e6    # about 160 visits that load every photo
REQUEST_OVERHEAD = 5000        # bytes added per request for encryption and headers we do not see

# pending -> approved or rejected; approved -> removed by staff; pending or approved -> withdrawn by
# the owner. Only the first two have a photo.
LIVE = ('pending', 'approved')

# Staff sign-in for the review desk. There is no default password: until one is set with
# --set-password the desk stays shut.
STAFF_HOURS = 8
PASSWORD_MIN = 12
LOGIN_TRIES, LOGIN_WINDOW = 5, 900   # attempts per network, seconds

SHELTERS = ['Lorong Kucing Rescue', 'Paws of Ipoh', 'Rumah Bulu', 'Second Chance Shelter']

# Sample entries. Owners, names, ages, stories and shelters are invented. The photographs are CC0
# or public domain (sources in docs/photo-candidates.json and at the foot of the front page).
# id, name, about, shelter the owner chose, owner, story, what the photo shows
ENTRIES = [
    ('mochi', 'Mochi', 'Cat, 2 years', 'Lorong Kucing Rescue', 'Aina',
     'Mochi got a cat tree for her birthday and moved into the box it came in. She has not looked at the tree since.',
     'A white, black and orange cat sitting in a cardboard box'),
    ('bintang', 'Bintang', 'Dog, 5 years', 'Second Chance Shelter', 'Raj',
     'Bintang rests his chin on the good rug and watches the door. He gets up when everyone is home.',
     'A tan and white dog resting its chin on an orange rug'),
    ('kopi', 'Kopi', 'Cat, 8 months', 'Lorong Kucing Rescue', 'Mei Ling',
     'Kopi folds his paws and waits until somebody sits down. Then he takes the lap.',
     'A young brown tabby cat with its front paws folded'),
    ('tiger', 'Tiger', 'Cat, 4 years', 'Paws of Ipoh', 'Farid',
     'Tiger stares at every visitor until they look away. Then he walks them to the gate.',
     'A tabby and white cat with yellow-green eyes, close up'),
    ('luna', 'Luna', 'Dog, 5 months', 'Second Chance Shelter', 'Siti',
     'Luna has dug up the garden twice and left the flowers standing. She sits with them when she is tired.',
     'A black and tan puppy sitting among yellow wildflowers'),
    ('oyen', 'Oyen', 'Cat, 3 years', 'Rumah Bulu', 'Hakim',
     'Oyen waits on the front step at six every evening. The neighbours set their clocks by him.',
     'An orange tabby cat crouching on concrete'),
    ('max', 'Max', 'Dog, 7 years', 'Paws of Ipoh', 'Daniel',
     'Max barks at the postman and nobody else. After dinner he wants one slow walk, always down the same street.',
     'A black dog with a white blaze and upright ears'),
    ('putih', 'Putih', 'Cat, 6 years', 'Rumah Bulu', 'Nurul',
     'Putih rings the bell on her collar at six every morning. It means breakfast.',
     'A white cat with a few patches, wearing a collar with a bell'),
    ('coco', 'Coco', 'Dog, 5 months', 'Second Chance Shelter', 'Priya',
     'Coco sits before anyone asks her to. She learned it in a day and now does it for strangers.',
     'A light brown puppy in a blue collar, sitting with its mouth open'),
    ('comel', 'Comel', 'Cat, 1 year', 'Lorong Kucing Rescue', 'Wei Jie',
     'Comel was the smallest of five and always ate last. She now weighs more than any of her brothers.',
     'A tabby and white cat with blue eyes'),
    ('lucky', 'Lucky', 'Dog, 9 years', 'Paws of Ipoh', 'Azlan',
     'Lucky has a good bed and sleeps next to it. One ear stays up the whole time.',
     'A black and tan dog dozing on the ground with one ear raised'),
    ('manja', 'Manja', 'Cat, 5 years', 'Rumah Bulu', 'Grace',
     "Manja will only nap on somebody else's blanket. No amount of laundry has changed her mind.",
     'A tortoiseshell and tabby cat lying on blankets'),
]
SAMPLES = {e[0]: dict(id=e[0], name=e[1], about=e[2], shelter=e[3], owner=e[4], story=e[5], photo_alt=e[6],
                      photo=f'photos/{e[0]}.jpg', thumb=f'photos/{e[0]}-s.jpg', sample=True) for e in ENTRIES}
ENTRY_IDS = [e[0] for e in ENTRIES]

REASON_TEXT = {
    'dev_accounts_24h': 'Many accounts voting from one device',
    'dev_events_10m': 'Rapid repeat votes from one device',
    'dev_events_24h': 'Rapid repeat votes from one device',
    'dev_gap_cv': 'Votes arriving at machine-regular intervals',
    'sub_accounts_24h': 'Many new accounts on one network',
    'sub_events_10m': 'Many new accounts on one network',
    'log_dwell': 'Voted within moments of opening the page',
    'log_account_age': 'Account created seconds before voting',
    'card_fail_rate_24h': 'Repeated card declines',
    'card_n_24h': 'Repeated card declines',
    'dev_cards_24h': 'Many different cards from one device',
    'pay_failed': 'Repeated card declines',
    'acct_return_rate': 'Return pattern too regular to be a person',
}

COLS = ['ts', 'entry', 'account', 'device', 'subnet', 'card', 'kind', 'pack', 'pay_failed',
        'account_created_ts', 'dwell_ms']

booster = lgb.Booster(model_file=str(ROOT / 'guard' / 'model.txt'))
META = json.loads((ROOT / 'guard' / 'model.json').read_text(encoding='utf-8'))
THRESHOLD = META['threshold']


SCHEMA = '''
create table if not exists meta (k text primary key, v text);
create table if not exists votes (
    id integer primary key, ts real, wall real, entry text, account text, device text,
    subnet text, card text, kind text, pack integer, pay_failed integer,
    account_created_ts real, dwell_ms real, score real, status text,
    reasons text, source text);
create index if not exists votes_ts on votes (ts);
create table if not exists entries (
    id text primary key, account text, subnet text, wall real, name text, species text,
    age text, owner text, shelter text, story text, status text);
'''


def areas(subnet: str, limit: int) -> list[tuple[str, int]]:
    """The places a per-network limit is checked, as (pattern for `glob`, limit there): the network
    itself and, for IPv6, the /48 block around it."""
    block = re.match(r'net6_[0-9a-f]+_', subnet)
    return [(subnet, limit)] + ([(block[0] + '*', limit * BLOCK_FACTOR)] if block else [])


@contextmanager
def turn(line: threading.BoundedSemaphore, door):
    """Slow work, one at a time, with a short line outside. Requests share a fixed pool of threads, so
    an endless line here would leave none for votes. Whoever finds the line full is told to come back."""
    if not line.acquire(blocking=False):
        raise HTTPException(503, 'Too many people are doing this right now. Try again in a moment.')
    try:
        with door:
            yield
    finally:
        line.release()


class Contest:
    """One count: its votes, the rolling state the features need, and a lock. The real contest is
    one of these. So is each visitor's practice count on the rig page, which is why nothing done
    there can reach the real one. Callers hold the lock."""

    def __init__(self, con: sqlite3.Connection):
        con.row_factory = sqlite3.Row
        self.con, self.lock = con, threading.Lock()
        self.state = features.FeatureState(DURATION)
        self.rolls = False   # the public demo starts a new round when its week runs out
        con.executescript(SCHEMA)

    def now_t(self) -> float:
        """Seconds since the contest started. A practice copy is clamped so it stays usable; the
        public demo starts over instead, because a stopped clock would also stop the daily vote."""
        start = float(self.con.execute("select v from meta where k='start'").fetchone()[0])
        if self.rolls and time.time() - start >= DURATION:
            new_round()
            start = float(self.con.execute("select v from meta where k='start'").fetchone()[0])
        return min(time.time() - start, DURATION - 60)

    def crowd_only(self, f: np.ndarray, ev: dict) -> bool:
        """True when the model would pass this free vote if the voter's network were empty, and the
        network looks like one gathering: a phone each, everybody inside the last hour. A class voting
        together looks like that. Being in a crowd is the network cap's business, so on its own it is
        not a reason to hold a vote. A click farm runs several accounts per phone, or works all day and
        comes back, so it does not get this benefit of the doubt."""
        if ev['kind'] == 'paid':
            return False
        accounts, devices, first = self.con.execute(
            'select count(distinct account), count(distinct device), min(ts) from votes'
            ' where subnet=? and ts>=?', (ev['subnet'], ev['ts'] - DAY)).fetchone()
        if accounts > devices * ACCOUNTS_PER_DEVICE or (first or ev['ts']) < ev['ts'] - GATHERING:
            return False
        alone = f.copy()
        alone[features.COL['sub_events_10m']] = 0
        alone[features.COL['sub_accounts_24h']] = 1
        return float(booster.predict(alone.reshape(1, -1))[0]) <= THRESHOLD

    def decide(self, f: np.ndarray, ev: dict) -> tuple[float, str, list[str]]:
        """Score one event. Any one tuned rule holds a free vote. The model comes second and catches
        what the rules miss; it is not trusted alone, because it misses attack styles it has not seen."""
        X = f.reshape(1, -1)
        contrib = booster.predict(X, pred_contrib=True)[0][:-1]
        raw = float(booster.predict(X)[0])
        row = pd.DataFrame(X, columns=features.FEATURES)
        fired = [name for name, v in baseline.flags(row, baseline.TUNED).iloc[0].items() if v]
        flagged = bool(fired) or (raw > THRESHOLD and not self.crowd_only(f, ev))
        reasons = list(fired)
        if flagged and raw > THRESHOLD:
            for i in np.argsort(contrib)[::-1][:4]:
                text = REASON_TEXT.get(features.FEATURES[i])
                if contrib[i] > 0 and text and text not in reasons:
                    reasons.append(text)
        if flagged and not reasons:
            reasons = ['Unusual voting pattern']
        if ev['pay_failed']:
            return raw, 'declined', reasons
        return raw, ('frozen' if flagged else 'counted'), reasons[:2]

    def network_full(self, subnet: str, t: float) -> bool:
        q = ("select count(*) from votes where subnet glob ? and kind='free' and ts>=?"
             " and status in ('counted','released')")
        return any(self.con.execute(q, (where, t - DAY)).fetchone()[0] >= cap
                   for where, cap in areas(subnet, NETWORK_FREE_CAP))

    def paid_left(self, account: str, subnet: str, t: float) -> tuple[int, int]:
        """Votes this person, and this network, may still buy. Held packs use up the limit; declined
        and rejected ones do not."""
        q = ("select coalesce(sum(pack), 0) from votes where kind='paid'"
             " and status in ('counted','released','frozen') and ")
        person = self.con.execute(q + 'account=?', (account,)).fetchone()[0]
        net = min(cap - self.con.execute(q + 'subnet glob ? and ts>=?', (where, t - DAY)).fetchone()[0]
                  for where, cap in areas(subnet, NETWORK_PAID_CAP))
        return max(PERSON_PAID_CAP - person, 0), max(net, 0)

    def card_testing(self, device: str, subnet: str, t: float) -> bool:
        """A run of declines just before a success. The network test catches a tester who changes
        identity; it also asks for declines to be the majority, so a busy office is left alone."""
        q = "select coalesce(sum(pay_failed), 0), count(*) from votes where kind='paid' and ts>=? and "
        mine = self.con.execute(q + 'device=?', (t - DAY, device)).fetchone()[0]
        bad, tries = self.con.execute(q + 'subnet=?', (t - DAY, subnet)).fetchone()
        return mine >= 3 or (bad >= 5 and bad * 2 >= tries)

    def record(self, ev: dict, source: str) -> dict:
        """Score an event against everything before it, then store it. Caller holds the lock."""
        f = self.state.observe(SimpleNamespace(**ev))
        score, status, reasons = self.decide(f, ev)
        if ev['kind'] == 'paid' and not ev['pay_failed']:
            # Paid and within the limit counts at once (owner's decision, 2026-12-22): the model does
            # not get to hold votes somebody has paid for. The score is still stored.
            held = self.card_testing(ev['device'], ev['subnet'], ev['ts'])
            status, reasons = ('frozen', ['Repeated card declines']) if held else ('counted', [])
        if status == 'counted' and ev['kind'] == 'free' and self.network_full(ev['subnet'], ev['ts']):
            status, reasons = 'frozen', [CAP_REASON]
        cur = self.con.execute(
            'insert into votes (ts, wall, entry, account, device, subnet, card, kind, pack, pay_failed,'
            ' account_created_ts, dwell_ms, score, status, reasons, source)'
            ' values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (ev['ts'], time.time(), ev['entry'], ev['account'], ev['device'], ev['subnet'], ev['card'],
             ev['kind'], ev['pack'], ev['pay_failed'], ev['account_created_ts'], ev['dwell_ms'],
             score, status, json.dumps(reasons), source))
        return dict(id=cur.lastrowid, status=status, reasons=reasons, score=score)

    def replay(self) -> None:
        """Rebuild the rolling state from stored votes in time order."""
        self.state = features.FeatureState(DURATION)
        for r in self.con.execute(f'select {",".join(COLS)} from votes order by ts, id'):
            ev = dict(r)
            ev['dwell_ms'] = ev['dwell_ms'] or 0.0  # rows damaged by the old NaN bug
            self.state.observe(SimpleNamespace(**ev))

    def inject(self, rows: list[tuple], source: str, end_at: float) -> dict:
        """Store simulated events so the last one lands at `end_at`, scoring each in order."""
        df = pd.DataFrame(rows, columns=sim.COLS).sort_values('ts')
        shift = end_at - df.ts.max()
        out = dict(counted=0, frozen=0, declined=0)
        for r in df.itertuples(index=False):
            ev = dict(ts=r.ts + shift, entry=r.entry, account=r.account, device=r.device, subnet=r.subnet,
                      card=r.card, kind=r.kind, pack=int(r.pack), pay_failed=int(r.pay_failed),
                      account_created_ts=r.account_created_ts + shift, dwell_ms=r.dwell_ms)
            out[self.record(ev, source)['status']] += 1
        return out


DB_PATH.parent.mkdir(parents=True, exist_ok=True)
real = Contest(sqlite3.connect(DB_PATH, check_same_thread=False))
con, lock = real.con, real.lock


def new_round() -> None:
    """The demo week is over: start the next one. Votes, owners' pets and their photos all go, so
    nothing a visitor uploaded outlives its round. Visitors and the staff password stay. Caller holds the lock."""
    for r in con.execute('select id from entries').fetchall():
        drop_photo(r['id'])
    con.executescript("delete from votes; delete from entries; delete from meta where k='start';")
    real.state = features.FeatureState(DURATION)
    seed()


def init() -> None:
    con.execute("insert or ignore into meta values ('secret', ?)", (secrets.token_hex(32),))
    con.commit()
    real.rolls = True
    if con.execute("select 1 from meta where k='start'").fetchone():
        real.replay()
        return
    seed()


def seed() -> None:
    # A new demo contest opens on its sixth day, seeded with simulated genuine votes so the
    # filter has a normal background to compare against. Seed rows are marked source='seed'.
    con.execute("insert into meta values ('start', ?)", (str(time.time() - 5.2 * DAY),))
    rng = np.random.default_rng(2027)
    rows: list[tuple] = []
    sim.humans(rng, 0, sim.Ids('s'), np.array(ENTRY_IDS), rows)
    t = real.now_t()
    rows = [r for r in rows if r[0] < t]
    real.inject(rows, 'seed', max(r[0] for r in rows))
    con.commit()


with lock:
    init()
    SECRET = con.execute("select v from meta where k='secret'").fetchone()[0].encode()

app = FastAPI(title='PawVote Guard')


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError):
    # The default handler echoes the input back, and echoing NaN is itself a server error.
    return JSONResponse({'detail': 'That request was not understood. Reload the page and try again.'}, 422)


def sign(vid: str, wall: float) -> str:
    body = f'{vid}.{wall:.3f}'
    return body + '.' + hmac.new(SECRET, body.encode(), hashlib.sha256).hexdigest()


def unsign(cookie: str | None) -> tuple[str, float] | None:
    body, _, mac = (cookie or '').rpartition('.')
    good = hmac.new(SECRET, body.encode('utf-8', 'replace'), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(good.encode(), mac.encode('utf-8', 'replace')):
        return None
    vid, _, wall = body.partition('.')
    return vid, float(wall)


def network(host: str) -> str:
    """One household or office, roughly: /24 for IPv4, /56 for IPv6 (one IPv6 home holds
    2**64 addresses or more, so single addresses mean nothing)."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return 'net_unknown'
    ip = getattr(ip, 'ipv4_mapped', None) or ip
    def part(bits: int) -> str:
        return hashlib.sha256(str(ipaddress.ip_network((ip, bits), strict=False)).encode()).hexdigest()[:12]
    return f'net_{part(24)}' if ip.version == 4 else f'net6_{part(48)}_{part(56)}'   # see areas()


# Behind a platform proxy that puts the visitor's address in a header of its own and overwrites
# whatever the visitor sent (Fly-Client-IP on Fly.io), name that header here. Never set it
# anywhere the server can be reached directly: the header would then be the visitor's to choose.
IP_HEADER = os.environ.get('PAWVOTE_IP_HEADER', '')


def client_network(request: Request) -> str:
    if IP_HEADER:
        return network(request.headers.get(IP_HEADER, ''))
    return network(request.client.host if request.client else '')


def visitor(request: Request) -> tuple[str, float, float] | None:
    """(visitor id, first seen, page opened), all issued and signed by this server."""
    who, page = unsign(request.cookies.get('pv_id')), unsign(request.cookies.get('pv_open'))
    if not who or not page or who[0] != page[0]:
        return None
    return who[0], who[1], page[1]


def visitor_event(request: Request, t: float) -> dict:
    """The part of an event that says who voted. Nothing here is taken from the client's word."""
    v = visitor(request)
    if v is None:
        raise HTTPException(400, 'We could not recognise this visit. Allow cookies, reload the page and try again.')
    vid, first_seen, opened = v
    wall = time.time()
    return dict(ts=t, account=vid, device='dev_' + vid,
                subnet=client_network(request),
                account_created_ts=t - (wall - first_seen), dwell_ms=max(wall - opened, 0.0) * 1000)


def used_free_today(account: str, t: float) -> bool:
    day0 = (t // DAY) * DAY
    return con.execute("select 1 from votes where account=? and kind='free' and ts>=? and ts<?",
                       (account, day0, day0 + DAY)).fetchone() is not None


def password_hash(password: str, salt: bytes) -> str:
    return salt.hex() + ':' + hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()


def staff_password() -> str | None:
    """The stored hash. Read every time, so a new password works without a restart."""
    with lock:
        row = con.execute("select v from meta where k='staff'").fetchone()
    return row and row[0]


def set_password(password: str) -> None:
    if len(password) < PASSWORD_MIN:
        raise ValueError(f'The password needs at least {PASSWORD_MIN} characters.')
    with lock:
        con.execute("insert or replace into meta values ('staff', ?)",
                    (password_hash(password, secrets.token_bytes(16)),))
        con.commit()


# Kept in memory: a restart signs everybody out. Only a hash of each token is held.
sessions: dict[str, tuple[float, str]] = {}      # token hash -> (expires, password hash it was opened with)
login_tries: dict[str, list[float]] = {}         # network -> recent attempts
login_lock = threading.Lock()


def token_key(request: Request) -> str:
    return hashlib.sha256(request.cookies.get('pv_staff', '').encode('utf-8', 'replace')).hexdigest()


def is_staff(request: Request) -> bool:
    if not request.cookies.get('pv_staff'):
        return False
    with login_lock:
        expires, opened_with = sessions.get(token_key(request), (0.0, ''))
    return time.time() < expires and opened_with == staff_password()


def staff(request: Request) -> None:
    if not is_staff(request):
        raise HTTPException(401, 'Sign in to use the review desk.')


class LoginIn(BaseModel):
    password: str


class VoteIn(BaseModel):
    entry: str


class CheckoutIn(VoteIn):
    pack: int
    card_number: str


class DemoIn(BaseModel):
    kind: str
    entry: str


class ReviewIn(BaseModel):
    action: str


def drop_photo(eid: str) -> None:
    """Nothing serves the photo once its entry has left, so a file that cannot be deleted right now
    (Windows, while somebody is loading it) is left for the next start to clear."""
    for suffix in ('', '-s'):
        try:
            (PHOTO_DIR / f'{eid}{suffix}.jpg').unlink(missing_ok=True)
        except OSError:
            pass


with lock:   # only entries this database says have left; any other file is not ours to delete
    for gone in con.execute("select id from entries where status not in ('pending','approved')").fetchall():
        drop_photo(gone['id'])


def leave(eid: str, status: str) -> None:
    """Take an entry out for good. What the owner wrote goes with the photo. Counted votes stay on
    the books, because the money is already the shelter's; votes still held are closed uncounted.
    Caller holds the lock and has checked that the entry may leave."""
    con.execute("update entries set status=?, owner='', story='' where id=?", (status, eid))
    con.execute("update votes set status='rejected' where entry=? and status='frozen'", (eid,))
    con.commit()
    drop_photo(eid)


def card(r: sqlite3.Row) -> dict:
    """An owner's entry in the same shape as a sample one."""
    return dict(id=r['id'], name=r['name'], about=f"{r['species']}, {r['age']}", shelter=r['shelter'],
                owner=r['owner'], story=r['story'], photo_alt=f"{r['name']}, {r['owner']}'s {r['species'].lower()}",
                photo=f"photos/u/{r['id']}.jpg", thumb=f"photos/u/{r['id']}-s.jpg", sample=False)


def running() -> dict[str, dict]:
    """Every entry people may vote for: the samples and the approved ones."""
    return SAMPLES | {r['id']: card(r) for r in
                      con.execute("select * from entries where status='approved' order by wall")}


def check_entry(entry: str) -> None:
    if entry not in running():
        raise HTTPException(404, 'That entry is not in this contest.')


def standings(c: Contest, entries: dict[str, dict]) -> dict:
    """The count as a page shows it. Caller holds the contest's lock."""
    tally = {e: dict(votes=0, frozen=0) for e in entries}
    # Entries that have left are off the ranking, but what they raised still belongs to their shelter.
    shelter = {r['id']: r['shelter'] for r in c.con.execute('select id, shelter from entries')}
    shelter |= {k: e['shelter'] for k, e in entries.items()}
    by_shelter = dict.fromkeys(SHELTERS, 0.0)
    match = packs = frozen = 0
    for r in c.con.execute("select entry, kind, status, sum(pack) n from votes where status in"
                           " ('counted','released','frozen') group by entry, kind, status"):
        if r['entry'] not in shelter:
            continue            # should not happen; one stray vote must not take the page down
        row = tally.get(r['entry'], {'votes': 0, 'frozen': 0})
        if r['status'] == 'frozen':
            row['frozen'] += r['n']
            frozen += r['n']
            continue
        row['votes'] += r['n']
        rm = r['n'] * (MATCH_PER_FREE_VOTE if r['kind'] == 'free' else PRICE_PER_VOTE)
        by_shelter[shelter[r['entry']]] += rm
        match, packs = (match + rm, packs) if r['kind'] == 'free' else (match, packs + rm)
    why: dict[str, int] = {}
    for r in c.con.execute("select reasons, pack from votes where status='frozen'"):
        for text in json.loads(r['reasons'])[:1]:
            why[text] = why.get(text, 0) + r['pack']
    return dict(
        held_reasons=sorted(why.items(), key=lambda kv: -kv[1])[:5],
        entries=sorted([dict(e, **tally[k]) for k, e in entries.items()], key=lambda x: -x['votes']),
        totals=dict(votes=sum(x['votes'] for x in tally.values()), frozen=frozen,
                    raised_match=round(match, 2), raised_packs=round(packs, 2),
                    by_shelter=sorted(((k, round(v, 2)) for k, v in by_shelter.items()), key=lambda kv: -kv[1])))


@app.get('/api/state')
def get_state(request: Request):
    with lock:
        t = real.now_t()
        me = None
        if known := visitor(request):
            me = dict(free_vote_used=used_free_today(known[0], t),
                      paid_left=min(real.paid_left(known[0], client_network(request), t)), entry=None)
            if mine := con.execute('select * from entries where account=? order by wall desc limit 1',
                                   (known[0],)).fetchone():
                if mine['status'] != 'withdrawn':
                    me['entry'] = dict(card(mine), status=mine['status'])
        return dict(
            standings(real, running()),
            contest=dict(title='The Year-End Rescue Portrait Contest', ends_in_s=round(DURATION - t),
                         day=int(t // DAY) + 1, days=7),
            shelters=SHELTERS,
            pricing=dict(match_per_free_vote=MATCH_PER_FREE_VOTE, price_per_vote=PRICE_PER_VOTE, packs=PACKS,
                         person_cap=PERSON_PAID_CAP, fee_rate=CARD_FEE_RATE, fee_fixed=CARD_FEE_FIXED),
            me=me, model=dict(trained_on=META['trained_on'], target_fpr=META['target_fpr']))


@app.post('/api/vote')
def vote(v: VoteIn, request: Request):
    with lock:
        t = real.now_t()        # first: this can start a new round, which deletes entries
        check_entry(v.entry)
        who = visitor_event(request, t)
        if used_free_today(who['account'], t):
            raise HTTPException(409, 'You have used today\'s free vote. It renews tomorrow, or you can add a vote pack.')
        res = real.record(dict(who, entry=v.entry, card=None, kind='free', pack=1, pay_failed=0), 'visitor')
        con.commit()
        return res


@app.post('/api/checkout')
def checkout(v: CheckoutIn, request: Request):
    if v.pack not in PACKS:
        raise HTTPException(400, 'Choose a pack of 5, 10, 20 or 50 votes.')
    digits = ''.join(ch for ch in v.card_number if ch.isdigit())
    if digits not in (TEST_CARD_OK, TEST_CARD_DECLINE):
        raise HTTPException(400, 'Sandbox only: use test card 4242 4242 4242 4242. Real cards are never accepted here.')
    with lock:
        t = real.now_t()        # first: this can start a new round, which deletes entries
        check_entry(v.entry)
        who = visitor_event(request, t)
        person, net = real.paid_left(who['account'], who['subnet'], t)
        if v.pack > person:
            raise HTTPException(409, f'Each person can buy up to {PERSON_PAID_CAP} votes in this contest, and you have '
                                     f'{person} left. Nothing was charged.')
        if v.pack > net:
            raise HTTPException(409, f'Your network can buy {net} more votes today. Nothing was charged.')
        res = real.record(dict(who, entry=v.entry,
                          card='card_' + hashlib.sha256(digits.encode()).hexdigest()[:12], kind='paid',
                          pack=v.pack, pay_failed=int(digits == TEST_CARD_DECLINE)), 'visitor')
        con.commit()
        return {**res, 'amount': round(v.pack * PRICE_PER_VOTE, 2)}


class EntryIn(BaseModel):
    name: str
    owner: str
    species: str
    age: int
    age_unit: str
    shelter: str
    story: str
    photo: str        # base64
    focus: float      # 0 keeps the top or left of the photo when it is cropped, 1 the bottom or right
    mine: bool


def clean(text: str, low: int, high: int, what: str) -> str:
    text = ' '.join(''.join(c if c.isprintable() else ' ' for c in text).split())
    if not low <= len(text) <= high:
        raise HTTPException(400, f'{what} needs {low} to {high} characters.')
    return text


def read_photo(b64: str) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(base64.b64decode(b64, validate=True)), formats=['JPEG', 'PNG', 'WEBP'])
        if im.width * im.height > MAX_PIXELS:
            raise HTTPException(400, 'That photo is too large. Choose a smaller one.')
        if min(im.size) < MIN_SIDE:
            raise HTTPException(400, f'That photo is too small. Each side needs at least {MIN_SIDE} pixels.')
        im = ImageOps.exif_transpose(im).convert('RGB')
    except (binascii.Error, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, 'That file could not be read as a photo. Use a JPG, PNG or WebP.') from None
    return im


photo_line, photo_door = threading.BoundedSemaphore(5), threading.Lock()   # one photo in memory at a time


def save_photo(im: Image.Image, eid: str, focus: float) -> None:
    """Redraw the photo at the two sizes the page uses. Only pixels are written, so location and
    camera data, or anything else hidden in the file, is gone."""
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, size in (('', (1200, 800)), ('-s', (320, 320))):
        out = Image.new('RGB', size)
        out.paste(ImageOps.fit(im, size, Image.Resampling.LANCZOS, centering=(focus, focus)))
        out.save(PHOTO_DIR / f'{eid}{suffix}.jpg', quality=80, optimize=True)


@app.middleware('http')
async def limit_body(request: Request, call_next):
    if request.method == 'POST':
        size = request.headers.get('content-length', '')
        if not size.isdigit():
            return JSONResponse({'detail': 'That request was not understood.'}, 411)
        if int(size) > MAX_BODY:
            return JSONResponse({'detail': 'That photo is too large. Choose a smaller one.'}, 413)
    return await call_next(request)


class Meter:
    """Outermost layer: counts the bytes of every request and answer. The numbers are changed only here,
    on the event loop; keep_count() stores them."""
    month, used = '', 0.0
    day, networks = 0, {}      # today, and bytes per network today
    full = threading.Event()

    def __init__(self, app):
        self.app = app

    @classmethod
    def add(cls, net: str, n: int) -> None:
        month, day = time.strftime('%Y-%m', time.gmtime()), int(time.time() // DAY)
        if month != cls.month:
            cls.month, cls.used = month, 0.0
        if day != cls.day:
            cls.day, cls.networks = day, {}
        cls.used += n
        cls.networks[net] = cls.networks.get(net, 0) + n
        if cls.used >= MONTHLY_BYTES:
            cls.full.set()

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not MONTHLY_BYTES:
            return await self.app(scope, receive, send)
        net = areas(client_network(Request(scope)), 1)[-1][0]   # for IPv6, the whole /48
        self.add(net, REQUEST_OVERHEAD)

        async def counted_receive():
            message = await receive()
            self.add(net, len(message.get('body', b'')))
            return message

        async def counted_send(message):
            self.add(net, len(message.get('body', b'')))
            await send(message)

        if self.networks[net] > NETWORK_DAILY_BYTES:
            busy = JSONResponse({'detail': 'Your network has loaded a lot from this site today. Try again tomorrow.'}, 429)
            return await busy(scope, receive, counted_send)
        await self.app(scope, counted_receive, counted_send)


app.add_middleware(Meter)      # added last, so it sees everything


def load_count() -> bool:
    """Pick up this month's traffic. False if it is already used up."""
    with lock:
        row = con.execute("select v from meta where k='traffic'").fetchone()
    month, _, used = (row[0] if row else ' 0').partition(' ')
    if month == time.strftime('%Y-%m', time.gmtime()):
        Meter.month, Meter.used = month, float(used)
    return Meter.used < MONTHLY_BYTES


def keep_count() -> None:
    """Store the count every few seconds, and close the site when the month's traffic is used up."""
    while True:
        full = Meter.full.wait(5)
        with lock:             # nobody is halfway through a vote while we hold this
            try:
                con.execute("insert or replace into meta values ('traffic', ?)", (f'{Meter.month} {Meter.used:.0f}',))
                con.commit()
            except sqlite3.Error as e:     # a full disk must not switch the limit off
                print('Could not store the traffic count:', e, flush=True)
            if full:
                print(f'Closed: this month\'s traffic limit of {MONTHLY_BYTES / 1e9:g} GB is used up.', flush=True)
                os._exit(0)


@app.post('/api/entries')
def enter(e: EntryIn, request: Request):
    v = visitor(request)
    if v is None:
        raise HTTPException(400, 'We could not recognise this visit. Allow cookies, reload the page and try again.')
    name, owner = clean(e.name, 1, 24, "Your pet's name"), clean(e.owner, 1, 24, 'Your first name')
    story = clean(e.story, 10, 200, 'The story')
    if e.species not in ('Cat', 'Dog', 'Rabbit', 'Bird') or e.age_unit not in ('months', 'years') or not 1 <= e.age <= 40:
        raise HTTPException(400, "Check your pet's kind and age.")
    if e.shelter not in SHELTERS:
        raise HTTPException(400, 'Choose one of the shelters listed.')
    if not e.mine:
        raise HTTPException(400, 'Confirm that this is your pet and your photo.')
    if not 0 <= e.focus <= 1:
        raise HTTPException(400, 'Check the crop of the photo.')
    subnet = client_network(request)

    def room() -> None:
        if con.execute("select 1 from entries where account=? and status in ('pending','approved')", (v[0],)).fetchone():
            raise HTTPException(409, 'You already have a pet in this contest. It is one entry per person.')
        if any(con.execute('select count(*) from entries where subnet glob ? and wall>=?',
                           (where, time.time() - DAY)).fetchone()[0] >= cap
               for where, cap in areas(subnet, NETWORK_ENTRY_CAP)):
            raise HTTPException(409, 'Your network has entered as many pets as we take in a day. Try again tomorrow.')
        if con.execute("select count(*) from entries where status='pending'").fetchone()[0] >= PENDING_CAP:
            raise HTTPException(409, 'Too many photos are waiting to be checked. Try again later.')

    with lock:
        room()
    eid = 'p' + uuid.uuid4().hex[:12]
    unit = e.age_unit if e.age > 1 else e.age_unit[:-1]
    with turn(photo_line, photo_door):
        im = read_photo(e.photo)   # slow, so not while votes are waiting for the lock
        with lock:
            room()
            save_photo(im, eid, e.focus)
            con.execute('insert into entries values (?,?,?,?,?,?,?,?,?,?,?)',
                        (eid, v[0], subnet, time.time(), name, e.species, f'{e.age} {unit}', owner, e.shelter,
                         story, 'pending'))
            con.commit()
    return dict(id=eid, status='pending')


@app.post('/api/entries/withdraw')
def withdraw(request: Request):
    v = visitor(request)
    with lock:
        r = v and con.execute("select id from entries where account=? and status in ('pending','approved')",
                              (v[0],)).fetchone()
        if not r:
            raise HTTPException(404, 'You have no pet in this contest.')
        leave(r['id'], 'withdrawn')
        return dict(ok=True)


@app.get('/photos/u/{name}')
def owner_photo(name: str, request: Request):
    m = re.fullmatch(r'(p[0-9a-f]{12})(-s)?\.jpg', name)
    with lock:
        r = m and con.execute('select account, status from entries where id=?', (m[1],)).fetchone()
    v = visitor(request)
    if not r or r['status'] not in LIVE or not (
            r['status'] == 'approved' or (v and v[0] == r['account']) or is_staff(request)):
        raise HTTPException(404, 'No such photo.')
    return FileResponse(PHOTO_DIR / name, media_type='image/jpeg', headers={
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': 'no-store'})   # so a photo that is taken down is gone at once


DEMOS = {'script': sim.bot_script, 'farm': sim.bot_farm, 'cardtest': sim.bot_cardtest,
         'proxy': sim.bot_proxy, 'rally': sim.human_bursts}


# The rig page. Every visitor gets a practice count of their own, in memory only, that starts from
# the same simulated votes as the real one. The oldest is dropped when there are too many.
RIG_KEEP = 20
RIG_MAX_VOTES = 5000
rigs: OrderedDict[str, Contest] = OrderedDict()
rig_lock = threading.Lock()   # one crowd at a time, and never the lock real votes wait for
rig_line = threading.BoundedSemaphore(8)


def rig(request: Request) -> Contest:
    """This visitor's practice count. Caller holds rig_lock."""
    v = visitor(request)
    if v is None:
        raise HTTPException(400, 'We could not recognise this visit. Allow cookies, reload the page and try again.')
    if v[0] not in rigs:
        c = Contest(sqlite3.connect(':memory:', check_same_thread=False))
        with lock:
            start = con.execute("select v from meta where k='start'").fetchone()[0]
            seed = [tuple(r) for r in con.execute("select * from votes where source='seed'")]
        c.con.execute("insert into meta values ('start', ?)", (start,))
        c.con.executemany(f"insert into votes values ({','.join('?' * len(seed[0]))})", seed)
        c.replay()
        rigs[v[0]] = c
        if len(rigs) > RIG_KEEP:
            rigs.popitem(last=False)[1].con.close()
    rigs.move_to_end(v[0])
    return rigs[v[0]]


@app.get('/api/rig')
def rig_state(request: Request):
    with turn(rig_line, rig_lock):
        c = rig(request)
        t = c.now_t()
        log = [dict(ago_s=max(0, round(t - r['ts'])), kind=r['kind'], pack=r['pack'], status=r['status'],
                    entry_name=SAMPLES[r['entry']]['name'], reasons=json.loads(r['reasons']))
               for r in c.con.execute("select * from votes where source != 'seed' order by ts desc, id desc limit 40")]
        return dict(standings(c, SAMPLES), log=log)


@app.post('/api/rig/run')
def rig_run(d: DemoIn, request: Request):
    """Sends one simulated crowd through the same scoring path as a real vote."""
    if d.kind not in DEMOS:
        raise HTTPException(404, 'Unknown demo.')
    if d.entry not in SAMPLES:
        raise HTTPException(404, 'That entry is not in this contest.')
    rng = np.random.default_rng()
    rows: list[tuple] = []
    DEMOS[d.kind](rng, 0, sim.Ids('d' + uuid.uuid4().hex[:6]), np.array([d.entry] * 3), rows)
    if d.kind == 'rally':
        rows = rows[:45]
    with turn(rig_line, rig_lock):
        c = rig(request)
        if c.con.execute('select count(*) from votes').fetchone()[0] + len(rows) > RIG_MAX_VOTES:
            raise HTTPException(409, 'This practice count is full. Clear the crowds to start again.')
        res = c.inject(rows, 'demo:' + d.kind, c.now_t())
        c.replay()  # injected events are backdated; rebuild so the rolling state is in time order
        return dict(kind=d.kind, events=len(rows), **res)


@app.post('/api/rig/reset')
def rig_reset(request: Request):
    with turn(rig_line, rig_lock):
        v = visitor(request)
        if v and v[0] in rigs:
            rigs.pop(v[0]).con.close()
        return dict(ok=True)


@app.post('/api/staff/login')
def staff_login(body: LoginIn, request: Request, response: Response):
    stored = staff_password()
    if stored is None:
        raise HTTPException(503, 'No staff password has been set, so the review desk is closed.')
    net, now = areas(client_network(request), 1)[-1][0], time.time()   # for IPv6, the whole /48
    with login_lock:
        for k in [k for k, v in login_tries.items() if v[-1] < now - LOGIN_WINDOW]:
            del login_tries[k]
        tries = [x for x in login_tries.get(net, []) if x >= now - LOGIN_WINDOW]
        if len(tries) >= LOGIN_TRIES:
            raise HTTPException(429, 'Too many attempts. Wait 15 minutes and try again.')
        login_tries[net] = tries + [now]   # counted before checking, so parallel guesses cannot slip in
    if len(body.password) > 200 or not hmac.compare_digest(
            password_hash(body.password, bytes.fromhex(stored.split(':')[0])), stored):
        raise HTTPException(403, 'That password is not right.')
    token = secrets.token_urlsafe(32)
    with login_lock:
        login_tries.pop(net, None)
        for k in [k for k, v in sessions.items() if v[0] < now]:
            del sessions[k]
        sessions[hashlib.sha256(token.encode()).hexdigest()] = (now + STAFF_HOURS * 3600, stored)
    response.set_cookie('pv_staff', token, max_age=STAFF_HOURS * 3600, httponly=True, samesite='strict',
                        secure=request.url.scheme == 'https')
    return dict(ok=True)


@app.get('/api/staff')
def staff_state(request: Request):
    return dict(signed_in=is_staff(request))


@app.post('/api/staff/logout')
def staff_logout(request: Request, response: Response):
    with login_lock:
        sessions.pop(token_key(request), None)
    response.delete_cookie('pv_staff')
    return dict(ok=True)


@app.get('/api/review', dependencies=[Depends(staff)])
def review_list():
    with lock:
        names = {k: e['name'] for k, e in running().items()}
        t = real.now_t()
        rows = con.execute("select * from votes where status='frozen' order by ts desc limit 200").fetchall()
        return [dict(id=r['id'], ago_s=max(0, round(t - r['ts'])), kind=r['kind'], pack=r['pack'],
                     entry_name=names.get(r['entry'], r['entry']), reasons=json.loads(r['reasons']),
                     source=r['source'], device=r['device'][-6:], subnet=r['subnet'][-6:]) for r in rows]


@app.get('/api/review/entries', dependencies=[Depends(staff)])
def entry_list():
    with lock:
        return [dict(card(r), status=r['status'], ago_s=round(time.time() - r['wall'])) for r in
                con.execute("select * from entries where status in ('pending','approved') order by wall")]


@app.post('/api/review/entries/{eid}', dependencies=[Depends(staff)])
def entry_act(eid: str, body: ReviewIn):
    if body.action not in ('approve', 'reject', 'remove'):
        raise HTTPException(400, 'Action must be approve, reject or remove.')
    with lock:
        r = con.execute('select status from entries where id=?', (eid,)).fetchone()
        if not r or r['status'] != ('approved' if body.action == 'remove' else 'pending'):
            raise HTTPException(404, 'That entry has already been decided.')
        if body.action == 'approve':
            con.execute("update entries set status='approved' where id=?", (eid,))
            con.commit()
        else:
            leave(eid, 'removed' if body.action == 'remove' else 'rejected')
        return dict(ok=True)


@app.post('/api/review/{vote_id}', dependencies=[Depends(staff)])
def review_act(vote_id: int, body: ReviewIn):
    if body.action not in ('release', 'reject'):
        raise HTTPException(400, 'Action must be release or reject.')
    with lock:
        cur = con.execute("update votes set status=? where id=? and status='frozen'",
                          ('released' if body.action == 'release' else 'rejected', vote_id))
        con.commit()
        if cur.rowcount == 0:
            raise HTTPException(404, 'That vote is no longer waiting for review.')
        return dict(ok=True)


@app.get('/')
@app.get('/index.html')
def index(request: Request):
    return page(request, 'index.html')


@app.get('/enter.html')
def enter_page(request: Request):
    return page(request, 'enter.html')


@app.get('/rig.html')
def rig_page(request: Request):
    return page(request, 'rig.html')


def page(request: Request, name: str) -> FileResponse:
    """Serving the page is what issues an identity and starts the clock on it."""
    res = FileResponse(ROOT / 'web' / name, headers={'Cache-Control': 'no-store'})
    known, now = unsign(request.cookies.get('pv_id')), time.time()
    vid, first_seen = known or (uuid.uuid4().hex, now)
    for name, wall in (('pv_id', first_seen), ('pv_open', now)):
        res.set_cookie(name, sign(vid, wall), max_age=30 * DAY, httponly=True, samesite='lax',
                       secure=request.url.scheme == 'https')
    return res


app.mount('/', StaticFiles(directory=ROOT / 'web'), name='web')


if __name__ == '__main__':
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description='PawVote Guard demo server')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8791)
    ap.add_argument('--trust-proxy', metavar='IP', default=None,
                    help='address of the reverse proxy whose X-Forwarded-For may be believed')
    ap.add_argument('--set-password', action='store_true',
                    help='choose the staff password for the review desk, then exit')
    a = ap.parse_args()
    if a.set_password:
        import getpass
        if sys.stdin.isatty():
            first = getpass.getpass(f'New staff password ({PASSWORD_MIN} characters or more, not shown): ')
            if getpass.getpass('The same again: ') != first:
                sys.exit('The two did not match. Nothing was changed.')
        else:
            first = sys.stdin.readline().rstrip('\r\n')
        try:
            set_password(first)
        except ValueError as e:
            sys.exit(f'{e} Nothing was changed.')
        sys.exit(print('Staff password set. Anyone signed in has been signed out.'))
    if MONTHLY_BYTES:
        if not load_count():
            sys.exit(print(f'Not opening: this month\'s traffic limit of {MONTHLY_BYTES / 1e9:g} GB is used up.'))
        threading.Thread(target=keep_count, daemon=True).start()
    uvicorn.run(app, host=a.host, port=a.port, proxy_headers=bool(a.trust_proxy),
                forwarded_allow_ips=a.trust_proxy or '')
