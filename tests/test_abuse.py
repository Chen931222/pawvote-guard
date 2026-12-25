"""Attacks that once worked, kept as regression tests. They run against a real server process
on a throwaway database, because one of the holes lived in the server's own proxy handling.

Run:  uv run python -m unittest discover -s tests -v
"""
import base64
import io
import json
import os
import pathlib
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
CAP = 40          # most free votes one network may have counted in 24 h; mirrors app.server
PATIENCE = 12     # seconds a patient script, or a normal person, spends on the page


class Server:
    def __init__(self, db: pathlib.Path):
        self.db, self.proc = db, None
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        self.base = f'http://127.0.0.1:{self.port}'

    def start(self) -> bool:
        env = dict(os.environ, PAWVOTE_DB=str(self.db), PYTHONUTF8='1')
        self.proc = subprocess.Popen([sys.executable, '-m', 'app.server', '--port', str(self.port)], cwd=ROOT,
                                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            if self.proc.poll() is not None:
                return False
            try:
                urllib.request.urlopen(self.base + '/api/state', timeout=2).read()
                return True
            except OSError:
                time.sleep(0.25)
        return False

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(10)

    def visitor(self) -> dict:
        """Open the page as somebody new and keep whatever identity the server hands out."""
        with urllib.request.urlopen(self.base + '/', timeout=10) as r:
            cookies = [c.split(';')[0] for c in r.headers.get_all('Set-Cookie') or []]
        return {'Cookie': '; '.join(cookies), 'X-Account': str(uuid.uuid4()), 'X-Device': str(uuid.uuid4())}

    def post(self, path: str, body, headers: dict | None = None):
        return self.send(path, body, headers)[:2]

    def send(self, path: str, body, headers: dict | None = None):
        raw = body if isinstance(body, str) else json.dumps(body)
        req = urllib.request.Request(self.base + path, raw.encode(),
                                     {'Content-Type': 'application/json', **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r), r.headers.get_all('Set-Cookie') or []
        except urllib.error.HTTPError as e:
            return e.code, None, []

    def set_password(self, password: str) -> int:
        return subprocess.run([sys.executable, '-m', 'app.server', '--set-password'], input=password + '\n', text=True,
                              cwd=ROOT, env=dict(os.environ, PAWVOTE_DB=str(self.db), PYTHONUTF8='1'),
                              capture_output=True).returncode

    def login(self, password: str) -> tuple[int, dict]:
        code, _, cookies = self.send('/api/staff/login', dict(password=password))
        return code, {'Cookie': '; '.join(c.split(';')[0] for c in cookies)}

    def counted(self, visitors: list[dict], **claims) -> int:
        n = 0
        for h in visitors:
            code, r = self.post('/api/vote', dict(entry='oyen', **claims), h)
            n += code == 200 and r['status'] == 'counted'
        return n


class AbuseTest(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix='pawvote-test-'))
        self.s = Server(self.dir / 't.db')
        self.assertTrue(self.s.start(), 'server did not start')

    def tearDown(self):
        self.s.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_new_identity_per_vote_is_capped(self):
        """One machine, a fresh identity per vote, waiting as long as a person would."""
        crowd = [self.s.visitor() for _ in range(120)]
        time.sleep(PATIENCE)
        self.assertLessEqual(self.s.counted(crowd, dwell_ms=25000, referrer='share'), CAP)

    def test_forged_proxy_header_does_not_make_a_new_network(self):
        crowd = [self.s.visitor() for _ in range(60)]
        for i, h in enumerate(crowd):
            h['X-Forwarded-For'] = f'{20 + i}.7.7.7'
        time.sleep(PATIENCE)
        self.assertLessEqual(self.s.counted(crowd, dwell_ms=25000, referrer='share'), CAP)

    def test_a_class_on_one_network_is_counted(self):
        """Thirty people on the school wifi, each with their own page, voting together."""
        crowd = [self.s.visitor() for _ in range(30)]
        time.sleep(PATIENCE)
        self.assertGreaterEqual(self.s.counted(crowd), 28)

    def test_simulated_class_is_mostly_counted(self):
        me = self.s.visitor()
        for _ in range(4):
            r = self.s.post('/api/rig/run', dict(kind='rally', entry='kopi'), me)[1]
            self.assertLessEqual(r['frozen'], r['events'] * 0.2, r)

    def test_click_farm_stays_held(self):
        me = self.s.visitor()
        for _ in range(4):
            r = self.s.post('/api/rig/run', dict(kind='farm', entry='kopi'), me)[1]
            self.assertLessEqual(r['counted'], r['events'] * 0.02, r)

    def test_claimed_dwell_is_ignored(self):
        """A vote sent the instant the page opens is held, whatever the client says."""
        self.assertEqual(self.s.counted([self.s.visitor()], dwell_ms=25000, referrer='share'), 0)

    def test_vote_after_two_and_a_half_seconds_is_held_and_says_why(self):
        me = self.s.visitor()
        time.sleep(2.4)
        r = self.s.post('/api/vote', dict(entry='oyen'), me)[1]
        self.assertEqual((r['status'], r['reasons'][0]), ('frozen', 'Voted within moments of opening the page'))

    def test_vote_after_five_seconds_counts(self):
        """The limit must not reach a person who already knew which pet they came for."""
        me = self.s.visitor()
        time.sleep(5)
        self.assertEqual(self.s.counted([me]), 1)

    def test_made_up_identity_is_refused(self):
        for cookie in ('', 'pv_id=me.1.bad; pv_open=me.1.bad', 'pv_id=\u00e9.1.\u00e9; pv_open=x'):
            h = {'Cookie': cookie.encode().decode('latin-1'), 'X-Account': 'a', 'X-Device': 'b'}
            self.assertEqual(self.s.post('/api/vote', dict(entry='oyen'), h)[0], 400, cookie)

    def test_ordinary_visitor_counts_once_a_day(self):
        me = self.s.visitor()
        time.sleep(PATIENCE)
        self.assertEqual(self.s.counted([me]), 1)
        self.assertEqual(self.s.post('/api/vote', dict(entry='max'), me)[0], 409)

    def test_non_finite_numbers_cannot_break_the_site(self):
        me = self.s.visitor()
        for bad in ('NaN', 'Infinity', '-Infinity', '1e999', 'null', '"x"'):
            self.s.post('/api/vote', '{"entry":"max","dwell_ms":%s}' % bad, me)
            code, _ = self.s.post('/api/checkout',
                                  '{"entry":"max","card_number":"4242424242424242","pack":%s}' % bad, me)
            self.assertEqual(code, 422, bad)
        self.assertEqual(self.s.post('/api/rig/run', dict(kind='rally', entry='max'), me)[0], 200)
        self.assertEqual(self.s.post('/api/rig/reset', {}, me)[0], 200)
        self.s.stop()
        self.assertTrue(self.s.start(), 'server did not restart')

    def test_attacking_an_entry_does_not_hold_its_genuine_votes(self):
        me = self.s.visitor()
        for _ in range(2):
            self.s.post('/api/rig/run', dict(kind='script', entry='kopi'), me)
        got = [self.s.post('/api/rig/run', dict(kind='rally', entry='kopi'), me)[1] for _ in range(4)]
        self.assertGreater(sum(r['counted'] for r in got), sum(r['frozen'] for r in got), got)

    def test_rig_page_cannot_touch_the_real_count(self):
        """Every crowd, then a reset, against a copy: the front page, the database and the next
        visitor's own practice count all stay as they were."""
        def real():
            s = json.loads(self.fetch('/api/state')[1])
            con = sqlite3.connect(self.s.db)
            rows = con.execute('select count(*), sum(pack), max(id) from votes').fetchone()
            con.close()
            return s['entries'], s['totals'], s['held_reasons'], rows
        def practice(who):
            return json.loads(self.fetch('/api/rig', who)[1])['totals']
        me, other = self.s.visitor(), self.s.visitor()
        before, fresh = real(), practice(other)
        self.assertEqual(practice(me), fresh)
        for kind in ('script', 'farm', 'proxy', 'cardtest', 'rally'):
            self.assertEqual(self.s.post('/api/rig/run', dict(kind=kind, entry='kopi'), me)[0], 200)
        self.assertGreater(practice(me)['frozen'], fresh['frozen'] + 100)
        self.assertGreater(practice(me)['votes'], fresh['votes'])
        self.assertEqual((real(), practice(other)), (before, fresh))
        self.assertEqual(self.s.post('/api/rig/reset', {}, me)[0], 200)
        self.assertEqual((real(), practice(me)), (before, fresh))
        self.assertEqual(self.s.post('/api/rig/run', dict(kind='rally', entry='kopi'))[0], 400)

    def test_practice_count_has_a_size_limit_and_old_ones_are_dropped(self):
        me = self.s.visitor()
        codes = [self.s.post('/api/rig/run', dict(kind='farm', entry='kopi'), me)[0] for _ in range(40)]
        self.assertEqual((codes[0], codes[-1]), (200, 409))
        for _ in range(20):
            self.assertEqual(self.fetch('/api/rig', self.s.visitor())[0], 200)
        self.assertEqual(self.s.post('/api/rig/run', dict(kind='rally', entry='kopi'), me)[0], 200)  # dropped, so new

    def buy(self, who: dict, pack: int, card: str = '4242424242424242') -> int:
        return self.s.post('/api/checkout', dict(entry='oyen', pack=pack, card_number=card), who)[0]

    def paid(self) -> int:
        """Paid votes that hold a place in the contest, seed excluded."""
        con = sqlite3.connect(self.s.db)
        n = con.execute("select coalesce(sum(pack),0) from votes where source='visitor' and kind='paid'"
                        " and status in ('counted','released','frozen')").fetchone()[0]
        con.close()
        return n

    def test_one_person_cannot_buy_past_the_limit(self):
        me = self.s.visitor()
        self.assertEqual(self.buy(me, 20, '4000000000000002'), 200)  # a decline uses up nothing
        self.assertEqual([self.buy(me, 20), self.buy(me, 20), self.buy(me, 20), self.buy(me, 10), self.buy(me, 5)],
                         [200, 200, 409, 200, 409])
        self.assertEqual(self.paid(), 50)

    def pay(self, who: dict, card: str, pack: int = 10) -> str:
        return self.s.post('/api/checkout', dict(entry='oyen', pack=pack, card_number=card), who)[1]['status']

    def test_paid_packs_within_the_limit_count_at_once(self):
        """Even bought back to back by somebody who has only just opened the page."""
        me = self.s.visitor()
        self.assertEqual([self.pay(me, '4242424242424242') for _ in range(5)], ['counted'] * 5)

    def test_success_after_two_declines_still_counts(self):
        me = self.s.visitor()
        got = [self.pay(me, c) for c in ['4000000000000002'] * 2 + ['4242424242424242']]
        self.assertEqual(got, ['declined', 'declined', 'counted'])

    def test_success_after_a_run_of_declines_is_held(self):
        me = self.s.visitor()
        got = [self.pay(me, c) for c in ['4000000000000002'] * 3 + ['4242424242424242']]
        self.assertEqual(got[-1], 'frozen')

    def test_card_testing_with_new_identities_is_held(self):
        for _ in range(5):
            self.pay(self.s.visitor(), '4000000000000002')
        self.assertEqual(self.pay(self.s.visitor(), '4242424242424242'), 'frozen')

    def test_new_identities_do_not_reset_the_purchase_limit(self):
        codes = [self.buy(self.s.visitor(), 50) for _ in range(6)]
        self.assertEqual(codes, [200, 200, 409, 409, 409, 409])
        self.assertEqual(self.paid(), 100)

    def enter(self, who: dict, **changes):
        buf = io.BytesIO()
        exif = Image.Exif()
        exif[0x010F] = 'SECRET-CAMERA'
        Image.new('RGB', changes.pop('size', (900, 700)), 'teal').save(buf, 'JPEG', exif=exif)
        body = dict(name='Nala', owner='Ana', species='Cat', age=2, age_unit='years', shelter='Rumah Bulu',
                    story='Nala sleeps in the sink.', photo=base64.b64encode(buf.getvalue()).decode(), focus=0.4,
                    mine=True) | changes
        return self.s.post('/api/entries', body, who)

    def fetch(self, path: str, headers: dict | None = None) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(urllib.request.Request(self.s.base + path, headers=headers or {}), timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b''

    def staff(self) -> dict:
        if not hasattr(self, 'desk'):
            self.password = secrets.token_urlsafe(12)
            self.assertEqual(self.s.set_password(self.password), 0)
            code, self.desk = self.s.login(self.password)
            self.assertEqual(code, 200)
        return self.desk

    def decide(self, eid: str, action: str) -> int:
        return self.s.post(f'/api/review/entries/{eid}', dict(action=action), self.staff())[0]

    def test_review_desk_is_shut_without_a_session(self):
        eid = self.enter(self.s.visitor())[1]['id']
        self.assertEqual(self.s.login('demo')[0], 503)          # no password set yet: nobody gets in
        self.staff()
        for h in ({}, {'X-Admin': 'demo'}, {'Cookie': 'pv_staff='}, {'Cookie': 'pv_staff=demo'}, self.s.visitor()):
            got = [self.fetch('/api/review', h)[0], self.fetch('/api/review/entries', h)[0],
                   self.s.post('/api/review/1', dict(action='release'), h)[0],
                   self.s.post(f'/api/review/entries/{eid}', dict(action='approve'), h)[0],
                   self.fetch(f'/photos/u/{eid}.jpg', h)[0]]
            self.assertEqual(got, [401, 401, 401, 401, 404], h)
        self.assertEqual(self.fetch(f'/photos/u/{eid}.jpg', self.desk)[0], 200)
        self.assertEqual(self.fetch('/api/review', self.desk)[0], 200)

    def test_sign_out_and_new_password_end_a_session(self):
        first = self.staff()
        self.assertEqual(self.s.post('/api/staff/logout', {}, first)[0], 200)
        self.assertEqual(self.fetch('/api/review', first)[0], 401)   # the old cookie is dead, not just deleted
        del self.desk
        second = self.staff()
        self.assertEqual(self.fetch('/api/review', second)[0], 200)
        self.assertNotEqual(self.s.set_password('short'), 0)
        self.assertEqual(self.fetch('/api/review', second)[0], 200)
        self.assertEqual(self.s.set_password(secrets.token_urlsafe(12)), 0)
        self.assertEqual(self.fetch('/api/review', second)[0], 401)

    def test_password_guessing_is_locked(self):
        password = secrets.token_urlsafe(12)
        self.s.set_password(password)
        with ThreadPoolExecutor(12) as pool:
            codes = list(pool.map(lambda i: self.s.login(f'guess-{i}')[0], range(12)))
        self.assertEqual(sorted(codes), [403] * 5 + [429] * 7)
        self.assertEqual(self.s.login(password)[0], 429)

    def test_entry_is_private_until_approved_then_takes_votes(self):
        me, friend = self.s.visitor(), self.s.visitor()
        code, r = self.enter(me)
        self.assertEqual(code, 200)
        photo = f'/photos/u/{r["id"]}.jpg'
        self.assertEqual([self.fetch(photo)[0], self.fetch(photo, friend)[0], self.fetch(photo, me)[0]], [404, 404, 200])
        self.assertNotIn(r['id'].encode(), self.fetch('/api/state', friend)[1])
        self.assertIn(r['id'].encode(), self.fetch('/api/state', me)[1])
        self.assertEqual(self.s.post('/api/vote', dict(entry=r['id']), friend)[0], 404)
        self.assertEqual(self.s.post(f'/api/review/entries/{r["id"]}', dict(action='approve'), friend)[0], 401)
        self.assertEqual(self.decide(r['id'], 'approve'), 200)
        code, data = self.fetch(photo)
        self.assertEqual(code, 200)
        self.assertNotIn(b'SECRET-CAMERA', data)
        time.sleep(PATIENCE)
        self.assertEqual(self.s.post('/api/vote', dict(entry=r['id']), friend)[1]['status'], 'counted')
        self.s.stop()
        self.assertTrue(self.s.start(), 'server did not restart')
        self.assertIn(r['id'].encode(), self.fetch('/api/state')[1])

    def test_rejected_photo_is_deleted_and_owner_may_try_again(self):
        me = self.s.visitor()
        eid = self.enter(me)[1]['id']
        self.assertEqual(self.enter(me)[0], 409)   # one entry per person
        self.assertEqual(self.decide(eid, 'reject'), 200)
        self.assertEqual(list((self.dir / 'photos').glob('*')), [])
        self.assertEqual(self.fetch(f'/photos/u/{eid}.jpg', me)[0], 404)
        self.assertEqual(self.enter(me)[0], 200)

    def leaving(self, how) -> None:
        """An approved pet with counted, bought and held votes leaves the contest."""
        me, friend, quick = (self.s.visitor() for _ in range(3))
        eid = self.enter(me)[1]['id']
        self.assertEqual(self.decide(eid, 'remove'), 404)   # not in the contest yet
        self.assertEqual(self.decide(eid, 'approve'), 200)
        time.sleep(PATIENCE)
        self.assertEqual(self.s.post('/api/vote', dict(entry=eid), friend)[1]['status'], 'counted')
        self.assertEqual(self.s.post('/api/checkout', dict(entry=eid, pack=10, card_number='4242424242424242'), friend)[0], 200)
        self.assertEqual(self.s.post('/api/vote', dict(entry=eid), self.s.visitor())[1]['status'], 'frozen')
        before = json.loads(self.fetch('/api/state')[1])
        self.assertEqual(how(me, friend, eid), 200)
        code, raw = self.fetch('/api/state')
        self.assertEqual(code, 200)
        after = json.loads(raw)
        self.assertNotIn(eid, [e['id'] for e in after['entries']])
        for k in ('raised_match', 'raised_packs'):                       # the shelter keeps the money
            self.assertEqual(after['totals'][k], before['totals'][k])
        self.assertEqual(dict(after['totals']['by_shelter']), dict(before['totals']['by_shelter']))
        self.assertEqual(after['totals']['votes'], before['totals']['votes'] - 11)
        self.assertEqual(after['totals']['frozen'], before['totals']['frozen'] - 1)
        for who in ({}, me, self.staff()):
            self.assertEqual(self.fetch(f'/photos/u/{eid}.jpg', who)[0], 404)
        self.assertEqual(list((self.dir / 'photos').glob('*')), [])
        con = sqlite3.connect(self.s.db)
        self.assertEqual(con.execute('select owner, story from entries where id=?', (eid,)).fetchone(), ('', ''))
        con.close()
        self.assertEqual(self.s.post('/api/vote', dict(entry=eid), quick)[0], 404)
        self.assertEqual(self.enter(me)[0], 200)                         # may start again
        self.s.stop()
        self.assertTrue(self.s.start(), 'server did not restart')
        self.assertEqual(json.loads(self.fetch('/api/state')[1])['totals'], after['totals'])

    def test_start_clears_only_photos_of_entries_that_left(self):
        gone, stays = self.enter(self.s.visitor())[1]['id'], self.enter(self.s.visitor())[1]['id']
        self.assertEqual(self.decide(gone, 'reject'), 200)
        photos = self.dir / 'photos'
        for name in (f'{gone}.jpg', 'p0123456789ab.jpg', 'party.jpg'):   # a leftover, and two files of somebody else's
            (photos / name).write_bytes(b'x')
        self.s.stop()
        self.assertTrue(self.s.start(), 'server did not restart')
        self.assertEqual({f.name for f in photos.glob('*')},
                         {f'{stays}.jpg', f'{stays}-s.jpg', 'p0123456789ab.jpg', 'party.jpg'})

    def test_owner_can_withdraw_and_nobody_else_can(self):
        def how(me, friend, eid):
            self.assertEqual([self.s.post('/api/entries/withdraw', {}, w)[0] for w in ({}, friend)], [404, 404])
            code = self.s.post('/api/entries/withdraw', {}, me)[0]
            self.assertIsNone(json.loads(self.fetch('/api/state', me)[1])['me']['entry'])
            return code
        self.leaving(how)

    def test_staff_can_take_an_approved_pet_down(self):
        def how(me, friend, eid):
            self.assertEqual(self.s.post(f'/api/review/entries/{eid}', dict(action='remove'), me)[0], 401)
            code = self.decide(eid, 'remove')
            self.assertEqual(json.loads(self.fetch('/api/state', me)[1])['me']['entry']['status'], 'removed')
            self.assertEqual(self.decide(eid, 'approve'), 404)   # cannot be brought back
            return code
        self.leaving(how)

    def test_bad_entries_are_refused(self):
        me = self.s.visitor()
        for bad in (dict(name=' '), dict(name='x' * 25), dict(story='short'), dict(shelter='Mine'), dict(mine=False),
                    dict(age=0), dict(species='<b>'), dict(size=(300, 900)), dict(photo='!!'), dict(focus=2),
                    dict(photo=base64.b64encode(b'<svg onload=alert(1)>').decode())):
            self.assertEqual(self.enter(me, **bad)[0], 400, bad.keys())
        try:
            self.assertEqual(self.enter(me, photo='A' * 3_600_000)[0], 413)
        except OSError:
            pass  # refused on its declared size, and the connection closed before the body was read
        self.assertEqual(self.enter({'Cookie': ''})[0], 400)
        self.assertEqual(self.fetch('/photos/u/..%2Ft.db')[0], 404)
        self.assertEqual(self.enter(me)[0], 200)

    def test_one_network_cannot_fill_the_review_desk(self):
        codes = [self.enter(self.s.visitor())[0] for _ in range(12)]
        self.assertEqual(codes, [200] * 10 + [409] * 2)

    def test_named_header_decides_the_network_when_set(self):
        self.behind_proxy()
        nets = set()
        for ip, forged in (('203.0.113.9', '8.8.8.8'), ('203.0.113.77', '9.9.9.9'), ('198.51.100.4', '8.8.8.8')):
            h = dict(self.s.visitor(), **{'Fly-Client-IP': ip, 'X-Forwarded-For': forged})
            eid = self.enter(h)[1]['id']
            con = sqlite3.connect(self.s.db)
            nets.add(con.execute('select subnet from entries where id=?', (eid,)).fetchone()[0])
            con.close()
        self.assertEqual(len(nets), 2)   # the first two share a /24; X-Forwarded-For changes nothing

    def test_a_finished_week_starts_a_new_round(self):
        me = self.s.visitor()
        eid = self.enter(me)[1]['id']
        self.assertEqual(self.decide(eid, 'approve'), 200)
        time.sleep(PATIENCE)
        self.assertEqual(self.s.post('/api/vote', dict(entry=eid), me)[1]['status'], 'counted')
        self.s.stop()
        con = sqlite3.connect(self.s.db)
        con.execute("update meta set v=? where k='start'", (str(time.time() - 9 * 86400),))
        con.commit(); con.close()
        self.assertTrue(self.s.start(), 'server did not restart')
        s = json.loads(self.fetch('/api/state', me)[1])
        self.assertEqual(s['contest']['day'], 6)
        self.assertGreater(s['contest']['ends_in_s'], 40 * 3600)
        self.assertNotIn(eid, [e['id'] for e in s['entries']])
        self.assertGreater(s['totals']['votes'], 100)                    # the simulated crowd is back
        self.assertEqual((s['me']['free_vote_used'], s['me']['entry']), (False, None))
        self.assertEqual(list((self.dir / 'photos').glob('*')), [])
        self.assertEqual(self.fetch(f'/photos/u/{eid}.jpg', me)[0], 404)
        self.assertEqual(self.fetch('/api/review', self.staff())[0], 401)   # a restart signs staff out
        code, desk = self.s.login(self.password)                          # the password is kept
        self.assertEqual((code, self.fetch('/api/review', desk)[0]), (200, 200))
        self.assertEqual(self.enter(me)[0], 200)

    def test_a_vote_as_the_week_runs_out_does_not_break_the_count(self):
        """The new round deletes the pet being voted for. That vote used to be stored anyway, and
        the front page could not add it up again."""
        me = self.s.visitor()
        eid = self.enter(me)[1]['id']
        self.assertEqual(self.decide(eid, 'approve'), 200)
        for path, extra in (('/api/vote', {}), ('/api/checkout', dict(pack=5, card_number='4242424242424242'))):
            con = sqlite3.connect(self.s.db)
            con.execute("update meta set v=? where k='start'", (str(time.time() - 9 * 86400),))
            con.execute("insert or ignore into entries select ?, 'x', 'x', wall, name, species, age, owner, shelter, story,"
                        " 'approved' from (select 0 wall, 'N' name, 'Cat' species, '2 years' age, 'O' owner,"
                        " 'Rumah Bulu' shelter, 'story' story)", (eid,))
            con.commit(); con.close()
            self.assertEqual(self.s.post(path, dict(entry=eid, **extra), me)[0], 404)
            self.assertEqual(self.fetch('/api/state')[0], 200)

    def test_a_queue_of_crowds_leaves_room_for_everybody_else(self):
        me = self.s.visitor()
        with ThreadPoolExecutor(60) as pool:
            runs = [pool.submit(self.s.post, '/api/rig/run', dict(kind='farm', entry='kopi'), me) for _ in range(60)]
            time.sleep(1)
            began = time.time()
            self.assertEqual(self.fetch('/api/state')[0], 200)
            waited = time.time() - began
            codes = [r.result()[0] for r in runs]
        self.assertLess(waited, 5)
        self.assertIn(200, codes)
        self.assertIn(503, codes)
        self.assertEqual(self.s.post('/api/rig/reset', {}, me)[0], 200)   # the line empties again

    def test_a_photo_bigger_than_the_page_sends_is_refused(self):
        me = self.s.visitor()
        self.assertEqual(self.enter(me, size=(2400, 2400))[0], 400)
        self.assertEqual(self.enter(me, size=(1600, 1600))[0], 200)

    def behind_proxy(self, **more) -> None:
        self.s.stop()
        env = {'PAWVOTE_IP_HEADER': 'Fly-Client-IP', **more}
        os.environ.update(env)
        try:
            self.assertTrue(self.s.start(), 'server did not restart')
        finally:
            for name in env:
                del os.environ[name]

    def test_one_ipv6_block_does_not_get_a_cap_for_every_subnet(self):
        """Whoever rents a /48 owns 256 of the /56 networks the cap is counted on."""
        self.behind_proxy()
        self.s.set_password(secrets.token_urlsafe(12))
        def guess(ip):
            return self.s.post('/api/staff/login', dict(password='guess'), {'Fly-Client-IP': ip})[0]
        self.assertEqual([guess(f'2001:db8:1:{i:02x}00::1') for i in range(6)], [403] * 5 + [429])
        self.assertEqual(guess('2001:db8:2::1'), 403)
        crowd = [dict(self.s.visitor(), **{'Fly-Client-IP': f'2001:db8:1:{i % 8:02x}00::{i:x}'}) for i in range(280)]
        time.sleep(PATIENCE)
        counted = self.s.counted(crowd)
        self.assertLessEqual(counted, CAP * 5)
        self.assertGreater(counted, CAP)      # several homes in one block are still more than one home

    def limited(self, gb: str) -> bool:
        self.s.stop()
        os.environ['PAWVOTE_MONTHLY_GB'] = gb
        try:
            return self.s.start()
        finally:
            del os.environ['PAWVOTE_MONTHLY_GB']

    def test_the_site_closes_itself_at_the_monthly_traffic_limit(self):
        """The host has no spending limit, so this is the only thing between a flood and a bill."""
        self.assertTrue(self.limited('0.003'), 'server did not restart')
        for _ in range(200):
            try:
                self.fetch('/photos/tiger.jpg')
            except OSError:
                break
        self.assertEqual(self.s.proc.wait(10), 0)             # 0 tells the host to leave it stopped
        self.assertFalse(self.limited('0.003'))               # and it does not open again this month
        self.assertEqual(self.s.proc.returncode, 0)
        con = sqlite3.connect(self.s.db)
        used = float(con.execute("select v from meta where k='traffic'").fetchone()[0].split()[1])
        con.execute("update meta set v='2020-01 999999999999' where k='traffic'")
        con.commit(); con.close()
        self.assertTrue(3e6 <= used < 6e6, used)
        self.assertTrue(self.limited('0.003'), 'a new month did not open')

    def test_one_network_cannot_use_up_the_months_traffic(self):
        self.behind_proxy(PAWVOTE_MONTHLY_GB='5')
        here, elsewhere = {'Fly-Client-IP': '203.0.113.9'}, {'Fly-Client-IP': '198.51.100.4'}
        def load(_):
            return self.fetch('/photos/tiger.jpg', here)
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(load, range(4000)))
        self.assertEqual({code for code, _ in got}, {200, 429})
        self.assertLess(sum(len(body) for _, body in got), 330e6)
        self.assertEqual(self.fetch('/photos/tiger.jpg', elsewhere)[0], 200)

    def test_restart_survives_a_row_already_damaged(self):
        self.s.stop()
        con = sqlite3.connect(self.s.db)
        con.execute('update votes set dwell_ms=null where id=(select max(id) from votes)')
        con.commit()
        con.close()
        self.assertTrue(self.s.start(), 'server did not restart')


if __name__ == '__main__':
    unittest.main()
