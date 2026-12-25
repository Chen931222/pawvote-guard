# PawVote Guard

A pet photo contest that raises money for shelters, with abuse filtering built in.
Entry for the Kaggle hackathon "PetFinder.my - AI Fur Good" (deadline 2027-02-28 23:59 UTC).
Live demo: https://pawvote-guard.fly.dev

![Front page: the live count, the votes held for review and the money raised](docs/front.jpg)

The voters, the sponsor, the shelters and the payments are simulated.

## Who enters, and why they pay

Pet owners enter their own pet, pick a shelter, and send friends a link to it. They pay because
they want that pet to win; the shelter keeps the money either way. This is the model with hard
revenue evidence abroad. Whether people in Malaysia would pay is not proven.

One pet per person. The photo is shrunk in the browser, redrawn on the server (which drops
location data), and seen only by its owner and the review desk until somebody approves it. At most
10 entries per network in 24 hours. A rejected photo is deleted.

## How money comes in

- **Free daily vote.** Each verified person gets one vote per day. A sponsor matches every
  counted free vote. This is the "verified community engagement into funding" path.
- **Paid vote packs.** 5 / 10 / 20 / 50 votes through a sandbox checkout. Packs, not single
  votes, because a per-transaction card fee would swallow a one-ringgit vote. Bought votes
  move the ranking, up to 50 per person in the whole contest and 100 per network in 24 hours.
  Anything over is refused before the card is charged. A paid pack within the limit counts at
  once; the model cannot hold it. It is held only after a run of declines (3 by one person, or
  5 from one network where declines are at least half of the attempts).

The detector protects the sponsor's matching money from fake accounts and the checkout from
stolen-card testing. Suspicious votes are frozen and shown to a human reviewer; they do not
count toward ranking or matching until released.

## Status (2026-12-25)

Built so far:

- Detector: synthetic vote-event generator, online features shared by training and serving,
  rule baseline, LightGBM model, evaluation with a leave-one-attack-out test.
- Site: entry form (`/enter.html`) with photo upload and photo
  approval; share links (`/?pet=<id>`); front page with live tally, free daily vote, inline
  sandbox checkout for vote packs; a separate "try to rig it" page (`/rig.html`) with
  simulated crowds, held-vote reasons and a live log; and a review desk that releases or rejects held votes.
- Demo clock: when the seven days end, a new round starts by itself. Votes, entries and uploaded
  photos are deleted; the staff password stays. A real contest must not do this.

```
uv run python guard/evaluate.py                 # writes out/eval.md
uv run python guard/train.py                    # writes guard/model.txt and model.json
uv run python notebooks/build.py                # rebuilds notebooks/pawvote_guard.ipynb, without outputs
uv run python -m app.server --port 8791         # http://localhost:8791
uv run python -m unittest discover -s tests     # attacks that once worked
```

Not built yet: a real sandbox payment provider (checkout is simulated in-process), real visitor
verification (email or similar), refunds, a contact address on the site, and real human vote logs.
Not done yet: the notebook is not on Kaggle.

## Putting it online

`Dockerfile` and `fly.toml` describe one 512 MB machine with a 1 GB volume on Fly.io. It runs at
https://pawvote-guard.fly.dev (first deployed 2026-12-25).

```
fly launch --no-deploy --copy-config            # creates the app; the name must be free
fly deploy --ha=false                           # one machine only: the database is a local file
fly ssh console --pty -C "python -m app.server --set-password"
```

List price on 2026-12-23 was about US$3.84 a month. Fly.io can warn about spending but not stop it, so the
site stops itself: it counts traffic both ways, and at `PAWVOTE_MONTHLY_GB` (5 in `fly.toml`) it stores the
count and exits, and the machine stays stopped. One network may load 300 MB a day. After the month turns,
open it again with `fly machine start`. The count is our own estimate of what the host bills, not its meter,
so set a spend alert on the host as well. Checked live on 2026-12-25 with a 5 MB limit: the site closed,
visits did not wake it, and a forced start closed again.

The visitor's address is read from the header named in `PAWVOTE_IP_HEADER` (`Fly-Client-IP`). Checked from
outside on 2026-12-25: votes sent with a made-up `Fly-Client-IP` were recorded under the sender's real
network. Check again on any other host: if a made-up address is believed, one person can pretend to be many
networks.

Uploads need a person to approve them, so somebody has to look at the review desk while judges are testing.

## Review desk sign-in

The desk is shut until a staff password is set. There is no default. The command asks for it
without showing it and stores only a salted scrypt hash in the database:

```
uv run python -m app.server --set-password
```

A session lasts 8 hours in an HttpOnly, SameSite=Strict cookie. Signing out, setting a new password
or restarting the server ends it. Five attempts from one network lock sign-in there for 15 minutes.
One shared password means the desk cannot tell who approved what. Behind a proxy, `--trust-proxy`
must be set: otherwise everyone shares one network, and a stranger's wrong guesses lock staff out.

## Leaving the contest

An owner can withdraw their pet from the browser they entered with. Staff can take an approved pet
down from the review desk. Both ask once, and neither can be undone: the photo, the story and the
owner's name are deleted at once, the votes leave the ranking, held votes are closed uncounted, and
money already raised stays with the shelter. The owner may enter again, starting from zero and
through a new photo check. An owner who has cleared their cookies has to ask staff, and the site has
no contact address yet. A held vote pack that is closed this way would need a refund once payments are real.

## The rig page is a separate count

Each visitor to `/rig.html` attacks a practice count of their own. It starts from the same simulated
votes, uses the same scoring code, lives in memory, and cannot reach the real ranking, money or
review desk. The server keeps the latest 20 of them, with at most 5,000 votes in each. A restart
clears them.

## Does the filter need a model?

`notebooks/pawvote_guard.ipynb` answers this on simulated data, with train, validation and test
contests kept apart and pass lines written before the final run (2026-12-22). It replaces the first
run in `guard/evaluate.py`, which picked the cut-off on the test set and compared the model with
rules nobody had tuned.

| Fake free votes held, at most 1% of genuine votes held | Tuned rules | LightGBM |
|---|---|---|
| Attacks seen in training, average | 95.9% | 100% |
| Click farm never seen in training | 87.7% | 1.8% |
| Attackers who copy people, average | 21.0% | 30.9% |

The model fails two of three pass lines, alone and combined with rules. Rules and the network cap
have to carry the system; the model is an extra. The website follows that since 2026-12-22: any one
tuned limit holds a free vote, and the model adds to it.

| Website, simulated test contests | Before | Now |
|---|---|---|
| Worst case on an attack type nobody prepared for | 67.6% held | 87.9% held |
| Genuine votes held per contest (of about 1,403) | 14.5 | 19.2 |
| Fake votes counted per contest, attackers who copy people | 512 | 485 |

Each browser gets its own device id, so the two per-device limits never fire on a real visitor.
Live, the page-open limit, the network limits and the model do the work.

A script with human timing, human account ages and a new connection per vote passes everything.

Next for the detector: replace simulated humans with logs from a real sandbox mini-contest.

## What stops a flood, and what does not

A review on 2026-12-22 cast 2,000 counted votes from one machine by sending a new made-up
visitor id each time and claiming to come from a share link. Fixed the same day:

- Visitor id and page-open time are signed cookies issued by the server. The client can no
  longer state its own id, reading time or referrer, and the referrer is out of the model.
- At most 40 free votes per network (IPv4 /24, IPv6 /56) count in 24 hours. The rest wait
  for review. The limit was 20 until a simulated class showed that 20 held genuine votes; 40 is
  about one class. Measured in simulation: 300 patient fresh visitors on one network, 40 counted.
  An IPv6 /48 holds 256 such networks and can be rented by one person, so the block as a whole gets
  five times one network's limit. The same goes for vote packs and entries; staff sign-in counts
  attempts per /48.
- `X-Forwarded-For` is ignored unless the server is started with `--trust-proxy <ip>`. Behind
  a reverse proxy this must be set, or every visitor shares one network and one cap.

- Slow work waits in a short line: one simulated crowd and one uploaded photo at a time, with a few
  requests behind it. Whoever finds the line full is asked to try again, so a flood there cannot use
  up the threads that votes need. Photos over 4 megapixels are refused; the page never sends one.

- Features about the entry being voted for are gone. With them, junk votes sent to a rival got
  the rival's genuine votes held as well. The cost: on attacks never seen in training, the
  model's catch rate at 1% FPR fell from 99.9% to 72.1% (proxy) and 89.4% to 84.8% (card testing).

In the flood test the model and the rules held none of the 1,000; the cap did all the work. Still open:

- An attacker with many networks gets 40 votes from each.
- A group larger than 40 on one network has the rest held until a person releases them. A class
  that comes back the next day, or votes over more than an hour, can also have votes held.
- A stolen card that succeeds early counts, and there is no way yet to withdraw a pack that
  was already counted (a refund or chargeback).
- A free vote within 3 seconds of opening the page is held, also when a real person is that quick.

## Genuine crowds

The model no longer holds a free vote only because its network is busy, if the network looks like
one gathering: about one account per device, and all its activity in 24 hours inside the last hour.
Simulated, same seeds before and after (2026-12-22):

| Crowd | Held before | Held after |
|---|---|---|
| Class rallying (466 free votes) | 121 | 9 |
| Click farm (5,037) | all | all |
| Click farm, a new device id per account (5,037) | all | all |
| Script (779), rotating proxies (661) | all | all |

An earlier version without the one-hour condition let 68% of the second farm through. A farm
that sends everybody within one hour looks like a class, and is then limited only by the cap.

## Rules this repo follows

- No scraping or querying of the live PetFinder.my site or app.
- No competition data is committed. `data/` is ignored.
- Payments are sandbox only.

## Licence

Code is MIT (`LICENSE`). The twelve sample photographs are CC0 or public domain, from Wikimedia Commons;
each one is credited at the foot of the front page. Shelters, owners and stories are invented.
