"""Synthetic transaction log: about 5,000 SIMULATED gifts in the format a payment gateway would export.

    python src/synth_transactions.py            # writes web/data/synthetic_transactions.csv and prints a summary

Needs numpy only. Every row is made up: no payment was processed and no donor, rescuer or listing is real.

How the rows are drawn (seeded, so the file is reproducible):
  * Cards. Each shared campaign card belongs to one of the model's three slow bands (equal shares, as in
    src/funds_model.py) and carries that band's goal at RM 10 a day.
  * Funnel. For each card the reach r, click-through k, donation-page conversion q and average gift g are drawn
    from the same cited triangular ranges as funds_model.FUNNEL. Viewers ~ Poisson(r), visits ~
    Binomial(viewers, k), gifts ~ Binomial(visits, q). Cards are simulated until TARGET_GIFTS gifts succeed.
  * Rail and fee. Each gift uses one of the three rails in funds_model.RAILS with equal shares, and pays that
    rail's published fee, computed exactly as on the campaign page (web/campaign.js, fees()).
  * A campaign stops taking gifts once its goal is reached.

PLACEHOLDERS (no published source; chosen only so the log exercises every column, and labelled as such in the
README): the shape of individual gift sizes (log-normal around the card's average gift), the share of gifts
that add RM 2 for PetFinder.my, the declined and bot-blocked attempts added on top of the funnel's successful
gifts, and the timing of gifts after a card is shared. Successful gifts follow the cited funnel only.
"""
import argparse, csv, hashlib, io, json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import funds_model as fm

SEED = 2027
TARGET_GIFTS = 5000
RAIL_KEYS = {'DuitNow transfer': 'duitnow_qr', 'FPX via toyyibPay': 'fpx', 'PayPal Malaysia': 'card'}
MIN_SEN, MAX_SEN, TIP_SEN = 100, 100_000, 200      # the campaign page's simulated limits: RM 1 to RM 1,000; RM 2 tip
# --- placeholders, not sourced ---
PLACEHOLDER_GIFT_SIGMA = 0.6        # log-normal spread of single gifts around the card's average gift
PLACEHOLDER_TIP_SHARE = 0.20        # gifts that add RM 2 for PetFinder.my
PLACEHOLDER_DECLINE_RATE = 0.05     # declined attempts per successful gift
PLACEHOLDER_BOT_RATE = 0.01         # bot attempts caught by the hidden field, per successful gift
PLACEHOLDER_DELAY_DAYS = 3.0        # mean days between sharing a card and a gift (exponential)
DECLINE_REASONS = {'duitnow_qr': 'declined_in_banking_app', 'fpx': 'insufficient_funds', 'card': 'card_declined'}
START = datetime(2027, 1, 1, tzinfo=timezone.utc)
COLUMNS = ['txn_id', 'created_at', 'campaign_id', 'band', 'goal_rm', 'method', 'status', 'reason', 'amount_rm',
           'tip_petfinder_rm', 'fee_rm', 'net_rescuer_rm', 'net_petfinder_rm', 'campaign_raised_rm', 'simulated']


def fees(pct_milli, fixed_sen, gift_sen, tip_sen):
    """Same arithmetic as fees() in web/campaign.js: whole sen, percentage rounded half up, fixed part once."""
    part = lambda sen: (sen * pct_milli + 500) // 1000
    fee = min(gift_sen, part(gift_sen) + fixed_sen)
    tip_fee = min(tip_sen, part(tip_sen))
    return fee, gift_sen - fee, tip_fee, tip_sen - tip_fee


def generate(probs, target=TARGET_GIFTS, seed=SEED):
    rng = np.random.default_rng(seed)
    slow, s = fm.slow_bands(probs)
    rails = [(RAIL_KEYS[name], round(pct * 1000), round(fix * 100)) for name, (pct, fix, _) in fm.RAILS.items()]
    tri = lambda k: rng.triangular(fm.FUNNEL[k]['low'], fm.FUNNEL[k]['base'], fm.FUNNEL[k]['high'])
    rm = lambda sen: f'{sen / 100:.2f}'
    rows, cards, cards_with_gift, viewers_all, visits_all, ok = [], 0, 0, 0, 0, 0
    while ok < target:
        cards += 1
        band = slow[rng.integers(0, len(slow))]
        r, k, q, g = tri('r'), tri('k'), tri('q'), tri('g')
        viewers = rng.poisson(r); visits = rng.binomial(viewers, k); gifts = rng.binomial(visits, q)
        viewers_all += viewers; visits_all += visits
        if gifts == 0:
            continue
        cards_with_gift += 1
        cid, goal_sen, raised = f'SYN-C{cards:06d}', band['goal'] * 100, 0
        shared = START + timedelta(seconds=float(rng.uniform(0, 365 * 86400)))
        delays = np.sort(rng.exponential(PLACEHOLDER_DELAY_DAYS, gifts))     # gifts in time order, so the running total is right
        for delay in delays:
            if raised >= goal_sen or ok >= target:
                break
            method, milli, fixed = rails[rng.integers(0, len(rails))]
            mu = np.log(g) - PLACEHOLDER_GIFT_SIGMA ** 2 / 2          # log-normal with mean g
            gift = int(np.clip(round(float(rng.lognormal(mu, PLACEHOLDER_GIFT_SIGMA))) * 100, MIN_SEN, MAX_SEN))
            tip = TIP_SEN if rng.random() < PLACEHOLDER_TIP_SHARE else 0
            when = shared + timedelta(days=float(delay))
            base = dict(campaign_id=cid, band=band['band'], goal_rm=band['goal'], method=method, simulated=1)
            for rate, status, reason in ((PLACEHOLDER_DECLINE_RATE, 'declined', DECLINE_REASONS[method]),
                                         (PLACEHOLDER_BOT_RATE, 'blocked', 'hidden_field_filled')):
                if rng.random() < rate:     # an extra failed attempt shortly before the gift; nothing is charged
                    rows.append(dict(base, created_at=when - timedelta(seconds=float(rng.uniform(20, 300))), status=status,
                                     reason=reason, amount_rm=rm(gift), tip_petfinder_rm=rm(tip), fee_rm=rm(0),
                                     net_rescuer_rm=rm(0), net_petfinder_rm=rm(0), campaign_raised_rm=rm(raised)))
            fee, net, tip_fee, tip_net = fees(milli, fixed, gift, tip)
            raised += gift; ok += 1
            rows.append(dict(base, created_at=when, status='succeeded', reason='', amount_rm=rm(gift), tip_petfinder_rm=rm(tip),
                             fee_rm=rm(fee + tip_fee), net_rescuer_rm=rm(net), net_petfinder_rm=rm(tip_net),
                             campaign_raised_rm=rm(raised)))
    rows.sort(key=lambda r: (r['created_at'], r['campaign_id']))
    for i, r in enumerate(rows, 1):
        r['txn_id'] = f'SYN-T{i:06d}'
        r['created_at'] = r['created_at'].strftime('%Y-%m-%dT%H:%M:%SZ')
    return rows, dict(cards=cards, cards_with_gift=cards_with_gift, viewers=int(viewers_all), visits=int(visits_all), s=s)


def summary(rows, st, probs):
    okr = [r for r in rows if r['status'] == 'succeeded']
    f = lambda k, rs=okr: sum(float(r[k]) for r in rs)
    gross, net = f('amount_rm'), f('net_rescuer_rm')
    slow, s = fm.slow_bands(probs)
    mc, _ = fm.monte_carlo([b['goal'] for b in slow], s)
    c_mean = sum(fm.FUNNEL['c'][e] for e in ('low', 'base', 'high')) / 3
    model_net_per_card = float(mc.mean()) / (fm.N_USERS * fm.L_LISTINGS * s * c_mean)
    cards_per_1000 = fm.N_USERS * fm.L_LISTINGS * s * c_mean
    out = dict(rows=len(rows), succeeded=len(okr), declined=sum(r['status'] == 'declined' for r in rows),
               blocked=sum(r['status'] == 'blocked' for r in rows), cards=st['cards'], cards_with_gift=st['cards_with_gift'],
               gifts_per_card=len(okr) / st['cards'], click_rate=st['visits'] / st['viewers'], conversion=len(okr) / st['visits'],
               mean_gift_rm=gross / len(okr), gross_rm=gross, fees_rm=f('fee_rm'), net_rescuer_rm=net,
               net_petfinder_rm=f('net_petfinder_rm'), net_per_card_rm=net / st['cards'],
               model_net_per_card_rm=model_net_per_card, rescuer_months_at_1000=st['cards'] / cards_per_1000,
               by_method={m: sum(r['method'] == m for r in okr) for m in RAIL_KEYS.values()})
    return out


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=str(root / 'web/data/synthetic_transactions.csv'))
    ap.add_argument('--meta', default=str(root / 'web/model/adoption_meta.json'))
    a = ap.parse_args()
    probs = json.loads(Path(a.meta).read_text())['calibration']['probs']
    rows, st = generate(probs)
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, lineterminator='\n'); w.writeheader(); w.writerows(rows)
    data = buf.getvalue().encode()
    Path(a.out).write_bytes(data)
    sm = summary(rows, st, probs)
    print(f"Wrote {a.out}: {sm['rows']:,} rows, {len(data):,} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}")
    print(f"  succeeded {sm['succeeded']:,} | declined {sm['declined']} | blocked {sm['blocked']} (the last two are placeholders)")
    print(f"  shared cards simulated: {sm['cards']:,} ({sm['cards_with_gift']:,} received a gift); {sm['gifts_per_card']:.3f} gifts per card")
    print(f"  realised click-through {sm['click_rate']:.2%}, donation-page conversion {sm['conversion']:.2%}, mean gift RM {sm['mean_gift_rm']:.2f}")
    print(f"  gross RM {sm['gross_rm']:,.2f} | fees RM {sm['fees_rm']:,.2f} | net to rescuers RM {sm['net_rescuer_rm']:,.2f} | net to PetFinder.my RM {sm['net_petfinder_rm']:,.2f}")
    print(f"  by rail: {sm['by_method']}")
    print(f"  check against src/funds_model.py: net per shared card RM {sm['net_per_card_rm']:.2f} here vs RM {sm['model_net_per_card_rm']:.2f} "
          f"(Monte Carlo mean / cards per 1,000 rescuers at the mean card rate)")
    print(f"  scale: {sm['cards']:,} cards are about {sm['rescuer_months_at_1000']:,.0f} months of 1,000 active rescuers, "
          f"so this file is a format and analysis sample, not a traffic forecast")
