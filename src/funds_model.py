"""Expected funds raised vs operating cost, per 1,000 monthly active rescuers.

    python src/funds_model.py                 # prints every table used in docs/writeup.md
    python src/funds_model.py --json out.json # also writes parameters, sources and results

Needs numpy only. The slow-band shares and fundraising goals come from the shipped out-of-fold
calibration (web/model/adoption_meta.json). Every funnel parameter is a published figure, cited in
SOURCES with its URL and the number quoted. Nothing here is a measurement of HomeSooner itself: no
card has been tested with real donors, so the result is a planning estimate, not a forecast.

Model, per month and per 1,000 active rescuers (each checks L listings):
    RM = 1000 x L x s x c x E_goal[min(goal, r x k x q x g)] x (1 - fee% - fee_fixed / g)
    s  share of listings in the slow bands (the model's three weakest bands)
    c  share of those listings for which the rescuer makes and shares the campaign card
    r  people who see one shared card
    k  share of viewers who open the donation link
    q  share of donation-page visits that end in a gift
    g  average gift in RM; fees are charged per gift by the rescuer's payment rail
The Monte Carlo draws each of c, r, k, q, g from a triangular(low, base, high) distribution and the
payment rail uniformly from three rails (an assumption: equal shares), so the spread is uncertainty
about the parameters, not month-to-month noise.

Conservative choices, all labelled: only the three weakest bands count (the app opens the fund from
30% still waiting, which is four bands); L = 1; one share per card; goals are per pet at the app's
default RM 10 a day (more pets or a vet bill only raise a goal, and at these reach levels the goal
never binds); funds raised by cards for faster bands are ignored. Funds raised are not shown to be
additional to what rescuers would raise without HomeSooner.
"""
import argparse, json
from pathlib import Path
import numpy as np

# --- core start (the notebook copies everything between these markers) ---
SOURCES = {
    'nng': ('https://www.nngroup.com/articles/participation-inequality/',
            'Nielsen 2006, 90-9-1 rule: 90% of users never contribute, 9% contribute a little, 1% a lot (so ~10% contribute)'),
    'userpilot': ('https://userpilot.com/saas-product-metrics/',
                  'Userpilot benchmark of 181 B2B SaaS companies: median core feature adoption 16.5%, average 24.5%'),
    'pew2014': ('https://www.pewresearch.org/short-reads/2014/02/03/what-people-like-dislike-about-facebook/',
                'Pew 2014: adult Facebook users have a median of 200 friends and a mean of 338'),
    'pew2015': ('https://www.pewresearch.org/internet/2015/01/09/social-media-update-2014/',
                'Pew Social Media Update 2014: median of 155 Facebook friends'),
    'bernstein': ('https://doi.org/10.1145/2470654.2470658',
                  'Bernstein et al., CHI 2013: a post reaches 35% of the poster\'s friends; 61% are reached over a month'),
    'mr_email': ('https://mrbenchmarks.com/email-messaging/',
                 'M+R Benchmarks 2026 (2025 data): fundraising email click-through 0.59%; advocacy email click-through 2.3%'),
    'mr_web': ('https://mrbenchmarks.com/website-performance/',
               'M+R Benchmarks 2026: 11% of desktop and 8% of mobile visits to a main donation page give; small nonprofits 4% on mobile'),
    'classy': ('https://www.philanthropy.com/news/new-fundraising-report-includes-info-on-gofundme-crowdfunding-campaigns/',
               'Classy 2023 (via Chronicle of Philanthropy): 13.4% of visitors arriving from Facebook completed a donation'),
    'rakyat': ('https://www.therakyatpost.com/news/malaysia/2026/06/25/watch-malaysians-raised-rm3884-in-three-hours-for-a-stray-cat-with-maggots-eating-its-face/',
               'The Rakyat Post, 25 Jun 2026: a Malaysian Facebook drive for a stray cat raised RM3,884; gifts ranged from RM5 to RM50'),
    'skolafund': ('https://www.malaymail.com/news/malaysia/2018/06/15/feeling-generous-this-aidilfitri-skolafund-could-use-your-help/1642163',
                  'Malay Mail, 15 Jun 2018: Skolafund raised RM128,612 from 3,896 backers (RM33.0 per backer)'),
    'duitnow': ('https://duitnow.my/Transfer/index.html',
                'PayNet: DuitNow is free for consumers to send and receive up to RM5,000'),
    'toyyibpay': ('https://www.toyyibpay.com/pricing-plans/',
                  'toyyibPay Standard plan: FPX RM1.00 per transaction (B2C)'),
    'paypal': ('https://www.paypal.com/my/business/paypal-business-fees',
               'PayPal Malaysia: domestic receipts 3.90% plus a fixed fee of MYR 2.00'),
    'fx': ('https://www.bernama.com/en/market/news.php?id=2648167',
           'Bernama, 15 Dec 2026: the US dollar-ringgit rate closed at RM4.1742'),
    'cdn_us': ('https://aws.amazon.com/blogs/networking-and-content-delivery/implementing-granular-cost-analysis-for-multi-tenant-cloudfront-distributions/',
               'Amazon CloudFront: first 10 TB of data transfer out at $0.085 per GB (United States, Mexico, Canada)'),
    'cdn_apac': ('https://aws.amazon.com/about-aws/whats-new/2021/05/cloudfront-price-cut-india-apac/',
                 'Amazon CloudFront: $0.120 per GB for the first 10 TB in Asia Pacific (Hong Kong, Indonesia, Philippines, Singapore, ...)'),
    'ghpages': ('https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits',
                'GitHub Pages: soft bandwidth limit of 100 GB per month'),
}

# (low, base, high) of a triangular distribution; base is the mode. Every end point is a cited figure.
FUNNEL = {
    'c': dict(label='card made and shared, per slow-band listing', low=0.10, base=0.165, high=0.245,
              why='low: ~10% of users ever contribute (nng); base/high: median/average core-feature adoption (userpilot)'),
    'r': dict(label='people who see one shared card', low=155 * 0.35, base=200 * 0.35, high=338 * 0.61,
              why='friends (low: median 155, pew2015; base: median 200, high: mean 338, pew2014) x share who see it '
                  '(35% per post; high: 61% over a month of re-posting, bernstein)'),
    'k': dict(label='viewers who open the donation link', low=0.0059, base=0.0059, high=0.023,
              why='low/base: fundraising-email click-through 0.59%, high: advocacy-email click-through 2.3% (mr_email); '
                  'a stranger\'s mass email is a conservative stand-in for a friend\'s post'),
    'q': dict(label='donation-page visits that give', low=0.04, base=0.08, high=0.134,
              why='small nonprofits on mobile 4%, all mobile 8% (mr_web); Facebook-referred 13.4% (classy)'),
    'g': dict(label='average gift (RM)', low=5.0, base=33.0, high=50.0,
              why='Malaysian gifts of RM5 to RM50 (rakyat); RM33.0 per backer (skolafund)'),
}
RAILS = {  # fee per gift: (share of the gift, fixed RM, source)
    'DuitNow transfer': (0.0, 0.0, 'duitnow'),
    'FPX via toyyibPay': (0.0, 1.00, 'toyyibpay'),
    'PayPal Malaysia': (0.039, 2.00, 'paypal'),
}
BASE_RAIL, LOW_RAIL, HIGH_RAIL = 'FPX via toyyibPay', 'PayPal Malaysia', 'DuitNow transfer'
L_LISTINGS = 1.0        # listings checked per monthly active rescuer: the median rescuer in the training data lists one pet
DAILY_COST_RM = 10.0    # the app's default daily care cost
SLOW_P_NOT100 = 0.40    # slow bands: P(not adopted within 100 days) of at least 40% (the three weakest bands)
RM_PER_USD = 4.1742     # fx
USD_PER_GB = 0.085      # cdn_us; worst case if the files moved to a paid CDN
USD_PER_GB_APAC = 0.120 # cdn_apac
PAGES_SOFT_GB = 100.0   # ghpages
CLIP_MB = 63.642858     # vision_model_q4.onnx, served by the Hugging Face CDN
CAMPAIGN_PAGE_MB = 0.5  # ASSUMPTION: upper bound for one donor visit to the static campaign page
N_USERS, N_DRAWS, SEED = 1000, 10_000, 2027


def slow_bands(probs, daily_cost=DAILY_COST_RM):
    """Slow bands, their share of listings and the app's goal for each (same formula as web/predict.js)."""
    rows = []
    for b, p in enumerate(probs):
        min_days = p[1] * 4 + p[2] * 19 + p[3] * 60 + p[4] * 100     # lower bound on days in care
        days = max(1, round(min_days))
        rows.append(dict(band=b + 1, p_not100=p[4], days=days, goal=round(days * daily_cost / 10) * 10))
    slow = [r for r in rows if r['p_not100'] >= SLOW_P_NOT100]
    return slow, len(slow) / len(rows)          # bands are deciles of out-of-fold scores: 10% of listings each


def funds(c, r, k, q, g, fee_pct, fee_fixed, goals, s, n=N_USERS, L=L_LISTINGS):
    """Net RM per month raised by n active rescuers. Arguments may be arrays (one value per draw)."""
    raise_per_card = np.asarray(r * k * q * g, dtype=float)
    capped = np.minimum(np.asarray(goals, dtype=float)[None, :], raise_per_card.reshape(-1, 1)).mean(axis=1)
    net = capped * (1 - fee_pct - fee_fixed / np.asarray(g, dtype=float))
    out = n * L * s * np.asarray(c, dtype=float) * net
    return out if out.size > 1 else float(out[0])


def point(which, goals, s):
    v = {k: p[which] for k, p in FUNNEL.items()}
    pct, fix, _ = RAILS[{'low': LOW_RAIL, 'base': BASE_RAIL, 'high': HIGH_RAIL}[which]]
    return funds(v['c'], v['r'], v['k'], v['q'], v['g'], pct, fix, goals, s)


def monte_carlo(goals, s, draws=N_DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    v = {k: rng.triangular(p['low'], p['base'], p['high'], draws) for k, p in FUNNEL.items()}
    rail = rng.integers(0, len(RAILS), draws)
    pct = np.array([x[0] for x in RAILS.values()])[rail]
    fix = np.array([x[1] for x in RAILS.values()])[rail]
    return funds(v['c'], v['r'], v['k'], v['q'], v['g'], pct, fix, goals, s), v


def tornado(goals, s):
    base = {k: p['base'] for k, p in FUNNEL.items()}
    bpct, bfix, _ = RAILS[BASE_RAIL]
    rows = []
    for name, p in FUNNEL.items():
        lo, hi = (funds(**{**base, name: p[e]}, fee_pct=bpct, fee_fixed=bfix, goals=goals, s=s) for e in ('low', 'high'))
        rows.append((name, p['label'], lo, hi))
    lo = funds(**base, fee_pct=RAILS[LOW_RAIL][0], fee_fixed=RAILS[LOW_RAIL][1], goals=goals, s=s)
    hi = funds(**base, fee_pct=RAILS[HIGH_RAIL][0], fee_fixed=RAILS[HIGH_RAIL][1], goals=goals, s=s)
    rows.append(('fee', 'payment rail (PayPal ... DuitNow)', lo, hi))
    return sorted(rows, key=lambda t: -abs(t[3] - t[2]))


def costs(first_visit_mb, returning_mb=0.0, monthly_cards=0.0, viewers=0.0, click=0.0):
    """USD per month per 1,000 active users. Decimal units: 1,000 users x X MB = X GB."""
    donor_visits = monthly_cards * viewers * click
    donor_gb = donor_visits * CAMPAIGN_PAGE_MB / 1000
    return dict(new_gb=first_visit_mb, returning_gb=returning_mb, donor_visits=donor_visits, donor_gb=donor_gb,
                actual_usd=0.0,
                paid_new_usd=(first_visit_mb + donor_gb) * USD_PER_GB,
                paid_new_usd_apac=(first_visit_mb + donor_gb) * USD_PER_GB_APAC,
                paid_returning_usd=(returning_mb + donor_gb) * USD_PER_GB,
                pages_new_users_per_month=PAGES_SOFT_GB * 1000 / (first_visit_mb - CLIP_MB))


def report(probs, first_visit_mb, out_json=None):
    slow, s = slow_bands(probs)
    goals = [b['goal'] for b in slow]
    print(f'Slow bands (P(not adopted in 100 days) >= {SLOW_P_NOT100:.0%}): s = {s:.0%} of listings')
    for b in slow:
        print(f"  band {b['band']:2d}: P(not in 100 d) {b['p_not100']:.1%}, at least {b['days']} days, goal at RM {DAILY_COST_RM:.0f}/day = RM {b['goal']}")
    print('\nFunnel parameters (triangular low / base / high):')
    for k, p in FUNNEL.items():
        f = '{:.1%}' if p['high'] < 1 else '{:.0f}'
        print(f"  {k}  {p['label']:46s} {f.format(p['low']):>6} {f.format(p['base']):>6} {f.format(p['high']):>6}   {p['why']}")
    for name, (pct, fix, src) in RAILS.items():
        print(f"  fee  {name:45s} {pct:.1%} + RM {fix:.2f} per gift ({src})")
    print(f"  L  listings per active rescuer per month = {L_LISTINGS:g} (training data: median rescuer lists one pet)")

    sc = {w: point(w, goals, s) for w in ('low', 'base', 'high')}
    mc, v = monte_carlo(goals, s)
    p10, p50, p90 = np.percentile(mc, [10, 50, 90])
    per_card = FUNNEL['r']['base'] * FUNNEL['k']['base'] * FUNNEL['q']['base'] * FUNNEL['g']['base']
    print(f"\nExpected funds, RM per month per {N_USERS:,} active rescuers (net of payment fees)")
    print(f"  scenarios: low RM {sc['low']:.1f} | base RM {sc['base']:.1f} | high RM {sc['high']:.0f}")
    print(f"  Monte Carlo, {N_DRAWS:,} draws: P10 RM {p10:.0f} | P50 RM {p50:.0f} | P90 RM {p90:.0f} | mean RM {mc.mean():.0f}")
    print(f"  in USD at RM {RM_PER_USD}/USD: P10 ${p10 / RM_PER_USD:.0f} | P50 ${p50 / RM_PER_USD:.0f} | P90 ${p90 / RM_PER_USD:.0f}")
    print(f"  base raise per shared card RM {per_card:.2f} = {per_card / np.mean(goals):.1%} of the average goal; "
          f"the goal cap binds in {np.mean(v['r'] * v['k'] * v['q'] * v['g'] >= min(goals)):.0%} of draws")

    print('\nSensitivity (one parameter from low to high, others at base), largest swing first:')
    tor = tornado(goals, s)
    for name, label, lo, hi in tor:
        print(f"  {name:4s} {label:46s} RM {lo:7.1f} -> RM {hi:7.1f}   (x{hi / lo:.1f})")

    cards = N_USERS * L_LISTINGS * s * FUNNEL['c']['base']
    cst = costs(first_visit_mb, 0.0, cards, FUNNEL['r']['base'], FUNNEL['k']['base'])
    cost_rm = cst['paid_new_usd'] * RM_PER_USD
    net_gift = FUNNEL['g']['base'] - RAILS[BASE_RAIL][1]
    print(f"\nOperating cost per month per {N_USERS:,} active users (decimal GB)")
    print(f"  inference: $0 (runs on the user's device)")
    print(f"  as deployed (GitHub Pages + Hugging Face CDN): $0.00 for new and returning users")
    print(f"  worst case, paid CDN at ${USD_PER_GB}/GB: new users {cst['new_gb']:.1f} GB = ${cst['paid_new_usd']:.2f}"
          f" (${cst['paid_new_usd_apac']:.2f} at the Asia-Pacific ${USD_PER_GB_APAC}/GB); returning users ~0 GB (browser cache) = ${cst['paid_returning_usd']:.2f}")
    print(f"  donor visits to campaign pages: ~{cst['donor_visits']:.0f} x <= {CAMPAIGN_PAGE_MB} MB = {cst['donor_gb'] * 1000:.0f} MB (included above)")
    print(f"  GitHub Pages soft limit {PAGES_SOFT_GB:.0f} GB/month covers ~{cst['pages_new_users_per_month']:,.0f} new users/month (CLIP is not served from Pages)")
    print(f"\nFunds vs cost (worst case: every user new, paid CDN = RM {cost_rm:.1f}/month)")
    print(f"  ratio funds/cost: P10 {p10 / cost_rm:.1f}x | P50 {p50 / cost_rm:.1f}x | P90 {p90 / cost_rm:.1f}x; "
          f"P(funds > cost) = {np.mean(mc > cost_rm):.0%}")
    print(f"  break-even: RM {cost_rm:.1f} = {cost_rm / net_gift:.1f} gifts of RM {FUNNEL['g']['base']:.0f} per {N_USERS:,} users per month; as deployed ($0) any gift is above cost")

    res = dict(slow_bands=slow, s=s, scenarios=sc, mc=dict(p10=p10, p50=p50, p90=p90, mean=float(mc.mean())),
               tornado=[dict(param=n, label=l, low=lo, high=hi) for n, l, lo, hi in tor], costs=cst,
               cost_rm_worst=cost_rm, ratio_p50=p50 / cost_rm, p_funds_gt_cost=float(np.mean(mc > cost_rm)))
    if out_json:
        Path(out_json).write_text(json.dumps(dict(
            note='Planning estimate from cited public benchmarks; no HomeSooner card has been tested with real donors.',
            params=FUNNEL, rails={k: dict(fee_share=a, fee_fixed_rm=b, source=c) for k, (a, b, c) in RAILS.items()},
            constants=dict(L=L_LISTINGS, daily_cost_rm=DAILY_COST_RM, rm_per_usd=RM_PER_USD, usd_per_gb=USD_PER_GB,
                           usd_per_gb_apac=USD_PER_GB_APAC, campaign_page_mb_assumed=CAMPAIGN_PAGE_MB),
            sources={k: dict(url=u, figure=t) for k, (u, t) in SOURCES.items()},
            results=res), indent=1, default=float) + '\n')
    return res
# --- core end ---


def first_visit_mb(web):
    """Bytes a rescuer's first visit can download: every file the app (index.html) can fetch, plus the CLIP
    model from the Hugging Face CDN. An upper bound. Not counted: licence texts, npm files, and the donor-facing
    campaign page with its sample transaction log, which the app never loads (a donor visit is DONOR_MB)."""
    skip = {'package.json', 'package-lock.json', 'campaign.html', 'campaign.js', 'campaign.css', 'synthetic_transactions.csv'}
    files = [f for f in web.rglob('*') if f.is_file() and f.name not in skip and f.suffix != '.txt'
             and 'node_modules' not in f.parts and f.name != 'vision_model_q4.onnx']   # CLIP is counted once, below
    return sum(f.stat().st_size for f in files) / 1e6 + CLIP_MB


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--meta', default=str(Path(__file__).resolve().parent.parent / 'web/model/adoption_meta.json'))
    ap.add_argument('--json', default=None, help='write parameters, sources and results to this file')
    a = ap.parse_args()
    meta = json.loads(Path(a.meta).read_text())
    mb = first_visit_mb(Path(a.meta).resolve().parent.parent)
    print(f'First visit: {mb:.2f} MB (every file the app can fetch under web/ plus the CLIP model)\n')
    report(meta['calibration']['probs'], mb, a.json)
    print('\nSources:')
    for k, (u, t) in SOURCES.items():
        print(f'  [{k}] {t}\n        {u}')
