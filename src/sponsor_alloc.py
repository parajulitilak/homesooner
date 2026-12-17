"""Sponsor pool: does need-based allocation by the model send money to the pets that really wait longest?

Validated on rescuer-grouped out-of-fold predictions, so no pet is ranked by a model that saw its rescuer.
A sponsor's budget pays a fixed grant (GRANT_DAYS of care) for a fixed share of pets. Four ways to choose them:

  model   highest P(still waiting after 100 days) x expected days in care (the app's own outcome bands,
          fitted on other rescuers; ties broken by the raw model score)
  age     oldest pets first (a sensible rule of thumb that needs no model; ties in random order)
  random  random order; the data has no listing date, so "first come, first served" is modelled the same way
  oracle  pets that really waited more than 100 days first (upper bound, not achievable)

Metrics: the share of the budget that reached pets which really waited more than 100 days, and the days of
real care the grants paid for (a grant is used up to the pet's real stay; class midpoints 0, 4, 19, 60 days and
100 for "not adopted in 100 days", the same lower bound the app uses). Confidence intervals resample whole
rescuers. The fairness table shows, per species and state, each group's share of the grants and how many of its
truly long-stay pets were funded.

Usage (the notebook runs the same code and writes the same file):
    python src/sponsor_alloc.py --oof nb_out/oof_predictions.csv \
        --train data/raw/petfinder-adoption-prediction/train/train.csv --out docs/sponsor_alloc.json
The out-of-fold file holds one row per listing and is never committed.
"""
import argparse, json, os
import numpy as np
import pandas as pd

# --- core start (copied into the notebook) ---
MID_DAYS = np.array([0, 4, 19, 60, 100.0])   # lower-bound days in care per AdoptionSpeed class (web/predict.js)
GRANT_DAYS = 60                              # one grant = 60 days of care (RM 600 at the app's default RM 10 a day)
BUDGET_SHARES = (0.05, 0.10, 0.20, 0.30)     # the budget pays one grant for this share of pets
HEADLINE_SHARE = 0.10
POLICIES = ('model', 'age', 'random', 'oracle')


def policy_orders(priority, score, age, y, rng):
    """Funding order (best first) under each policy. Ties are broken at random, except model ties (raw score)."""
    n = len(y); r = rng.permutation(n)
    return dict(model=np.lexsort((-score, -priority)),           # priority, then the raw score (higher = slower)
                age=r[np.argsort(-age[r], kind='stable')],
                random=r,
                oracle=r[np.argsort(-(y[r] == 4).astype(float), kind='stable')])


def alloc_metrics(order, y, share):
    """Fund the first share of pets in order. Returns (share of RM to pets that waited >100 days,
    share of granted care-days that paid for real days in care, care-days covered per 1,000 pets listed)."""
    k = max(1, int(round(share * len(y)))); f = order[:k]
    used = np.minimum(GRANT_DAYS, MID_DAYS[y[f].astype(int)])
    return float((y[f] == 4).mean()), float(used.sum() / (k * GRANT_DAYS)), float(used.sum() / len(y) * 1000)


def evaluate(priority, score, age, y, groups, n_boot=1000, seed=2027):
    """Point estimates on all pets and rescuer-clustered bootstrap intervals, for every policy and budget."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    orders = policy_orders(priority, score, age, y, rng)
    point = {p: {s: alloc_metrics(orders[p], y, s) for s in BUDGET_SHARES} for p in POLICIES}
    codes, uniq = pd.factorize(groups)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    boot = {p: {s: [] for s in BUDGET_SHARES} for p in POLICIES}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        ob = policy_orders(priority[idx], score[idx], age[idx], y[idx], rng)
        for p in POLICIES:
            for s in BUDGET_SHARES:
                boot[p][s].append(alloc_metrics(ob[p], y[idx], s))
    boot = {p: {s: np.array(v) for s, v in d.items()} for p, d in boot.items()}
    return orders, point, boot


def summarise(point, boot, base_rate):
    names = ('share_rm_to_long_stay', 'share_of_grant_days_used', 'care_days_per_1000_listed')
    out = dict(grant_days=GRANT_DAYS, base_rate_long_stay=base_rate, budgets={})
    for s in BUDGET_SHARES:
        row = {}
        for p in POLICIES:
            lo, hi = np.percentile(boot[p][s], [2.5, 97.5], axis=0)
            row[p] = {n: dict(value=round(point[p][s][j], 4), ci95=[round(float(lo[j]), 4), round(float(hi[j]), 4)])
                      for j, n in enumerate(names)}
        for other in ('age', 'random'):
            d = boot['model'][s] - boot[other][s]; lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
            row[f'model_minus_{other}'] = {
                n: dict(value=round(point['model'][s][j] - point[other][s][j], 4), ci95=[round(float(lo[j]), 4), round(float(hi[j]), 4)],
                        share_of_bootstraps_model_better=round(float((d[:, j] > 0).mean()), 4)) for j, n in enumerate(names)}
        out['budgets'][f'{s:.2f}'] = row
    return out


def fairness(orders, y, groups_by, share=HEADLINE_SHARE):
    """Per group: share of all pets, of truly long-stay pets, of grants under each policy, and the share of the
    group's truly long-stay pets that were funded (model and age rule)."""
    y = np.asarray(y).astype(int); k = max(1, int(round(share * len(y)))); rows = []
    funded = {p: np.zeros(len(y), bool) for p in ('model', 'age')}
    for p in funded: funded[p][orders[p][:k]] = True
    for gname, labels in groups_by.items():
        labels = np.asarray(labels)
        for lv in pd.unique(labels):
            m = labels == lv; long = m & (y == 4)
            rows.append(dict(group=gname, level=str(lv), pets=int(m.sum()), share_of_pets=round(float(m.mean()), 4),
                             share_of_long_stay_pets=round(float(long.sum() / (y == 4).sum()), 4),
                             long_stay_rate=round(float((y[m] == 4).mean()), 4),
                             share_of_grants_model=round(float(funded['model'][m].sum() / k), 4),
                             share_of_grants_age=round(float(funded['age'][m].sum() / k), 4),
                             long_stay_pets_funded_model=round(float(funded['model'][long].mean()) if long.any() else float('nan'), 4),
                             long_stay_pets_funded_age=round(float(funded['age'][long].mean()) if long.any() else float('nan'), 4)))
    return rows
# --- core end ---


def state_groups(state_ids, state_names, min_pets=300):
    """State names, with states holding fewer than min_pets listings pooled as 'other states'."""
    s = pd.Series(state_ids).map(state_names).fillna('unknown')
    small = s.map(s.value_counts()) < min_pets
    return s.where(~small, 'other states').values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', required=True, help='CSV with PetID, score, p_not100, exp_days (grouped out of fold)')
    ap.add_argument('--train', required=True)
    ap.add_argument('--out', default='docs/sponsor_alloc.json')
    ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    ad = pd.read_csv(a.train); oof = pd.read_csv(a.oof).set_index('PetID').loc[ad.PetID]
    y = ad.AdoptionSpeed.values
    orders, point, boot = evaluate((oof.p_not100 * oof.exp_days).values, oof.score.values, ad.Age.values.astype(float),
                                   y, ad.RescuerID.values, n_boot=a.boot)
    out = summarise(point, boot, float((y == 4).mean()))
    labels = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(a.train)), 'StateLabels.csv'))
    names = dict(zip(labels.StateID, labels.StateName))
    out['fairness_at_headline_budget'] = fairness(orders, y, {'species': np.where(ad.Type.values == 1, 'dog', 'cat'),
                                                              'state': state_groups(ad.State.values, names)})
    out['headline_budget_share'] = HEADLINE_SHARE
    out['n_pets'] = int(len(y)); out['n_rescuers'] = int(ad.RescuerID.nunique()); out['bootstrap_replicates'] = a.boot
    json.dump(out, open(a.out, 'w'), indent=1)
    h = out['budgets'][f'{HEADLINE_SHARE:.2f}']
    for p in POLICIES:
        v = h[p]['share_rm_to_long_stay']
        print(f"{p:7s} share of RM to pets that waited >100 days: {v['value']:.1%}  (95% CI {v['ci95'][0]:.1%} to {v['ci95'][1]:.1%})")
    d = h['model_minus_age']['share_rm_to_long_stay']
    print(f"model minus age rule: {d['value']:+.1%}  (95% CI {d['ci95'][0]:+.1%} to {d['ci95'][1]:+.1%})")


if __name__ == '__main__':
    main()
