# HomeSooner: predicting which rescue pets will need long-stay funding, in the browser

**Live demo:** https://parajulitilak.github.io/homesooner/ · **Notebook:** https://www.kaggle.com/code/parajulitilaks/homesooner-in-browser-adoption-model · **Code:** https://github.com/parajulitilak/homesooner

HomeSooner predicts which PetFinder.my pets will wait longest for a home, sizes an honest ask for their care,
and coaches the listing so they wait less, in the browser at about $0 per 1,000 users.

## The problem

About 28% of pets listed on PetFinder.my are not adopted within 100 days. Most rescuers are volunteers who
learn a listing is weak only after weeks of silence, while food and vet bills mount.

## What the user sees

1. **Photos and the short form** PetFinder.my already asks for. Images that are not a dog or cat are
   refused.
2. **Listing strength** from 0 to 100, with calibrated odds of adoption within a month and of still waiting after 100 days.
3. **Fixes ranked by the model's what-if prediction**: associations learned from past listings, not measured
   causal effects.
4. **Best cover photo**, ranked among the pet's own photos.
5. **Long-stay fund**, open by default when at least 30% of similar listings were still waiting after 100
   days. The goal is expected days in care × daily cost × pets, plus an optional one-off vet bill with
   its purpose printed. One pet in the three weakest bands (44% to 69%
   still waiting) gets RM 610 to RM 800 at RM 10 a day. The rescuer gets a card (cover photo, listing ID,
   donation link, campaign-page QR code), share text in English, Malay and Chinese, and later a progress or
   "adopted" card.

**Safeguards.** The goal is computed, never typed, and capped (RM 100 a day per pet, 100 days, RM 5,000 vet
bill). Donation links must be https, a numeric DuitNow ID or a +60 number; short links and lookalikes of
PetFinder.my, SPCA or payment brands are rejected. Names and notes carrying payment details are refused.

## Who pays and how money moves

Donors see the card on WhatsApp, Facebook or Instagram and give through the rescuer's own DuitNow, FPX,
PayPal or bank page. HomeSooner never holds funds, takes no cut and needs no accounts. A **sponsor pool page**
splits a sponsor's budget (a pet-food brand or a vet) by need, with a floor and a cap.

## What is simulated

No payment is processed anywhere. On the campaign page, "Give via the rescuer's link" opens the rescuer's
real page; the "Test donation (SIMULATED)" checkout moves no money, shows fees and a receipt, and keeps
progress on that device. "Raised so far" is typed by the rescuer and labelled unverified. The 5,000-gift
transaction log, the demo listing ID, and the sponsor page's 24 pets and checkout are synthetic.

## Data and validation

LightGBM predicts AdoptionSpeed (0 to 4) from the 14,993 labelled competition listings; cut-offs matching the
class distribution give classes, scored by quadratic weighted kappa (QWK).

**Validation is grouped by rescuer.** Random folds let the model learn large rescuers' near-identical
listings, inflating QWK by 0.054. QWK figures are 5-fold GroupKFold by RescuerID, mean of three seeds; other
analyses use seed 0.

| Features | GroupKFold QWK |
|---|---|
| Majority class (baseline) | 0.000 |
| Form fields only (baseline) | 0.369 |
| + description text features | 0.373 |
| + photo statistics | 0.374 |
| + paid Google Vision and NL features (ablation only, not used) | 0.380 |
| + CLIP photo score instead (photo and mirror), nested stack | 0.413 |
| + optional rescuer size (**HomeSooner**; 0.413 if left blank) | **0.425** |
| Linear baseline (ridge) on the HomeSooner features | 0.411 |

Free in-browser CLIP adds 0.039 QWK; the paid Google features, 0.006.

**Calibration is out of fold.** The app shows the adoption rates observed in its band (ten bands of out-of-fold
predictions): 69% of the least promising tenth were still waiting after 100 days, against 5% of the most
promising. An optional "listings posted" answer (in training, the rescuer's label-free listing count)
halves the understatement for single-listing rescuers (shown 31% still waiting, observed 44%; answered, 37%). The
0.425 assumes a truthful answer equal to that count; real self-reports may differ, so the answer never raises
the fund goal.

**Sponsor pool.** Funding the 10% of out-of-fold pets ranked most at risk sent 69% of the money to pets that
then waited over 100 days (95% CI 66-72%; 67-71% across seeds), against 37% oldest-first and 28% at random. Most
of that comes from using any model: form fields alone reach 62%, the best no-model rule 48%; the full model adds
6.5 points over form-only (CI 3.9-9.8). Cats got 27% of grants but are 42% of long waits.

**Pet-photo gate.** Zero-shot CLIP refused 0.14% of 14,652 real cover photos
and all 303 generated blanks, noise, patterns, documents and screenshots.

**Stolen-photo check.** Uploads, borders and banners trimmed, are compared by CLIP embedding with listed
photos (a registry PetFinder.my would hold); a match holds the card until the rescuer confirms ownership. With
the threshold fixed on half the rescuers (≤0.1% false flags against 14,652 covers), the other half's edited
copies matched 74% (AUC 0.96): mirror 100%, JPEG 85%, screenshot 82%, but crop, resize and banner only 58-61%.
Other photos of the same pet matched 3.7%. The data holds 51 cross-rescuer cover pairs, 86% pixel-identical.

## Modeling choices

**Every feature is computed in the browser** and matches Python: ONNX predictions within 5e-6, 4-bit CLIP
ViT-B/32 embeddings at cosine 1.00000000.

**CLIP is stacked**: a ridge turns the 512-dimension embedding into one "photo score", fitted inside each
outer fold, so no held-out label is used; class cut-offs fitted on the other folds give
0.4258 (seed 0, vs 0.4262). Cut-offs, TTA and rescuer size were chosen on the same CV, with no untouched test set.

## What did not work

* **Zero-shot CLIP prompts as photo advice**: every prompt tried, even "a blurry photo", went with faster
  adoption.
* **The photo score mostly describes the pet**: a pet's second photo predicts as well as its cover (ICC 0.71).
* **The fixes do not hold within a rescuer**: among one rescuer's own listings, 1 to 5 photos went with slower
  adoption (+0.11 classes, 95% CI +0.02 to +0.20).
* **Photo size** (+0.015 QWK) measured PetFinder's resizing (640 to 400 px moved predictions 0.26 classes),
  so photos are normalised to 400 px.
* **Pawpularity scores** from the other PetFinder dataset added nothing.

## Expected funds vs operating cost

All inference runs on the user's device. A first visit downloads up to 80.8 MB, mostly CLIP (63.6 MB from
Hugging Face, on the first photo). On Data Saver or 2G/3G, CLIP waits for consent; photos meanwhile get the
typical photo score (calibration holds, 25% shown vs 27% observed still waiting; QWK falls to 0.346), and the
app says so.

| Cost per month, per 1,000 active users | New | Returning |
|---|---|---|
| As deployed (GitHub Pages, Hugging Face CDN) | $0 | $0 |
| Worst case: paid CDN at $0.085/GB (Asia-Pacific $0.120/GB) | $6.87 ($9.7) | ~$0 |

A server using Google Vision and NL would cost about $2.50 per 1,000 listings.

**Expected funds** (notebook section 13). The three slow bands (at least 40% still
waiting; the app opens the fund from 30%) hold 30% of listings.
For each, the rescuer shares a card (10% to 24.5% do), 54 to 206 people see it, 0.59% to 2.3% open the link,
4% to 13.4% of those give, and the average gift is RM 5 to RM 50, less fees. Each range is a cited figure.

| 1,000 active rescuers, 10,000 Monte Carlo draws | P10 | P50 | P90 |
|---|---|---|---|
| Net funds raised, RM per month | 52 | 126 | 287 |
| Funds ÷ worst-case cost (RM 28.7) | 1.8× | 4.4× | 10× |

Draws are right-skewed: all-base inputs give RM 52, about the P10.

Worst-case break-even is about one RM 33 gift per 1,000 users a month. A share raises about RM 1 in the base
case, so reach, not the goal, limits funds; a pilot should first measure click-through and reach.

## Limitations

Fundraising is not field-tested; the funds estimate borrows benchmarks from other settings. HomeSooner cannot verify who
owns a donation link or what was raised. Mirroring, resizing or re-saving a cover moves the model's score by
0.082 (SD); covers closer than twice that are shown as equal. The gate is untested on real non-pet photos. The listings are old, so the model will drift.
The $0 figure depends on Hugging Face's free CDN.

## Privacy and impact

Photos and text never leave the device; there are no accounts or servers. PetFinder.my can link HomeSooner
from its listing form at no running cost.

## Reproducibility

The public notebook rebuilds every model file and table here from raw competition data; local reruns give a byte-identical model file; Kaggle's differs (same QWK;
predictions within 0.24 classes). Code is MIT, this writeup CC BY 4.0. No competition
listings, photos or IDs are redistributed.
