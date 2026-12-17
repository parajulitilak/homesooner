# HomeSooner: predicting which rescue pets will need long-stay funding, in the browser

**Live demo:** https://parajulitilak.github.io/homesooner/ · **Notebook:** https://www.kaggle.com/code/parajulitilaks/homesooner-in-browser-adoption-model · **Code:** https://github.com/parajulitilak/homesooner

HomeSooner predicts which PetFinder.my pets will wait longest for a home, sizes an honest ask for their care,
and coaches the listing so they wait less, in the browser at about $0 per 1,000 users. It uses no live
PetFinder.my data or requests.

## The problem

About 28% of pets listed on PetFinder.my are not adopted within 100 days. Most rescuers are volunteers who
learn a listing is weak only after weeks of silence, while food and vet costs keep adding up.

## What the user sees

1. **Photos and the short form** that PetFinder.my already asks for. Images that are not a dog or cat are
   refused.
2. **Listing strength** from 0 to 100, with calibrated odds of adoption within a month and of still waiting after 100 days.
3. **Fixes ranked by the model's what-if prediction.** HomeSooner changes one input (for example, five photos
   instead of one) and reports how far the prediction moves. These are
   associations learned from past listings, not measured causal effects.
4. **Best cover photo**, ranked among the pet's own photos.
5. **Long-stay fund**, open by default when at least 30% of similar listings were still waiting after 100
   days. The goal is the model's expected days in care times the rescuer's daily cost and the number of pets,
   plus an optional one-off vet bill whose purpose is printed. One pet in the three weakest bands (44% to 67%
   still waiting) gets RM 620 to RM 790 at RM 10 a day. The rescuer gets a 1080 × 1350 card with the chosen
   cover photo, the PetFinder.my listing ID, the donation link and a QR code to a campaign page, share text in
   English, Malay and Chinese, and later a progress or "adopted" card.

**Safeguards.** The goal cannot be typed directly: it is computed and capped (RM 100 a day per pet, 100
days, RM 5,000 vet bill). Donation links must be https, a numeric DuitNow ID
or a +60 number; other schemes, short links and lookalikes of PetFinder.my, SPCA or payment brands are
rejected, and an unfamiliar site must be confirmed as the rescuer's own and prints in large type. A pet name
or vet note carrying a link, account number or payment wording is refused. The campaign page re-checks the
goal and link. Donors can check the listing ID on PetFinder.my; HomeSooner never contacts it.

## Who pays and how money moves

Donors are the people who see the card on WhatsApp, Facebook or Instagram. They give through the rescuer's
own DuitNow, FPX, PayPal or bank page, so money goes straight to the rescuer. HomeSooner never holds funds,
takes no cut and needs no accounts; PetFinder.my pays nothing to run it. An optional "add RM 2 for
PetFinder.my" line in the simulated checkout sketches its own revenue route.

## What is simulated

No payment is processed anywhere. On the static campaign page, "Give via the rescuer's link" opens the
rescuer's real page; the "Test donation (SIMULATED)" checkout (DuitNow QR, FPX, card) moves no money, shows
test outcomes, fees and a receipt, and keeps its progress on that device only. "Raised so far" is typed by
the rescuer and labelled unverified. The transaction log (5,000 gifts) and the demo listing ID are synthetic.

## Data and validation

A LightGBM regressor is trained on the 14,993 labelled competition listings to predict AdoptionSpeed (0 to
4); thresholds matching the training class distribution cut its output into classes, scored by quadratic
weighted kappa (QWK).

**Validation is grouped by rescuer.** Random folds let the model learn large rescuers' near-identical
listings, inflating QWK by 0.054. Every number is 5-fold GroupKFold by RescuerID, three seeds.

| Features | GroupKFold QWK |
|---|---|
| Majority class (baseline) | 0.000 |
| Form fields only (baseline) | 0.369 |
| + description text features | 0.373 |
| + photo statistics | 0.374 |
| + paid Google Vision and NL features (ablation only, not used) | 0.380 |
| + CLIP photo score instead, nested stack (**HomeSooner**) | **0.414** |

The free in-browser CLIP photo score adds 0.041, against 0.006 for the paid Google features.

**Calibration is out of fold.** The app shows the adoption rates observed in one of ten bands of nested
out-of-fold predictions. In the least promising tenth of listings, 67% were still waiting after 100
days, against 6% for the most promising tenth.

**Pet-photo gate.** Zero-shot CLIP (8 pet prompts against 17 others) refused 0.14% of the 14,652 competition
cover photos and all 303 generated blanks, noise, patterns, documents and screenshots.

## Modeling choices

**Every feature is computed in the browser.** Each Python feature has a JavaScript twin tested for
agreement: text features are identical on all 14,993 listings, the ONNX export (1.85 MB) differs by under
5e-6, and photo file to prediction differs by 0 on 40 listings. The 4-bit CLIP ViT-B/32 (64 MB) matches
Python exactly; the int8 build scored lower (0.406 against 0.413).

**Photo size was a trap.** Width and height ranked highly but describe the upload pipeline, not the pet;
resizing moved predictions by 0.25 classes, so size features are dropped and photos normalised to 400 px.

**CLIP is stacked.** A ridge regression turns the 512-dimension embedding into one "photo score", fitted
only inside each outer fold with inner out-of-fold values for the training rows, so the 0.414 has no leakage.

## What did not work

* **Zero-shot CLIP prompts as photo advice** ("a blurry photo", "a pet in a cage") contradicted the model's
  own predictions, so advice comes only from the trained model.
* **The photo score partly measures youth**, so it only compares photos of the same pet.
* **Pawpularity scores** from the other PetFinder dataset added nothing.

## Expected funds vs operating cost

All inference runs on the user's device. A first visit downloads up to 80.7 MB (CLIP 63.6 MB from the Hugging
Face CDN on the first photo, onnxruntime-web 14.8 MB, the model 1.85 MB and the app). Returning visits load
from the browser cache. On Data Saver or 2G/3G, CLIP waits for the user's consent (QWK 0.374 without it).

| Cost per month, per 1,000 active users | New | Returning |
|---|---|---|
| As deployed (GitHub Pages, Hugging Face CDN) | $0 | $0 |
| Worst case: paid CDN at $0.085/GB (Asia-Pacific $0.120/GB) | $6.86 ($9.7) | ~$0 |

GitHub Pages' 100 GB soft limit covers about 5,900 new users a month, as CLIP is not served from Pages. A
server using Google Vision and NL would cost about $2.50 per 1,000 listings plus hosting.

**Expected funds** (notebook section 9 and `src/funds_model.py`). The three slow bands (at least 40% still
waiting; the app opens the fund from 30%) hold 30% of listings.
For each, the rescuer shares a card (10% to 24.5% do), 54 to 206 people see it, 0.59% to 2.3% open the link,
4% to 13.4% of those give, and the average gift is RM 5 to RM 50, less DuitNow, FPX or PayPal fees. Each
range is a cited figure (Pew, M+R Benchmarks 2026, Classy, Malaysian campaign reports, fee pages), at RM
4.1742 per USD (Bernama, 15 December 2026).

| 1,000 active rescuers, 10,000 Monte Carlo draws | P10 | P50 | P90 |
|---|---|---|---|
| Net funds raised, RM per month | 52 | 126 | 287 |
| Funds ÷ worst-case cost (RM 28.6) | 1.8× | 4.4× | 10× |

Worst-case break-even is about one RM 33 gift per 1,000 users a month. A single share raises about RM 1 in
the base case (RM 0.06 to RM 32 at the extremes) against a RM 620 goal, so funds are limited by reach, not by
the goal. Click-through and reach move the estimate most, so a pilot should log shares, link opens and gifts
first.

## Limitations

The fundraising effect has not
been field-tested; the funds estimate borrows benchmarks from other settings. HomeSooner cannot verify who
owns a donation link or what was raised. Cover choice among one pet's photos can move the score by tens of
points, and that noise is not yet measured. The gate is untested on real non-pet photos. Description length
counts only up to the training 99th percentile. The listings are several years old, so the model will drift.
The $0 figure depends on Hugging Face's free CDN.

## Privacy and impact

Photos and text never leave the device; there are no accounts or servers. PetFinder.my can link HomeSooner
from its listing form at no running cost, and the pets most likely to wait get an honest, checkable ask.

## Reproducibility

The public notebook rebuilds the model, gate, validation, cost and funds tables from raw competition data;
the repository holds the app, tests and scripts. Code is MIT, this writeup CC BY 4.0. No competition
listings, photos or IDs are redistributed.
