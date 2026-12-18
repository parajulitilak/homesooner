# HomeSooner — listing coach and long-stay fund for PetFinder.my

An entry to Kaggle's PetFinder.my AI Fur Good hackathon. HomeSooner predicts which pets will wait longest for a home,
turns that expected wait into an honest fundraising ask (a card, a campaign page and a simulated checkout), and coaches
the listing so the pet waits less. All model inference runs in the visitor's browser via ONNX (onnxruntime-web): no
server, no paid APIs, zero inference cost. No payment is processed anywhere: donors give through the rescuer's own
link, and everything else about money is simulated and labelled as such.

Independent entry to the Kaggle PetFinder.my AI Fur Good hackathon; not affiliated with or endorsed by PetFinder.my.

**Live demo:** https://parajulitilak.github.io/homesooner/ (served from the `gh-pages` branch, a copy of `web/`)
· **Notebook:** https://www.kaggle.com/code/parajulitilaks/homesooner-in-browser-adoption-model
· **Writeup:** `docs/writeup.md`

## What the app does

1. **Photos and a short form** (the fields PetFinder.my already asks for). The 64 MB CLIP photo model downloads once,
   on the first photo, and is checked against a pinned SHA-256; on Data Saver or 2G/3G the app stays in a lite mode
   (form and simple photo checks) until the user asks for it. Images that are not a dog or cat photo (blank, document,
   screenshot) are refused, and a photo that looks like the other species gets a note. A photo that closely matches
   one already listed elsewhere gets a calm warning, and the card waits until the rescuer confirms it is their own
   pet and photo (see *Stolen-photo check*).
2. **Listing strength** (0-100) with calibrated odds of adoption within a month and of still waiting after 100 days.
   On a phone a sticky bar keeps the score in view while the form is edited.
3. **Fixes ranked by the model's what-if prediction** (associations, not causal effects) and a **cover ranking** among
   the pet's own photos.
4. **Long-stay fund**, open by default when at least 30% of similar listings were still waiting after 100 days. Goal =
   min(expected days, 100) x daily cost per pet (RM 1-100, warning above RM 30) x pets, plus an optional one-off vet
   bill (at most RM 5,000, with its purpose). The goal cannot be typed directly; a goal above RM 20,000 gets a warning.
5. **Campaign card** (1080 x 1350 PNG) with the chosen cover, the PetFinder.my listing ID, the donation route and a QR
   code to the campaign page; share text in English, Malay and Chinese; a progress card ("raised so far", typed by the
   rescuer, at most 3 times the goal) and an "adopted, thank you" close-out card. A card is taken down as soon as any
   input it shows changes.
6. **Sponsor pool** (`web/sponsor.html`): a sponsor's budget is split across 24 **made-up** listings by need (chance of
   still waiting at 100 days x daily cost x expected days, with a floor of a quarter and a cap of three equal shares),
   compared with an equal split, downloadable as CSV, and paid through a **simulated** FPX / DuitNow checkout. The pets,
   the checkout and the receipt are synthetic; the ranking behind the weights is the one validated in notebook section 9.

Safeguards on the donation route (`web/campaign-state.js`, shared by the app and the campaign page): https only, a
numeric DuitNow ID or a +60 phone number; `javascript:`, `data:`, `http:`, punycode, `user@host`, IP addresses, ports,
short links, link-in-bio pages and chat invites are rejected; lookalikes of PetFinder.my, an SPCA and payment brands
are blocked; an unrecognised site needs an "this is my own page" tick and is printed in large capitals. A pet name or
vet-bill note that carries a web address, phone or account number, or payment / "verified" wording is refused, so the
card cannot carry a second way to pay. HomeSooner cannot verify who owns a donation link; donors are told to check the
listing ID on PetFinder.my. The app and the campaign page never contact PetFinder.my.

## Layout
- `src/` — feature engineering, validation, training and ONNX export; `funds_model.py`, `synth_transactions.py`, `pet_gate.py`, `sponsor_alloc.py`, `dup_check.py` + `dup_registry.py` (stolen-photo check)
- `web/` — the static site: `index.html` + `app.js` (the app), `campaign.html` + `campaign.js` (donor page),
  `sponsor.html` + `sponsor.js` (sponsor pool demo), `campaign-state.js` (shared rules), `features.js` / `clip.js` / `predict.js` (browser mirror of the Python features
  and inference, parity-tested)
- `web/model/` — `adoption.onnx` (LightGBM, 1.85 MB), `adoption_meta.json`, `photo_ridge.json`, `pet_gate.json`, `dup_check.json`
- `test/` — app and campaign tests, and parity tests; see *Tests* below

## Validated results (5-fold GroupKFold by RescuerID, three seeds; LightGBM; thresholds matched to class distribution)
| Features | QWK |
|---|---|
| Majority class (baseline) | 0.000 |
| Form fields only (baseline) | 0.369 |
| Form fields + description text features | 0.373 |
| + photo statistics, resolution-independent | 0.374 |
| + paid Google Vision and NL features (ablation only, not used) | 0.380 |
| + CLIP ViT-B/32 (q4) photo score instead, one direction, nested stack | 0.414 |
| + CLIP photo score with mirror TTA (photo and mirror image averaged) | 0.413 |
| **+ optional rescuer size, answered (final, runs in browser)** | **0.425** (per seed 0.4231-0.4262) |
| same model, rescuer-size field left blank | 0.413 |
| same model in lite mode (CLIP not loaded; photos get the typical photo score), rescuer size answered | 0.346 |
| Linear baseline: ridge (one-hot categories) on the final features | 0.411 |

The public notebook prints every number in this table. Each is the mean of three single-model runs (seeds 0-2), not
the score of their average. The final model's SHA-256 is printed in the notebook (section 7) and equals
`sha256sum web/model/adoption.onnx` (`086ada469f5159f277f02f9495ebcaa093d6a4683b7b9c6f9a957f11e7176653`); LightGBM runs
with `deterministic=True` and two threads, and a second training run gives the same bytes. That holds on one setup
only: a run of the same notebook on Kaggle (4 CPU threads for CLIP, scikit-learn 1.6.1, numpy 2.1.3, onnxruntime 1.32)
wrote a different file (SHA-256 `1667b30c…`) with the same grouped QWK (0.4246 vs 0.4245), but its predictions differ
from the shipped file's by up to 0.24 classes (mean 0.040): the shown strength moves by 1.8 points on average (at most
15) and the outcome band changes for 17.8% of listings. The app ships the locally built file above.

Notes:
- Random (non-grouped) folds inflate QWK because rescuers appear in train and test.
- Photo size is a confounder (training photos <=640px, PetFinder-resized). Size is dropped and photos are
  box-normalised to <=400px; otherwise a 640->400 resize shifted predictions by -0.26 (notebook section 11).
- CLIP zero-shot prompts are not used for advice: raw similarities share a common component, so prompts
  such as "messy room" and "plain background" both correlate with faster adoption. Zero-shot CLIP is used only
  to classify what is in the picture (the pet-photo gate below).
- The cover ranking compares photos of one pet, and the photo score is noisy. Measured on 300 cover photos, each
  scored as is, mirrored, at half size, re-saved at JPEG quality 70 and with a 2% crop: the score's noise SD is 0.095
  (with mirror TTA; 0.106 without), about a fifth of its spread between listings (SD 0.44). The app compares covers by
  the whole model's score, whose noise SD under the same changes is 0.082, and calls covers equal when their scores
  differ by less than 2 x 0.082 (`cover_noise_sd` with `cover_noise_unit: "model"` in `adoption_meta.json`; the
  photo-score floor is kept as `cover_noise_sd_photo`), so the tie matches the strengths it shows.
- Description length, word and sentence counts are capped at the training 99th percentile (1,810 characters, 330
  words, 24 sentences), so pasted padding earns nothing.
- The int8 CLIP model differs between server and browser runtimes (cosine down to 0.982); the 4-bit
  weight-only model (q4) matches exactly, is smaller (64 MB) and scored higher (0.4129 vs 0.4055).

## Parity (browser == training), all re-run on the final model
- Text features: identical on all 14,993 listings (node).
- Photo statistics: within ~1e-11 (Chromium canvas vs PIL).
- CLIP preprocessing tensor: within ~1e-10; q4 embedding cosine 1.00000000 (max component difference 3.5e-5).
- Mirror TTA: the browser runs photo and mirror as one batch of two; the photo's embedding in that batch equals the
  single run exactly. CLIP time per photo in headless Chromium: 453 ms for one pass, 708 ms for the batch of two.
- ONNX model in the browser vs Python onnxruntime: max difference 5.0e-6 on 220 rows (a third with the rescuer field blank).
- End to end (photo file -> prediction, with mirror TTA and the rescuer field) on 40 listings: photo score within
  3.5e-6, final prediction max difference 0.

## Rigour checks (notebook sections 5b-6, 9 and 11; intervals resample whole rescuers)
- **Rescuer size.** The optional "How many listings have you posted on PetFinder.my, including this one?" (1 / 2-5 /
  6-50 / 50+) is trained on each rescuer's listing count in the data, which uses no labels (GroupKFold keeps a rescuer
  in one fold, so a held-out rescuer's count is its full count); 30% of training rows hide it so "blank" has its own path. Shown vs observed share
  still waiting after 100 days, one-pet rescuers: 31.0% vs 43.7% without the field, 37.3% with it; rescuers with more
  than 50 listings: 25.4% vs 13.3% without, 22.8% with. The gaps shrink but do not close. The 0.425 assumes a truthful
  answer equal to that count (0.413 if blank); the count covers only the training split of an unknown period and
  includes listings posted after the one scored, so real self-reports may differ, and they can be wrong or strategic.
  The app therefore never lets the answer raise the fund goal: the expected days use the lower of the estimates with
  and without it (example pet at RM 10 a day: RM 690 blank, RM 690 for "just this one", RM 610 for "6 to 50").
- **Lite mode** (section 5e). Without CLIP, a listing with photos used to be scored with an empty photo score, the path
  learned from the 341 no-photo listings: for photo listings it showed 41.0% still waiting after 100 days against 27.2%
  observed and opened the fund for 68.5% (36.5% in full mode). The app now uses the typical photo score: 25.2% shown
  (gap -2.0 points, CI -4.0 to -0.0), fund open for 31.2%. Ranking does not recover (QWK 0.346 either way, below the
  form-plus-photo-statistics 0.374), so the score card says a lite estimate is less accurate. A lite-specific model is
  not built.
- **Leakage and selection.** No held-out rescuer's label is used to score it. Class cut-offs fitted on the other folds
  give 0.4258 for seed 0 (0.4262 with cut-offs from all rows). The cut-offs, the TTA and rescuer-size keep rules,
  the LightGBM parameters and the ridge alphas were all chosen on the same grouped CV, with no untouched test set.
- **Error analysis.** Per-class recall 0.09 / 0.35 / 0.32 / 0.26 / 0.57 (classes 0-4); exact accuracy 0.374, within one
  class 0.77; AUC for "still waiting after 100 days" 0.78. Weakest segments: listings with no photo (QWK 0.22) and
  pets up to 3 months old (0.34). Largest calibration gaps: no photo (shown 50.1%, observed 62.5%) and rescuers with more
  than 50 listings (+9.8 points).
- **Within-pet test.** For 1,000 pets, the second photo predicts adoption speed as well as the cover (Spearman 0.367
  vs 0.364) and the ICC of the photo score within a pet is 0.71: the score mostly describes the animal.
- **Within-rescuer check of the fixes.** Pooled over all listings, 1 -> 5 photos goes with -0.16 classes (faster);
  within one rescuer's listings it goes with +0.11 (slower; 95% CI +0.02 to +0.20), and a longer description with
  +0.08 (CI -0.03 to +0.18). The fixes are what-if predictions, not effects.
- **Sponsor pool** (`src/sponsor_alloc.py`, `docs/sponsor_alloc.json`). On out-of-fold predictions, a budget that funds
  10% of pets sends 68.7% of its money to pets that waited more than 100 days (95% CI 65.5-71.5%) when the model
  chooses (67.4% and 70.7% with seeds 1 and 2), 36.9% oldest-first, 27.9% at random (base rate 28.0%). The model beats
  the age rule at every budget tested (5-30% of pets), but most of that margin comes from using any model: LightGBM on
  the form fields alone reaches 62.2% (CI 57.5-66.0), form fields plus rescuer size 63.8%, and the best rule that needs
  no model (no photo first, then smallest rescuer, then oldest) 48.2%. The full model adds 6.5 points over form-only
  (CI 3.9-9.8); with rescuer size blank it reaches 67.5%, in lite mode 64.9% (+2.7 over form-only, CI -1.3 to 6.5).
  Cats are 42% of long-stay pets but get 27% of the model's grants (22% under the age rule).
- **Negative results, executed** (section 11): photo size +0.015 QWK but a -0.26 resize shift; five zero-shot prompts,
  even "a blurry photo", all go with faster adoption; Pawpularity flags: ridge RMSE 20.586 = predicting the mean,
  LightGBM 20.64.

## Pet-photo gate

`python src/pet_gate.py ...` (see its docstring; notebook section "Pet-photo gate" runs the same code) writes
`web/model/pet_gate.json`: CLIP text embeddings of 8 pet prompts and 17 other prompts (95 KB). The browser turns each
photo's CLIP embedding into P(pet) and refuses the photo below 0.5. Measured: 20 of the 14,652 competition cover photos
(0.14%) are refused, and 0 of 303 generated non-pet images (flat colours, noise, gradients, patterns, rendered
documents and screenshots) are accepted. The species note fires only at a 10:1 ratio; it disagrees with the listing's
Type on 0.25% of competition photos. Not measured: real-world non-pet photos (people, food, scenery). Without CLIP
(lite mode) only blank images are refused, by a pixel check (luma standard deviation under 8; the lowest value in the
competition photos is 11.4).

## Stolen-photo check

A scammer can copy a listed pet's photo into their own fundraiser. The browser trims flat borders, screenshot frames
and text banners from each photo (`dupBox` in `web/clip.js`; `src/dup_check.py` is the same code in Python), embeds
the rest with the same CLIP model (photo and mirror), and compares it by cosine with a registry. A match at cosine
>= 0.9609 shows "This photo closely matches a photo already listed elsewhere" and holds the card until the rescuer
ticks that it is their own pet and photo; unticking takes the card down. In this demo the registry is six synthetic
drawn pictures in `web/model/dup_check.json` (embeddings only, made by `src/dup_registry.py`) plus campaigns made on
this device (localStorage, last 50). In production PetFinder.my would hold the registry of listed photos on its server.
No competition photo or embedding is shipped.

Notebook section 14 measured it on competition photos. Each of 2,000 covers got two different edits of the six (4,000 copies), and each
copy was searched against all 14,652 cover embeddings. Rescuers were split in half: the threshold was fixed on half A
so that at most 0.1% of searches flag a different rescuer's cover, and every number below is from half B (95% CIs
resample rescuers).

| Edit (half B) | Copies | Found | 95% CI | AUC |
|---|---|---|---|---|
| Crop 5-20% | 346 | 59.2% | 54.1-64.2% | 0.957 |
| Resize to 40-80% | 368 | 60.9% | 55.2-66.1% | 0.948 |
| JPEG quality 40-80 | 370 | 84.9% | 80.4-88.4% | 0.994 |
| Mirror | 368 | 100% | - | 1.000 |
| Text banner (12-25% of height) | 366 | 57.7% | 52.5-62.6% | 0.940 |
| Screenshot frame | 352 | 81.8% | 77.2-86.0% | 0.898 |
| All edits | 2,170 | 74.2% | 72.2-76.1% | 0.957 |

False flags in half B: 7 of 7,482 unedited covers (0.094%, CI 0.029-0.164%), 4 of 1,184 non-cover photos (0.34%).
A different photo of the same pet matched its own cover 44 of 1,184 times (3.7%, CI 2.3-5.0%), mostly near-identical
shots from one session. Pixel-identical pictures (16 x 16 grey thumbnails correlating >= 0.9) were left out of the
negatives. Weak spots: crops, resizes and banners are found only about 60% of the time, and a production registry far
larger than 14,652 photos would raise the false-flag rate. Already in the data at this threshold: 51 cover pairs
across different rescuers (100 covers, 65 rescuers), 86% pixel-identical; the rest are the same animal in another shot
or look-alike kittens. Parity: the browser's trim box, CLIP input and embedding match Python (cosine 1.0000000) on 16
edited photos. Cost: a photo without a border adds about 0.1 s (trim check); a trimmed photo adds one CLIP run of two
images (measured in Chromium: 0.8 -> 1.5 s for a 640 px photo, 1.3 -> 2.1-2.8 s for 12 MP). `dup_check.json` is one extra same-origin file (18 KB).

## Expected funds vs cost

`python src/funds_model.py` (numpy only) prints the estimate used in the writeup; notebook section 13 runs the same
code. Per 1,000 monthly active rescuers, the slow-band share (30%) and goals (RM 610-800 at RM 10 a day) come from the
shipped calibration in `web/model/adoption_meta.json`. The funnel (cards shared, reach, link click-through,
donation-page conversion, average gift, DuitNow/FPX/PayPal fees) uses cited public figures, each as a low/base/high
triangular range. 10,000 Monte Carlo draws give RM 52 / 126 / 287 a month (P10 / P50 / P90, net of fees), against $0
hosting as deployed, or $6.87 (RM 28.7) for 1,000 new users on a paid CDN at $0.085 per decimal GB (first visit 80.8 MB:
every file the app can fetch plus CLIP; the donor page and the sample log are not part of a rescuer's visit). Click-through and
reach move the result most. This is a planning estimate: no card has been tested with real donors.
`docs/funds_model.json` lists every parameter with its source URL and the figure quoted.

## Campaign page and simulated checkout

Each card's QR code opens `web/campaign.html`, a static page whose state (name, species, days, goal, daily cost,
donation link, listing ID, amount raised, date) travels in the address after `#` as base64url JSON. The page checks
every field again with the app's own rules (`web/campaign-state.js`), so an edited goal or a look-alike donation link
is refused; so are dates before 2026 or in the future, a raised amount above 3 times the goal, and names or notes
with payment wording. It shows the goal bar, amounts tied to the rescuer's daily cost, the rescuer's own link, and a separate
**test donation that is simulated**: DuitNow QR, FPX or card with test values, a receipt with the fee itemised, and
three labelled gateway rules (RM 1 to RM 1,000, a pause after three declines in 60 seconds, a hidden trap field).
No payment is processed. The page's content security policy forbids any request other than its own files, and test
donations are kept in the browser's localStorage only. `test/campaign.mjs` covers it (see *Tests*).

### Synthetic transaction log

`web/data/synthetic_transactions.csv` is a made-up gateway export: 5,000 successful simulated gifts plus 315 declined
or bot-blocked attempts. No row is a real payment, donor, rescuer or listing (IDs start with `SYN-`, and every row has
`simulated=1`). Rebuild it byte for byte with:

```bash
python src/synth_transactions.py    # numpy only; seed 2027; prints a summary and the file's SHA-256
```

Successful gifts follow the cited funnel in `src/funds_model.py`: per shared card, reach, click-through, donation-page
conversion and average gift are drawn from the same triangular ranges, the rail (DuitNow, FPX, card) is chosen with
equal shares, and each fee uses the published price with the same arithmetic as the campaign page. At those rates a
card brings about 0.1 gifts, so 5,000 gifts stand for about 47,000 shared cards (roughly 920 months of 1,000 active
rescuers): the file is a format and analysis sample, not a traffic forecast. Net per card is RM 2.93 in the file
against RM 3.01 from the funds model. Four things have no published source and are **placeholders**, named
`PLACEHOLDER_*` in the script: the spread of single gift sizes, the 20% who add RM 2 for PetFinder.my, the 5% declined
and 1% bot-blocked attempts, and the delay between sharing and giving.

Columns: `txn_id, created_at, campaign_id, band, goal_rm, method, status, reason, amount_rm, tip_petfinder_rm, fee_rm,
net_rescuer_rm, net_petfinder_rm, campaign_raised_rm, simulated`.

## Reproduce

The whole pipeline also runs end to end as one notebook: `notebooks/homesooner-pipeline.ipynb`
(attach the competition data; internet on, for the public CLIP model). Or step by step, with Python 3.13:

```bash
pip install -r requirements.txt
kaggle competitions download -c petfinder-ai-fur-good -p data/raw --unzip   # raw competition data is not redistributed here
python src/download_models.py                               # CLIP ViT-B/32 ONNX -> models/clip/
python src/image_stats.py                                   # photo stats -> data/image_stats.csv
python src/clip_embed.py                                    # q4 CLIP embeddings -> data/clip_emb_q4.npy
# the shipped web/model/ files come from the notebook (mirror TTA, rescuer size, deterministic export);
# src/train_final.py reproduces the earlier model without them
python src/sponsor_alloc.py --oof nb_out/oof_predictions.csv \
    --train data/raw/petfinder-adoption-prediction/train/train.csv --out docs/sponsor_alloc.json   # sponsor pool
python src/pet_gate.py --text models/clip/text_model.onnx --tok models/clip/tokenizer.json \
    --vision models/clip/vision_model_q4.onnx --emb data/clip_emb_q4.npy --ids data/clip_ids.csv \
    --train data/raw/petfinder-adoption-prediction/train/train.csv   # pet-photo gate -> web/model/pet_gate.json
python src/funds_model.py --json docs/funds_model.json      # expected funds vs cost
python src/dup_registry.py --clip models/clip/vision_model_q4.onnx --check nb_out/model/dup_check.json \
    --synthetic 6 --out web/model/dup_check.json             # stolen-photo threshold (notebook section 14) + demo registry
```

The other scripts in `src/` are the exploratory and ablation runs behind the notes above and are not needed to rebuild
the app: `ablation.py`, `ablation2.py`, `ablation_core.py`, `baseline.py`, `validation_check.py`, `counterfactual.py`,
`calibrate.py`, `clip_prompts.py`, `clip_eval.py`, `final_cv.py`, `train_export.py`, `resize_robustness.py`.

The CLIP model is downloaded from Hugging Face (`Xenova/clip-vit-base-patch32`) at a pinned revision, so the browser
and the training pipeline always use the same file.

## Tests

Node 22 with `npm i playwright`, plus Chromium. Four suites need no competition data. Serve `web/` under a sub-path,
as GitHub Pages does (for example copy it to `site/homesooner/` and run `python -m http.server 8820` in `site/`), then:

```bash
HS_URL=http://127.0.0.1:8820/homesooner/ node test/campaign.mjs         # campaign page and simulated checkout
HS_URL=http://127.0.0.1:8820/homesooner/ node test/app_safeguards.mjs   # app: safeguards, photos, gate, validation
HS_URL=http://127.0.0.1:8820/homesooner/ node test/sponsor.mjs          # sponsor pool: split, CSV, simulated checkout
HS_URL=http://127.0.0.1:8820/homesooner/ node test/dupcheck.mjs         # stolen-photo check: edited copies, override, device registry
```

`app_safeguards.mjs` and `dupcheck.mjs` load CLIP from the served copy, so put the pinned `vision_model_q4.onnx`
(`python src/download_models.py`) at `site/homesooner/model/clip/`. Optional: `JSQR=<path to jsQR.js>` also decodes the
card's QR code, and `HS_PET_PHOTO=<a dog or cat photo>` checks that a real pet photo passes the gate.

The parity checks (`parity_text.mjs`, `parity_image.mjs`, `onnx_browser.mjs`, `clip_browser.mjs`, `e2e.mjs`) compare
the browser against reference values computed from the competition listings, which are not redistributed here, so
they run only next to a local copy of the competition data.

## Data

`web/data/labels.json` holds only the competition's breed, colour and state lookup tables (ID and name), which the
form needs to produce the model's inputs. No listings, photos, descriptions or IDs from the competition are included.

## Updating the live demo

The `gh-pages` branch is a copy of `web/` (without `node_modules/`) with
`.nojekyll`, `LICENSE` and `THIRD_PARTY_NOTICES.md` at its root. After changing `web/`, copy all of it to `gh-pages`
again and push: `app.js` imports `campaign-state.js`, and the card's QR code needs `campaign.html`. The app falls back
to `model/clip/vision_model_q4.onnx` on the same site if Hugging Face is unreachable; that 63.6 MB file is not in this
repository, so add it to `gh-pages` (from `python src/download_models.py`) if the fallback is wanted.

## License

Code and model files: MIT (see `LICENSE`). Written documentation (`README.md`, `docs/`, notebook prose): CC BY 4.0.
Third-party components: see `THIRD_PARTY_NOTICES.md`.
