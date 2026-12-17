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
   screenshot) are refused, and a photo that looks like the other species gets a note.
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

Safeguards on the donation route (`web/campaign-state.js`, shared by the app and the campaign page): https only, a
numeric DuitNow ID or a +60 phone number; `javascript:`, `data:`, `http:`, punycode, `user@host`, IP addresses, ports,
short links, link-in-bio pages and chat invites are rejected; lookalikes of PetFinder.my, an SPCA and payment brands
are blocked; an unrecognised site needs an "this is my own page" tick and is printed in large capitals. A pet name or
vet-bill note that carries a web address, phone or account number, or payment / "verified" wording is refused, so the
card cannot carry a second way to pay. HomeSooner cannot verify who owns a donation link; donors are told to check the
listing ID on PetFinder.my. The app and the campaign page never contact PetFinder.my.

## Layout
- `src/` — feature engineering, validation, training and ONNX export; `funds_model.py`, `synth_transactions.py`, `pet_gate.py`
- `web/` — the static site: `index.html` + `app.js` (the app), `campaign.html` + `campaign.js` (donor page),
  `campaign-state.js` (shared rules), `features.js` / `clip.js` / `predict.js` (browser mirror of the Python features
  and inference, parity-tested)
- `web/model/` — `adoption.onnx` (LightGBM, 1.85 MB), `adoption_meta.json`, `photo_ridge.json`, `pet_gate.json`
- `test/` — app and campaign tests, and parity tests; see *Tests* below

## Validated results (5-fold GroupKFold by RescuerID, three seeds; LightGBM; thresholds matched to class distribution)
| Features | QWK |
|---|---|
| Majority class (baseline) | 0.000 |
| Form fields only (baseline) | 0.369 |
| Form fields + description text features | 0.373 |
| + photo statistics, resolution-independent | 0.374 |
| + paid Google Vision and NL features (ablation only, not used) | 0.380 |
| **+ CLIP ViT-B/32 (q4) photo score instead, nested stack (final, runs in browser)** | **0.414** (per seed 0.4118-0.4155) |

The public notebook prints every number in this table.

Notes:
- Random (non-grouped) folds inflate QWK because rescuers appear in train and test.
- Photo size is a confounder (training photos <=640px, PetFinder-resized). Size is dropped and photos are
  box-normalised to <=400px; otherwise a 640->400 resize shifted predictions by -0.25.
- CLIP zero-shot prompts are not used for advice: raw similarities share a common component, so prompts
  such as "messy room" and "plain background" both correlate with faster adoption. Zero-shot CLIP is used only
  to classify what is in the picture (the pet-photo gate below).
- The cover ranking compares photos of one pet, but the photo score is noisy: on one test dog the choice of cover
  moved strength between 33 and 72 (three photos). The size of that noise (mirror, crop, recompression) has not been measured yet.
- Description length, word and sentence counts are capped at the training 99th percentile (1,810 characters, 330
  words, 24 sentences), so pasted padding earns nothing.
- The int8 CLIP model differs between server and browser runtimes (cosine down to 0.982); the 4-bit
  weight-only model (q4) matches exactly, is smaller (64 MB) and scored higher (0.4129 vs 0.4055).

## Parity (browser == training), all re-run on the final model
- Text features: identical on all 14,993 listings (node).
- Photo statistics: within ~1e-11 (Chromium canvas vs PIL).
- CLIP preprocessing tensor: within ~1e-10; q4 embedding cosine 1.00000000.
- End to end (photo file -> prediction) on 40 listings: max difference 0.

## Pet-photo gate

`python src/pet_gate.py ...` (see its docstring; notebook section "Pet-photo gate" runs the same code) writes
`web/model/pet_gate.json`: CLIP text embeddings of 8 pet prompts and 17 other prompts (95 KB). The browser turns each
photo's CLIP embedding into P(pet) and refuses the photo below 0.5. Measured: 20 of the 14,652 competition cover photos
(0.14%) are refused, and 0 of 303 generated non-pet images (flat colours, noise, gradients, patterns, rendered
documents and screenshots) are accepted. The species note fires only at a 10:1 ratio; it disagrees with the listing's
Type on 0.25% of competition photos. Not measured: real-world non-pet photos (people, food, scenery). Without CLIP
(lite mode) only blank images are refused, by a pixel check (luma standard deviation under 8; the lowest value in the
competition photos is 11.4).

## Expected funds vs cost

`python src/funds_model.py` (numpy only) prints the estimate used in the writeup; notebook section 9 runs the same
code. Per 1,000 monthly active rescuers, the slow-band share (30%) and goals (RM 620-790 at RM 10 a day) come from the
shipped calibration in `web/model/adoption_meta.json`. The funnel (cards shared, reach, link click-through,
donation-page conversion, average gift, DuitNow/FPX/PayPal fees) uses cited public figures, each as a low/base/high
triangular range. 10,000 Monte Carlo draws give RM 52 / 126 / 287 a month (P10 / P50 / P90, net of fees), against $0
hosting as deployed, or $6.86 (RM 28.6) for 1,000 new users on a paid CDN at $0.085 per decimal GB (first visit 80.7 MB:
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
python src/train_final.py data/clip_emb_q4.npy              # nested CV + ONNX export -> web/model/
python src/pet_gate.py --text models/clip/text_model.onnx --tok models/clip/tokenizer.json \
    --vision models/clip/vision_model_q4.onnx --emb data/clip_emb_q4.npy --ids data/clip_ids.csv \
    --train data/raw/petfinder-adoption-prediction/train/train.csv   # pet-photo gate -> web/model/pet_gate.json
python src/funds_model.py --json docs/funds_model.json      # expected funds vs cost
```

The other scripts in `src/` are the exploratory and ablation runs behind the notes above and are not needed to rebuild
the app: `ablation.py`, `ablation2.py`, `ablation_core.py`, `baseline.py`, `validation_check.py`, `counterfactual.py`,
`calibrate.py`, `clip_prompts.py`, `clip_eval.py`, `final_cv.py`, `train_export.py`, `resize_robustness.py`.

The CLIP model is downloaded from Hugging Face (`Xenova/clip-vit-base-patch32`) at a pinned revision, so the browser
and the training pipeline always use the same file.

## Tests

Node 22 with `npm i playwright`, plus Chromium. Two suites need no competition data. Serve `web/` under a sub-path,
as GitHub Pages does (for example copy it to `site/homesooner/` and run `python -m http.server 8820` in `site/`), then:

```bash
HS_URL=http://127.0.0.1:8820/homesooner/ node test/campaign.mjs         # campaign page and simulated checkout
HS_URL=http://127.0.0.1:8820/homesooner/ node test/app_safeguards.mjs   # app: safeguards, photos, gate, validation
```

`app_safeguards.mjs` loads CLIP from the served copy, so put the pinned `vision_model_q4.onnx`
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
