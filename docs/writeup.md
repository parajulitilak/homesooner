# HomeSooner: listing coach and long-stay fund for PetFinder.my, running in the browser

**Live demo:** https://parajulitilak.github.io/homesooner/ · **Notebook:** https://www.kaggle.com/code/parajulitilaks/homesooner-in-browser-adoption-model · **Code:** https://github.com/parajulitilak/homesooner

## The problem

On PetFinder.my, about 28% of listed pets are not adopted within 100 days. Most rescuers are volunteers. They
write the listing on a phone, pick whatever photo is first, and only learn the listing is weak after weeks
of silence. A pet that waits longer also costs more: food, vaccination and boarding keep adding up while it
waits.

HomeSooner tells a rescuer, before posting, how strong a listing is, what to change, and how long the pet is
likely to wait. For pets that are likely to wait, it turns that estimate into a fundraising goal and a
campaign card ready to share.

## What the user sees

1. **Upload photos and fill in the short form** (the same fields PetFinder.my already asks for).
2. **Listing strength** from 0 to 100, with calibrated odds of adoption within a month and of still waiting after 100 days.
3. **Fixes ranked by measured effect.** Each fix is scored by the model itself: HomeSooner changes that one
   input (for example, five photos instead of one, or a description of about 90 words) and reports how
   much the prediction moves. In the demo video, a listing with a cluttered cover photo and a one-line
   description scores 8; the suggested fixes take it to 62, most of it from choosing a better cover.
4. **Best cover photo.** Every uploaded photo is scored and the photos are ranked, so the strongest one
   leads the listing.
5. **Long-stay fund.** For pets in the slow bands, the rescuer enters a daily care cost. HomeSooner multiplies
   it by the expected wait and produces a goal, a donation link and a 1080 × 1350 campaign card that uses
   the best photo.

Facts such as vaccinated, dewormed or sterilized are suggested only when the rescuer has marked them as
true. HomeSooner never tells anyone to claim something that is not so.

## Data and validation

The model is trained on the 14,993 labelled listings in the competition data. The target is
AdoptionSpeed (0 to 4). I trained a LightGBM regressor and cut its output into classes with thresholds that
reproduce the training class distribution. The metric is quadratic weighted kappa (QWK).

**Validation is grouped by rescuer.** Large rescuers post many similar listings. With random folds the model
learns the rescuer, and QWK rises by 0.054 without any real gain for a new user. Every number here comes
from 5-fold GroupKFold by RescuerID, repeated with three seeds, so no rescuer appears in both training and
validation.

| Features | GroupKFold QWK |
|---|---|
| Form fields + description text features | 0.373 |
| + photo statistics | 0.374 |
| + paid Google Vision and NL features (ablation only, not used) | 0.380 |
| + CLIP photo score instead, nested stack (**HomeSooner**) | **0.414** |

On top of the photo statistics model, the paid Google features in the dataset add 0.006. The free
in-browser CLIP photo score adds 0.041, so the tool does better without any paid API at serving time.

## Modeling choices

**Every feature can be computed in the browser.** Each Python feature has a JavaScript twin, and each pair
is tested for exact agreement:

* Text features (length, sentences, keywords such as "vaccinated" or "toilet trained", name present):
  identical on all 14,993 listings. Python's `isdigit()` disagrees with JavaScript on some scripts, so digits
  are counted with `isdecimal()`, which matches.
* Photo statistics (brightness, contrast, colourfulness, clutter, centre emphasis): photos are reduced with
  an integer box filter instead of a library resize, so Chromium and PIL agree to about 1e-11.
* CLIP: the app runs `vision_model_q4.onnx` (ViT-B/32, 4-bit, 64 MB) with onnxruntime-web, and the
  training embeddings come from the same file. I first used the int8 model, but its browser and server
  outputs disagreed (cosine as low as 0.982). The q4 model gives cosine 1.00000000 and scored higher
  (0.413 against 0.406).
* LightGBM exported to ONNX (1.85 MB): maximum difference below 5e-6 and no class changes on the full data.
* End to end, from photo file to prediction, on 40 listings: maximum difference 0.

**Photo size was a trap.** An early model used photo width and height and ranked them among its top
features. They describe the upload pipeline, not the pet: dataset photos are at most 640 px, phone photos
are about 4,000 px. Resizing the same photos to 400 px moved predictions by 0.25 classes. I removed size
features and normalise every photo to at most 400 px before computing statistics.

**CLIP is stacked, not dumped in.** A 512-dimension embedding added directly to LightGBM overfits. Instead a
ridge regression on the embedding produces one "photo score". It is trained only inside each outer fold, and
the training rows get inner out-of-fold values, so the reported 0.414 has no leakage.

**Calibration is out of fold.** The app does not show raw scores. It assigns one of ten bands defined on
nested out-of-fold predictions and shows the adoption rates observed in that band. The share not adopted
within 100 days rises steadily from 6% in the strongest band to about two thirds in the weakest.

## What did not work

* **Zero-shot CLIP prompts** ("a blurry photo", "a pet in a cage") produced advice that did not match the
  model's own predictions. Photo advice now comes only from the trained model.
* **The photo score partly measures youth.** Kittens and puppies look adoptable. So the score is used only to
  compare photos of the same pet when choosing a cover, never to judge one pet against another.
* **Pawpularity scores** from the other PetFinder dataset added nothing.
* **MobileCLIP** would be smaller and faster, but its licence is research only, so I did not use it. CLIP itself is
  MIT-licensed, and OpenAI's model card asks for in-domain testing before deployment: HomeSooner uses it only through a
  ridge score validated by rescuer-grouped folds on PetFinder.my photos, and only to compare photos of the same pet.

## Operating cost

All inference runs on the user's device, so there is no server and no cost per prediction. The only cost
is delivering static files on the first visit:

| File | Size |
|---|---|
| App (HTML, CSS, JS, labels) | 0.15 MB |
| onnxruntime-web (WASM) | 14.9 MB |
| Adoption model (ONNX) | 1.85 MB |
| CLIP q4 vision model | 63.6 MB |

That is about 81 MB per new user and 79 GB per 1,000 new users. Later visits load from the browser cache.
The app is a static site and the CLIP file is served from the public Hugging Face CDN, so the cost is
**about $0 per 1,000 users**. Even on a paid CDN at $0.085 per GB it would be about $6.69 per 1,000 new
users. A server version using Google Vision and Natural Language would cost about $2.50 per 1,000 listings
at list prices, plus the server.

The 64 MB CLIP download is the main cost to the user. The app shows progress, caches the file, and still
works on the form and text alone while it loads.

## Privacy and safety

Photos and text never leave the device. There are no accounts and no uploads, so there is nothing to leak
and nothing for bots to abuse on a server. The donation link is the rescuer's own; HomeSooner does not handle
money.

The outcome bands describe what happened to similar past listings. They are associations, not promises,
and the app says so. The listings are several years old, so the model will drift; the notebook retrains it
from fresh data in under an hour on a free Kaggle CPU.

## Impact

PetFinder.my can link HomeSooner from the listing form with no integration work and no running cost. Rescuers
get a second opinion in under a minute, before the listing goes live. For pets who will still wait, the
long-stay fund turns the model's estimate into a concrete ask: a goal in ringgit, a link and a card to share.

## Reproducibility

The public Kaggle notebook rebuilds everything from raw competition data: features, photo statistics, CLIP
embeddings, the validation table, the ONNX model, calibration and the cost table. The GitHub repository
contains the app, the parity tests and the same pipeline as scripts. Code is MIT licensed and this writeup is
CC BY 4.0. No listings, photos, descriptions or IDs from the competition are redistributed; the only data file is
the breed, colour and state lookup table that the form needs.
