# HomeSooner — listing coach and long-stay fund for PetFinder.my

An entry to Kaggle's PetFinder.my AI Fur Good hackathon. HomeSooner scores a listing before it is posted, ranks the
fixes that matter most, picks the best cover photo, and turns a long expected wait into a fundraising card. All model inference runs in the
visitor's browser via ONNX (onnxruntime-web): no server, no paid APIs, zero inference cost.

**Live demo:** https://parajulitilak.github.io/homesooner/ (served from the `gh-pages` branch, a copy of `web/`)
· **Notebook:** https://www.kaggle.com/code/parajulitilaks/homesooner-in-browser-adoption-model
· **Writeup:** `docs/writeup.md`

## Status
- `src/` — feature engineering, validation, training and ONNX export
- `web/features.js` — browser mirror of the Python features (parity-tested)
- `test/` — parity tests: text (node), photo features and ONNX inference (Chromium)
- `web/model/adoption.onnx` — LightGBM adoption-speed model, 1.85 MB

## Validated results (GroupKFold by RescuerID; LightGBM; thresholds matched to class distribution)
| Features | QWK |
|---|---|
| Tabular + description length | 0.3666 |
| + browser text features | 0.3727 |
| + simple photo stats, resolution-independent | 0.3738 |
| + paid Google Vision/NL features (reference, not used) | 0.3802 |
| **+ CLIP ViT-B/32 (q4) photo score, nested stack (final, runs in browser)** | **~0.414** (per seed 0.4118-0.4155) |

Notes:
- Random (non-grouped) folds inflate QWK because rescuers appear in train and test.
- Photo size is a confounder (training photos <=640px, PetFinder-resized). Size is dropped and photos are
  box-normalised to <=400px; otherwise a 640->400 resize shifted predictions by -0.25.
- CLIP zero-shot prompts are not used for advice: raw similarities share a common component, so prompts
  such as "messy room" and "plain background" both correlate with faster adoption.
- The int8 CLIP model differs between server and browser runtimes (cosine down to 0.982); the 4-bit
  weight-only model (q4) matches exactly, is smaller (64 MB) and scored higher (0.4129 vs 0.4055).

## Parity (browser == training), all re-run on the final model
- Text features: identical on all 14,993 listings (node).
- Photo statistics: within ~1e-11 (Chromium canvas vs PIL).
- CLIP preprocessing tensor: within ~1e-10; q4 embedding cosine 1.00000000.
- End to end (photo file -> prediction) on 40 listings: max difference 0.

## Reproduce

The whole pipeline also runs end to end as one notebook: `notebooks/homesooner-pipeline.ipynb`
(attach the competition data; internet on, for the public CLIP model). Or step by step:

```bash
kaggle competitions download -c petfinder-ai-fur-good -p data/raw   # competition data is not redistributed here
python src/download_models.py                               # CLIP ViT-B/32 ONNX -> models/clip/
python src/image_stats.py                                   # photo stats -> data/image_stats.csv
python src/clip_embed.py                                    # q4 CLIP embeddings -> data/clip_emb_q4.npy
python src/train_final.py data/clip_emb_q4.npy              # nested CV + ONNX export -> web/model/
```
