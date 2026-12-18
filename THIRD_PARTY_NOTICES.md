# Third-party notices

HomeSooner is copyright (c) 2026 Tilak Parajuli and released under the MIT License (see LICENSE).
It includes or uses the following third-party components.

## Included in this repository

### ONNX Runtime Web 1.31.1
Files: `web/vendor/ort.wasm.min.js`, `web/vendor/ort-wasm-simd-threaded.mjs`, `web/vendor/ort-wasm-simd-threaded.wasm`
(unmodified copies from the npm package onnxruntime-web@1.31.1).
Source: https://github.com/microsoft/onnxruntime (tag v1.31.1).
License: MIT License, copyright (c) Microsoft Corporation. Full text: `web/vendor/LICENSE-onnxruntime.txt`.
The WebAssembly binary includes third-party libraries compiled into ONNX Runtime, among them protobuf, abseil-cpp,
ONNX, Eigen, re2, Microsoft GSL, SafeInt, nlohmann/json, FlatBuffers, XNNPACK, cpuinfo and the Emscripten runtime.
Their notices are reproduced unchanged in `web/vendor/ThirdPartyNotices-onnxruntime.txt`
(from https://github.com/microsoft/onnxruntime/blob/v1.31.1/ThirdPartyNotices.txt).

### qrcode-generator 2.0.4
File: `web/vendor/qrcode-generator.mjs` (unmodified copy of `dist/qrcode.mjs` from the npm package
qrcode-generator@2.0.4, SHA-256 `ea91d7118a5395289170da848b7c6758b996163bfbccf312591ab65a4911b7c0`).
Draws the QR code on campaign cards. Source: https://github.com/kazuhikoarase/qrcode-generator.
License: MIT License, copyright (c) 2009 Kazuhiko Arase. Full text: `web/vendor/LICENSE-qrcode-generator.txt`.
"QR Code" is a registered trademark of DENSO WAVE INCORPORATED.

## Downloaded at run time (not included here)

### CLIP ViT-B/32 image encoder, 4-bit ONNX (`onnx/vision_model_q4.onnx`)
Loaded by `web/app.js` and `web/predict.js` in the browser, and by `src/download_models.py` and the notebook for
training, from https://huggingface.co/Xenova/clip-vit-base-patch32 at the pinned revision
`6b7c523703ae26e39be4b03774966f8571c7f523` (file SHA-256 `0769eb1d2f6f68927bbfa6e5330df4c4c3c112f89cd43eae28baafa9e6bd34b4`).
ONNX conversion by Xenova, MIT License. Original model: OpenAI CLIP, https://github.com/openai/CLIP,
MIT License, copyright (c) 2021 OpenAI.
`models/clip_prompts.json` holds text embeddings of author-written prompts, computed with the CLIP text encoder from
the same repository (`onnx/text_model_quantized.onnx`).
`web/model/pet_gate.json` likewise holds text embeddings of author-written prompts (`src/pet_gate.py`), computed with
`onnx/text_model.onnx` from the same repository and revision.
`web/model/dup_check.json` (stolen-photo check) holds CLIP image embeddings of six pictures drawn by
`src/dup_registry.py` (coloured shapes, no third-party or competition images); the images themselves are not shipped.
Openly licensed photos could be added with `--images` and `--credits`; their credits would be listed here.

## Python packages used by `src/` and `notebooks/` (installed separately, not included)
numpy (BSD-3-Clause), pandas (BSD-3-Clause), scikit-learn (BSD-3-Clause), SciPy (BSD-3-Clause), LightGBM (MIT),
onnx (Apache-2.0), onnxmltools (Apache-2.0), onnxruntime (MIT), Pillow (MIT-CMU), tokenizers (Apache-2.0),
matplotlib (Matplotlib License).

## Data
The model files in `web/model/` were trained on the PetFinder.my AI Fur Good competition data
(https://www.kaggle.com/competitions/petfinder-ai-fur-good/data), which is subject to the competition rules and is not
included here. The one exception is `web/data/labels.json`: the competition's breed, colour and state lookup tables
(ID and name only), which the form needs to produce the model's inputs. The stolen-photo threshold in
`web/model/dup_check.json` was chosen on the competition photos (notebook section 14); no competition photo or
embedding is included.
