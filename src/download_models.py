"""Download the CLIP ViT-B/32 ONNX files used for training (MIT-licensed OpenAI CLIP, ONNX export by Xenova)."""
import os, urllib.request
BASE = 'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/'
FILES = ['onnx/vision_model_q4.onnx', 'onnx/text_model_quantized.onnx', 'tokenizer.json']
os.makedirs('models/clip', exist_ok=True)
for f in FILES:
    dst = os.path.join('models/clip', os.path.basename(f))
    if os.path.exists(dst): print('have', dst); continue
    print('downloading', f); urllib.request.urlretrieve(BASE + f, dst)
