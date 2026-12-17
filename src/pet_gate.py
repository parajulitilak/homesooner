"""Pet-photo gate: is an uploaded image a dog or cat photo at all?

Zero-shot classification with the same CLIP ViT-B/32 the app already runs. Text embeddings of a few
author-written prompts are computed once here (CLIP text encoder, same pinned revision as the image encoder)
and shipped as web/model/pet_gate.json; the browser compares each photo's image embedding with them.
A photo is rejected when its "pet" probability is below the threshold chosen here.

Measured here: false rejects on the competition cover photos (embeddings from clip_embed.py) and false
accepts on generated non-pet images (flat colours, noise, gradients, patterns, rendered documents and
screenshots). Usage:
    python src/pet_gate.py --text models/clip/text_model.onnx --tok models/clip/tokenizer.json \
        --vision models/clip/vision_model_q4.onnx --emb data/clip_emb_q4.npy --ids data/clip_ids.csv \
        --train data/raw/petfinder-adoption-prediction/train/train.csv --out web/model/pet_gate.json
"""
import argparse, json, os, sys
import numpy as np

# --- core start (copied into the notebook) ---
PET = {
    'dog': ['a photo of a dog', 'a photo of a puppy', 'a photo of dogs', 'a photo of a dog held by a person'],
    'cat': ['a photo of a cat', 'a photo of a kitten', 'a photo of cats', 'a photo of a cat held by a person'],
}
OTHER = ['a document', 'a receipt or an invoice', 'a screenshot of a phone or a website', 'a page of text',
         'a blank image', 'a plain colour', 'random noise', 'an abstract pattern', 'a logo or a banner',
         'a photo of a landscape', 'a photo of a building', 'a photo of food', 'a photo of a person',
         'a photo of a car', 'a photo of money', 'a photo of an empty room', 'a chart or a diagram']
SCALE = 100.0   # CLIP's logit scale


def text_embeds(text_model, tok_file, prompts):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_file)
    sess = ort.InferenceSession(text_model)
    out = []
    for p in prompts:
        e = sess.run(None, {'input_ids': np.array([tok.encode(p).ids], np.int64)})[0][0]
        out.append(e / np.linalg.norm(e))
    return np.array(out, np.float32)


def gate_probs(E, T, n_dog, n_cat):
    """E: image embeddings (n, 512). Returns P(dog), P(cat) summed over each group's prompts."""
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    z = SCALE * E @ T.T
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    return p[:, :n_dog].sum(1), p[:, n_dog:n_dog + n_cat].sum(1)


def non_pet_images(seed=2027):
    """About 300 generated non-pet images, as (kind, HxWx3 uint8)."""
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(60):                                   # flat colours, incl. white, black, tan
        c = rng.integers(0, 256, 3)
        out.append(('flat', np.full((600, 800, 3), c, np.uint8)))
    out.append(('flat', np.full((600, 800, 3), 255, np.uint8))); out.append(('flat', np.zeros((600, 800, 3), np.uint8)))
    out.append(('flat', np.full((600, 800, 3), (210, 180, 140), np.uint8)))
    for i in range(40):                                   # noise, fine to coarse
        k = [1, 2, 4, 8, 16][i % 5]
        a = rng.integers(0, 256, (600 // k, 800 // k, 3)).astype(np.uint8)
        out.append(('noise', np.kron(a, np.ones((k, k, 1), np.uint8))))
    for _ in range(40):                                   # gradients
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, 800)[None, :, None] if rng.random() < 0.5 else np.linspace(0, 1, 600)[:, None, None]
        out.append(('gradient', np.broadcast_to(a + (b - a) * t, (600, 800, 3)).astype(np.uint8)))
    for i in range(40):                                   # stripes and checks
        k = int(rng.integers(8, 80)); yy, xx = np.mgrid[0:600, 0:800]
        m = ((xx // k) % 2 if i % 2 else ((xx // k) + (yy // k)) % 2)[..., None]
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        out.append(('pattern', (a * m + b * (1 - m)).astype(np.uint8)))
    words = ('invoice total amount due payment bank transfer account receipt date item qty price tax balance '
             'customer order number thank you terms address phone subtotal paid ref').split()
    fonts = [f for f in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
                         '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'] if os.path.exists(f)]
    def font(sz):
        return ImageFont.truetype(fonts[int(rng.integers(len(fonts)))], sz) if fonts else ImageFont.load_default()
    for i in range(80):                                   # documents: lines of text, sometimes a table
        W, H = (700, 900) if i % 2 else (900, 700)
        im = Image.new('RGB', (W, H), tuple(int(v) for v in rng.integers(235, 256, 3))); d = ImageDraw.Draw(im)
        d.text((40, 30), ' '.join(rng.choice(words, 2)).upper(), fill=(20, 20, 20), font=font(44))
        y = 110
        while y < H - 60:
            sz = int(rng.integers(16, 30)); line = ' '.join(rng.choice(words, int(rng.integers(3, 9))))
            if i % 3 == 0: line += f'   RM {rng.integers(1, 9999)}.{rng.integers(0, 99):02d}'
            d.text((40, y), line, fill=(30, 30, 30), font=font(sz)); y += sz + int(rng.integers(8, 22))
            if i % 3 == 0 and rng.random() < 0.3: d.line((40, y - 4, W - 40, y - 4), fill=(120, 120, 120))
        out.append(('document', np.asarray(im)))
    for i in range(40):                                   # screenshots: bars, boxes, buttons, short labels
        W, H = (390, 844) if i % 2 else (1280, 800)
        im = Image.new('RGB', (W, H), (245, 245, 248) if i % 4 < 2 else (24, 26, 30)); d = ImageDraw.Draw(im)
        fg = (30, 30, 30) if i % 4 < 2 else (230, 230, 230)
        d.rectangle((0, 0, W, 56), fill=tuple(int(v) for v in rng.integers(0, 200, 3)))
        d.text((16, 14), ' '.join(rng.choice(words, 2)).title(), fill=(255, 255, 255), font=font(24))
        y = 80
        while y < H - 80:
            h = int(rng.integers(50, 140))
            d.rounded_rectangle((16, y, W - 16, y + h), radius=10, outline=(150, 150, 160), width=2)
            d.text((30, y + 12), ' '.join(rng.choice(words, int(rng.integers(2, 6)))), fill=fg, font=font(20))
            if rng.random() < 0.5: d.rounded_rectangle((30, y + h - 40, 170, y + h - 10), radius=8, fill=tuple(int(v) for v in rng.integers(0, 200, 3)))
            y += h + 14
        out.append(('screenshot', np.asarray(im)))
    return out
# --- core end ---


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text', required=True); ap.add_argument('--tok', required=True)
    ap.add_argument('--vision'); ap.add_argument('--emb'); ap.add_argument('--ids'); ap.add_argument('--train')
    ap.add_argument('--out', default='web/model/pet_gate.json'); ap.add_argument('--report')
    a = ap.parse_args()
    dog, cat = PET['dog'], PET['cat']; prompts = dog + cat + OTHER
    T = text_embeds(a.text, a.tok, prompts)
    rep = {'prompts': len(prompts)}
    thr = 0.5
    if a.emb:
        E = np.load(a.emb); pd_, pc = gate_probs(E, T, len(dog), len(cat)); pet = pd_ + pc
        rep['train_photos'] = int(len(E))
        rep['pet_prob_quantiles'] = {q: float(np.quantile(pet, float(q))) for q in ['0.001', '0.005', '0.01', '0.05']}
        for t in (0.1, 0.2, 0.3, 0.5):
            rep[f'false_reject_at_{t}'] = float((pet < t).mean())
        if a.ids and a.train:
            import csv
            ids = [r[0] for r in csv.reader(open(a.ids))][1:]
            typ = {r['PetID']: int(r['Type']) for r in csv.DictReader(open(a.train, encoding='utf-8'))}
            is_dog = np.array([typ[i] == 1 for i in ids]); ok = pet >= thr
            for m in (2, 5, 10):   # species call only when one side is m times likelier
                call_dog = pd_ > m * pc; call_cat = pc > m * pd_
                wrong = (call_dog & ~is_dog) | (call_cat & is_dog)
                rep[f'species_wrong_at_ratio_{m}'] = float(wrong[ok].mean())
                rep[f'species_called_at_ratio_{m}'] = float((call_dog | call_cat)[ok].mean())
    if a.vision:
        import onnxruntime as ort
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from clip_prep import prep_rgb
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        sess = ort.InferenceSession(a.vision, so)
        imgs = non_pet_images(); kinds = np.array([k for k, _ in imgs])
        N = np.concatenate([sess.run(None, {'pixel_values': np.stack([prep_rgb(im) for _, im in imgs[i:i + 16]])})[0] for i in range(0, len(imgs), 16)])
        nd, nc = gate_probs(N, T, len(dog), len(cat)); npet = nd + nc
        rep['non_pet_images'] = int(len(imgs))
        for t in (0.1, 0.2, 0.3, 0.5):
            rep[f'false_accept_at_{t}'] = float((npet >= t).mean())
        rep['false_accept_by_kind_at_0.5'] = {k: [int((npet[kinds == k] >= thr).sum()), int((kinds == k).sum())] for k in sorted(set(kinds))}
    json.dump({'scale': SCALE, 'threshold': thr, 'species_ratio': 10, 'n_dog': len(dog), 'n_cat': len(cat), 'prompts': prompts,
               'embeds': [[round(float(v), 4) for v in row] for row in T]}, open(a.out, 'w'), separators=(',', ':'))
    rep['json_bytes'] = os.path.getsize(a.out)
    print(json.dumps(rep, indent=1))
    if a.report: json.dump(rep, open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
