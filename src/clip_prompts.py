import numpy as np, json, onnxruntime as ort
from tokenizers import Tokenizer
M='models/clip'
PROMPTS={
 'zs_cage':'a photo of a pet behind cage bars','zs_collage':'a collage of several photos',
 'zs_text':'a photo with text written on it','zs_closeup':'a close-up photo of a pet\'s face',
 'zs_eyecontact':'a photo of a pet looking at the camera','zs_blurry':'a blurry photo',
 'zs_dark':'a dark, poorly lit photo','zs_bright':'a bright, well-lit photo',
 'zs_plainbg':'a photo of a pet on a plain background','zs_messy':'a photo of a pet in a messy room',
 'zs_outdoor':'a photo of a pet outdoors','zs_held':'a photo of a pet being held by a person',
 'zs_puppy':'a photo of a puppy','zs_kitten':'a photo of a kitten','zs_adultdog':'a photo of an adult dog',
 'zs_adultcat':'a photo of an adult cat','zs_sick':'a photo of a sick or injured animal',
 'zs_happy':'a photo of a cute, happy pet','zs_pro':'a professional photo of a pet',
 'zs_group':'a photo of several animals together','zs_sleeping':'a photo of a sleeping pet'}
tok=Tokenizer.from_file(f'{M}/tokenizer.json'); sess=ort.InferenceSession(f'{M}/text_model_quantized.onnx')
T={}
for k,p in PROMPTS.items():
    ids=np.array([tok.encode(p).ids],np.int64)
    e=sess.run(None,{'input_ids':ids})[0][0]; T[k]=(e/np.linalg.norm(e)).tolist()
json.dump(dict(prompts=PROMPTS,embeds=T),open('models/clip_prompts.json','w'))
print('prompt embeddings:',len(T),'| example token ids:',tok.encode(PROMPTS['zs_cage']).ids)
