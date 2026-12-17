import re, json, glob, os, numpy as np, pandas as pd
R='data/raw/petfinder-adoption-prediction'
TAB=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize',
     'FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State',
     'VideoAmt','PhotoAmt']
KW={'kw_vacc':r'vaccin','kw_deworm':r'deworm','kw_steril':r'spay|neuter|steril',
    'kw_friendly':r'friendly|gentle|loving|affection|sweet','kw_playful':r'playful|active|energetic',
    'kw_trained':r'toilet|litter|potty|trained','kw_urgent':r'urgent|asap|please|help',
    'kw_contact':r'call|whatsapp|contact|sms|pm me|\bwa\b','kw_family':r'kid|child|family',
    'kw_health':r'sick|injur|blind|disab|skin|wound|lame','kw_stray':r'stray|abandon|rescued|found'}
def text_feats(desc, name):
    d=desc if isinstance(desc,str) else ''; n=name if isinstance(name,str) else ''
    dl=d.lower(); f={}
    f['desc_len']=len(d); f['desc_words']=len(d.split())
    f['desc_sent']=len(re.findall(r'[.!?]+',d)); f['desc_excl']=d.count('!')
    letters=[c for c in d if c.isalpha()]
    f['desc_upper']=(sum(c.isupper() for c in letters)/len(letters)) if letters else 0.0
    f['desc_nonascii']=(sum(ord(c)>127 for c in d)/len(d)) if d else 0.0
    f['desc_digits']=sum(c.isdecimal() for c in d)
    for k,p in KW.items(): f[k]=1 if re.search(p,dl) else 0
    nl=n.lower().strip()
    f['name_len']=len(n); f['name_missing']=1 if (nl=='' or 'no name' in nl or nl in('unnamed','none','nil')) else 0
    f['name_has_digit']=1 if any(c.isdecimal() for c in n) else 0
    return f
def build(df):
    X=df[TAB].copy().astype(float)
    T=pd.DataFrame([text_feats(d,n) for d,n in zip(df['Description'],df['Name'])],index=df.index)
    X=pd.concat([X,T],axis=1)
    X['fee_free']=(df['Fee']==0).astype(float)
    X['age_years']=df['Age']/12.0
    return X
def api_feats(df):
    """Google Vision + NL sentiment features -- ABLATION ONLY (needs paid APIs at serve time)."""
    rows=[]
    for pid in df['PetID']:
        r={}
        p=f'{R}/train_sentiment/{pid}.json'
        if os.path.exists(p):
            s=json.load(open(p))['documentSentiment']; r['sent_score']=s['score']; r['sent_mag']=s['magnitude']
        p=f'{R}/train_metadata/{pid}-1.json'
        if os.path.exists(p):
            m=json.load(open(p)); la=m.get('labelAnnotations',[])
            r['vis_top_score']=la[0]['score'] if la else np.nan; r['vis_nlabels']=len(la)
            ch=m.get('cropHintsAnnotation',{}).get('cropHints',[])
            r['vis_crop_conf']=ch[0].get('confidence',np.nan) if ch else np.nan
            r['vis_crop_imp']=ch[0].get('importanceFraction',np.nan) if ch else np.nan
            cols=m.get('imagePropertiesAnnotation',{}).get('dominantColors',{}).get('colors',[])
            r['vis_dom_frac']=cols[0].get('pixelFraction',np.nan) if cols else np.nan
        rows.append(r)
    return pd.DataFrame(rows,index=df.index)
