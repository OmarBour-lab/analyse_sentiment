#!/usr/bin/env python3
"""Pipeline CamemBERT ABSA : tags BIO d'aspect, puis polarité de chaque aspect."""
import argparse, json, random, gc
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoModelForSequenceClassification
from evaluation import ASPECTS, POLARITIES, LABELS, label_metrics
from seqeval.metrics import f1_score as seq_f1

def read_jsonl(path):
    with open(path,encoding='utf-8') as f: return [json.loads(x) for x in f if x.strip()]

def extract_spans(tags):
    spans=[]; start=None; aspect=None; polarity=None
    def flush(end):
        if start is not None: spans.append((start,end,aspect,polarity))
    for i,tag in enumerate(list(tags)+['O']):
        if tag=='O':
            flush(i); start=aspect=polarity=None; continue
        prefix, cls=tag.split('-',1); parts=cls.split('_')
        asp=parts[0]; pol=parts[1] if len(parts)>1 else None
        if prefix=='B' or asp!=aspect or (polarity is not None and pol!=polarity):
            flush(i); start=i; aspect=asp; polarity=pol
        elif start is None:
            start=i; aspect=asp; polarity=pol
    return spans

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',default='data_marc/absa_bio_annotateur_b.jsonl')
    ap.add_argument('--train-domain',choices=('electronique','mode'),required=True)
    ap.add_argument('--eval-domain',choices=('electronique','mode','both'),required=True)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--token-batch',type=int,default=2); ap.add_argument('--polarity-batch',type=int,default=4)
    ap.add_argument('--max-length',type=int,default=192); ap.add_argument('--model',default='almanach/camembert-base')
    ap.add_argument('--use-synthetic-irony',action='store_true',help='Ajoute les 100 propositions ironiques uniquement au train du classifieur de polarité.')
    ap.add_argument('--synthetic-file',default='data/ironie_synthetique_a_evaluer.jsonl')
    ap.add_argument('--output-dir',default='results/pipeline'); a=ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows=read_jsonl(a.data); tokenizer=AutoTokenizer.from_pretrained(a.model,use_fast=True,local_files_only=True)
    aspect_tags=['O']+[f'{p}-{asp}' for asp in ASPECTS for p in ('B','I')]
    a2i={x:i for i,x in enumerate(aspect_tags)}; i2a={i:x for x,i in a2i.items()}
    p2i={x:i for i,x in enumerate(POLARITIES)}; i2p={i:x for x,i in p2i.items()}
    tr=[r for r in rows if r['domain']==a.train_domain and r['split']=='train']
    dv=[r for r in rows if r['domain']==a.train_domain and r['split']=='dev']
    eval_domains=['electronique','mode'] if a.eval_domain=='both' else [a.eval_domain]
    ev_by_domain={d:[r for r in rows if r['domain']==d and r['split']=='test'] for d in eval_domains}
    if not tr or not dv or any(not ev_by_domain[d] for d in eval_domains): raise ValueError('Un split train/dev/test est vide.')
    def aspect_tag(tag):
        if tag=='O': return 'O'
        pref,cls=tag.split('-',1); return f'{pref}-{cls.split("_")[0]}'
    def encode_tokens(row):
        enc=tokenizer(row['tokens'],is_split_into_words=True,truncation=True,max_length=a.max_length,return_tensors='pt')
        labs=[]; prev=None
        for wid in enc.word_ids(0):
            labs.append(-100 if wid is None or wid==prev else a2i[aspect_tag(row['bio_tags'][wid])]); prev=wid
        return {'input_ids':enc['input_ids'].squeeze(0),'attention_mask':enc['attention_mask'].squeeze(0),'labels':torch.tensor(labs)}
    def collate_tok(batch):
        n=max(len(x['input_ids']) for x in batch); z={}
        for k,pad in [('input_ids',tokenizer.pad_token_id),('attention_mask',0),('labels',-100)]:
            z[k]=torch.stack([torch.nn.functional.pad(x[k],(0,n-len(x[k])),value=pad) for x in batch])
        return z
    def aspect_infer(model, subset):
        encs=[encode_tokens(r) for r in subset]; model.eval(); seqs=[]
        with torch.no_grad():
            for b in DataLoader(encs,batch_size=a.token_batch,collate_fn=collate_tok):
                gold=b['labels']; inp={k:v.to(device) for k,v in b.items() if k!='labels'}
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    pred=model(**inp).logits.argmax(-1).cpu()
                for g,p in zip(gold,pred):
                    keep=g.ne(-100); seqs.append([i2a[int(x)] for x in p[keep]])
        return seqs
    def gold_aspects(row):
        out=[]
        for s,e,asp,pol in extract_spans(row['bio_tags']):
            if pol and s<len(row['offsets']) and e-1<len(row['offsets']):
                start=row['offsets'][s][0]; end=row['offsets'][e-1][1]
                out.append((start,end,asp,pol,row['text'][start:end]))
        return out
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    slug=f'{a.train_domain}_to_{a.eval_domain}_{a.seed}'; tag_ckpt=out/f'aspect_{slug}'
    tagmodel=AutoModelForTokenClassification.from_pretrained(a.model,num_labels=len(a2i),id2label={v:k for k,v in a2i.items()},label2id=a2i,local_files_only=True,ignore_mismatched_sizes=True).to(device)
    opt=torch.optim.AdamW(tagmodel.parameters(),lr=2e-5); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    tr_enc=[encode_tokens(r) for r in tr]; best=-1; best_state=None; selected_aspect_epoch=0
    def aspect_score(rows_,seqs):
        goldsets=[]; predsets=[]
        for row,seq in zip(rows_,seqs):
            goldsets.append({sp[2] for sp in gold_aspects(row)})
            predsets.append({tag.split('-',1)[1] for tag in seq if tag.startswith(('B-','I-'))})
        from sklearn.metrics import f1_score
        return f1_score([[int(x in s) for x in ASPECTS] for s in goldsets],[[int(x in s) for x in ASPECTS] for s in predsets],average='macro',zero_division=0)
    for epoch in range(a.epochs):
        tagmodel.train(); losses=[]
        for b in DataLoader(tr_enc,batch_size=a.token_batch,shuffle=True,collate_fn=collate_tok):
            b={k:v.to(device) for k,v in b.items()}; opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'): loss=tagmodel(**b).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(tagmodel.parameters(),1.0); scaler.step(opt); scaler.update(); losses.append(float(loss.detach().cpu()))
        score=aspect_score(dv,aspect_infer(tagmodel,dv)); print(f'aspect_epoch={epoch+1} loss={np.mean(losses):.4f} dev_macro_f1={score:.4f}')
        if score>best: best=score; selected_aspect_epoch=epoch+1; best_state={k:v.detach().cpu().clone() for k,v in tagmodel.state_dict().items()}
    best_aspect_dev=best
    tagmodel.load_state_dict(best_state); tagmodel.save_pretrained(tag_ckpt); tokenizer.save_pretrained(tag_ckpt)
    test_aspect_by_domain={d:aspect_infer(tagmodel,ev_by_domain[d]) for d in eval_domains}
    del tagmodel,opt,scaler; gc.collect(); torch.cuda.empty_cache()
    # Stage 2 trains polarity on gold aspect mentions, using the review and its aspect text as a pair.
    def mentions(subset):
        xs=[]; ys=[]
        for row in subset:
            for _,_,asp,pol,text in gold_aspects(row): xs.append((row['text'],text)); ys.append(p2i[pol])
        return xs,ys
    xtr,ytr=mentions(tr); xdv,ydv=mentions(dv)
    synthetic_count=0
    if a.use_synthetic_irony:
        synth_path=Path(a.synthetic_file)
        synth=read_jsonl(synth_path) if synth_path.exists() else []
        aspect_fr={'PRIX':'prix','LIVRAISON':'livraison','QUALITE':'qualité','SERVICE':'service'}
        for item in synth:
            asp=item.get('aspect_cible'); interp=item.get('interpretation_attendue','')
            if asp in aspect_fr and 'NEG' in interp.upper():
                xtr.append((item['texte'],aspect_fr[asp])); ytr.append(p2i['NEG']); synthetic_count+=1
    if not xtr or not xdv: raise ValueError('Aucune mention aspect-polarité disponible pour le classifieur.')
    def enc_pairs(pairs): return [tokenizer(text,asp,truncation=True,max_length=a.max_length) for text,asp in pairs]
    def collate_cls(items):
        return tokenizer.pad({'input_ids':[x['input_ids'] for x in items],'attention_mask':[x['attention_mask'] for x in items]},padding=True,return_tensors='pt')
    tr_pair=enc_pairs(xtr); dv_pair=enc_pairs(xdv)
    polmodel=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=3,id2label=i2p,label2id=p2i,local_files_only=True,ignore_mismatched_sizes=True).to(device)
    opt=torch.optim.AdamW(polmodel.parameters(),lr=2e-5); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    train_ds=[(x,int(y)) for x,y in zip(tr_pair,ytr)]; best=-1; best_state=None; selected_pol_epoch=0
    def polarity_eval(encs,labels):
        polmodel.eval(); pred=[]
        with torch.no_grad():
            for start in range(0,len(encs),a.polarity_batch):
                b=collate_cls(encs[start:start+a.polarity_batch]); b={k:v.to(device) for k,v in b.items()}
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    pred.extend(polmodel(**b).logits.argmax(-1).cpu().tolist())
        from sklearn.metrics import f1_score
        return f1_score(labels,pred,labels=list(range(3)),average='macro',zero_division=0),pred
    for epoch in range(a.epochs):
        polmodel.train(); order=np.random.permutation(len(train_ds)); losses=[]
        for start in range(0,len(order),a.polarity_batch):
            ix=order[start:start+a.polarity_batch]; b=collate_cls([tr_pair[i] for i in ix]); b={k:v.to(device) for k,v in b.items()}; b['labels']=torch.tensor([ytr[i] for i in ix],device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'): loss=polmodel(**b).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(polmodel.parameters(),1.0); scaler.step(opt); scaler.update(); losses.append(float(loss.detach().cpu()))
        score,_=polarity_eval(dv_pair,ydv); print(f'polarity_epoch={epoch+1} loss={np.mean(losses):.4f} dev_macro_f1={score:.4f}')
        if score>best: best=score; selected_pol_epoch=epoch+1; best_state={k:v.detach().cpu().clone() for k,v in polmodel.state_dict().items()}
    best_polarity_dev=best
    polmodel.load_state_dict(best_state); pol_ckpt=out/f'polarity_{slug}'; polmodel.save_pretrained(pol_ckpt); tokenizer.save_pretrained(pol_ckpt)
    del opt,scaler; gc.collect(); torch.cuda.empty_cache()
    # Assign polarity to aspect spans found by stage 1 (no gold spans at test time).
    for eval_domain in eval_domains:
        ev=ev_by_domain[eval_domain]; test_mentions=[]
        for row,seq in zip(ev,test_aspect_by_domain[eval_domain]):
            for s,e,asp,_ in extract_spans(seq):
                if s<len(row['offsets']) and e-1<len(row['offsets']):
                    st=row['offsets'][s][0]; en=row['offsets'][e-1][1]; test_mentions.append((row,st,en,asp,row['text'][st:en]))
        pairs=enc_pairs([(r['text'],text) for r,st,en,asp,text in test_mentions])
        _,pol_preds=polarity_eval(pairs,[0]*len(pairs)) if pairs else (0,[])
        pred_by_id=defaultdict(set)
        for (row,st,en,asp,text),pi in zip(test_mentions,pol_preds): pred_by_id[row['review_id']].add(f'{asp}_{i2p[pi]}')
        goldsets=[set(r.get('labels',[])) for r in ev]; predsets=[pred_by_id[r['review_id']] for r in ev]; metrics=label_metrics(goldsets,predsets)
        result={'model':'camembert_pipeline_aspect_then_polarity','train_domain':a.train_domain,'eval_domain':eval_domain,'seed':a.seed,'epochs':a.epochs,'selected_aspect_epoch':selected_aspect_epoch,'selected_polarity_epoch':selected_pol_epoch,'n_train':len(tr),'n_eval':len(ev),'n_polarity_train_mentions':len(ytr),'n_synthetic_irony_train':synthetic_count,'device':str(device),'review_macro_f1_12_labels':metrics['macro_f1_12_labels'],'per_label':metrics['per_label'],'aspect_dev_macro_f1':best_aspect_dev,'polarity_dev_macro_f1':best_polarity_dev}
        eval_slug=f'{a.train_domain}_to_{eval_domain}_{a.seed}'
        (out/f'metrics_{eval_slug}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        with (out/f'predictions_{eval_slug}.jsonl').open('w',encoding='utf-8') as f:
            for row,labels in zip(ev,predsets): f.write(json.dumps({'review_id':row['review_id'],'product_id':row.get('product_id'),'domain':row['domain'],'split':row['split'],'text':row['text'],'pred_labels':sorted(labels)},ensure_ascii=False)+'\n')
        print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
