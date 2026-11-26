#!/usr/bin/env python3
"""Pré-entraînement continu MLM CamemBERT sur des avis non annotés du domaine cible."""
import argparse, json, random, gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=('electronique','mode'),required=True)
    p.add_argument('--input',default=None); p.add_argument('--model',default='almanach/camembert-base')
    p.add_argument('--max-reviews',type=int,default=1500); p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--max-length',type=int,default=128); p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--output-dir',default='results/dapt'); a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    source=Path(a.input or f'data_marc/unlabeled_{a.domain}.txt')
    texts=[x.strip() for x in source.read_text(encoding='utf-8').splitlines() if x.strip()]
    if len(texts)>a.max_reviews: texts=random.Random(a.seed).sample(texts,a.max_reviews)
    if not texts: raise ValueError(f'Corpus non annoté vide: {source}')
    tok=AutoTokenizer.from_pretrained(a.model,use_fast=True,local_files_only=True)
    enc=tok(texts,truncation=True,max_length=a.max_length,add_special_tokens=True)
    ds=[{'input_ids':x,'attention_mask':[1]*len(x)} for x in enc['input_ids']]
    collator=DataCollatorForLanguageModeling(tokenizer=tok,mlm=True,mlm_probability=0.15)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=True,collate_fn=collator)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=AutoModelForMaskedLM.from_pretrained(a.model,local_files_only=True).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    for epoch in range(a.epochs):
        model.train(); losses=[]
        for step,batch in enumerate(loader,1):
            batch={k:v.to(device) for k,v in batch.items()}; opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                loss=model(**batch).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update(); losses.append(float(loss.detach().cpu()))
            if step%100==0: print(f'epoch={epoch+1} step={step}/{len(loader)} mean_loss={np.mean(losses):.4f}',flush=True)
        print(f'epoch={epoch+1} mean_mlm_loss={np.mean(losses):.4f}',flush=True)
    out=Path(a.output_dir)/f'camembert_mlm_{a.domain}_{a.seed}'; out.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(out); tok.save_pretrained(out)
    result={'method':'domain_adaptive_pretraining_mlm','domain':a.domain,'seed':a.seed,'n_reviews':len(texts),'epochs':a.epochs,'max_length':a.max_length,'batch_size':a.batch_size,'device':str(device),'last_epoch_mlm_loss':float(np.mean(losses)),'model_path':str(out)}
    (out/'training_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
