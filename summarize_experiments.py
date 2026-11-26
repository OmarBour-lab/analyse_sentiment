#!/usr/bin/env python3
"""Construit les comparaisons multi-graines et les chutes de transfert."""
import json, statistics
from pathlib import Path
import pandas as pd
from evaluation import read_jsonl, label_set

ROOT=Path(__file__).resolve().parent
gold={str(r['review_id']):r for r in read_jsonl(ROOT/'data_marc'/'absa_bio_annotateur_b.jsonl') if r.get('split')=='test'}
runs=[]
specs=[('TF-IDF + LR',ROOT/'results'/'baseline','metrics_*.json','macro'),
       ('CamemBERT joint',ROOT/'results'/'joint','metrics_*.json','review_macro_f1_12_labels'),
       ('CamemBERT pipeline',ROOT/'results'/'pipeline','metrics_*.json','review_macro_f1_12_labels')]
for model,directory,pattern,key in specs:
    for path in sorted(directory.glob(pattern)):
        m=json.loads(path.read_text(encoding='utf-8'))
        if 'train_domain' not in m or 'eval_domain' not in m: continue
        score=m['metrics']['macro_f1_12_labels'] if key=='macro' else m.get(key)
        pred_path=directory/f"predictions_{m['train_domain']}_to_{m['eval_domain']}_{m['seed']}.jsonl"
        preds={str(r['review_id']):r for r in read_jsonl(pred_path)} if pred_path.exists() else {}
        pairs=[(gold[rid],preds[rid]) for rid in gold if rid in preds and gold[rid]['domain']==m['eval_domain']]
        exact=sum(label_set(g)==label_set(p,predicted=True) for g,p in pairs)/max(1,len(pairs))
        runs.append({'modele':model,'entrainement':m['train_domain'],'evaluation':m['eval_domain'],'seed':m['seed'],
                     'macro_f1':score,'exact_match':exact,'n_train':m.get('n_train'),'n_test':len(pairs),
                     'per_label':m.get('metrics',{}).get('per_label',m.get('review_per_label',m.get('per_label',{})))})
raw=pd.DataFrame(runs)
if raw.empty: raise SystemExit('Aucun résultat exploitable.')
raw.drop(columns=['per_label']).to_csv(ROOT/'results'/'comparison_runs.csv',index=False)
summary=(raw.groupby(['modele','entrainement','evaluation'],as_index=False)
         .agg(macro_f1_moyenne=('macro_f1','mean'),macro_f1_ecart_type=('macro_f1','std'),
              exact_match_moyen=('exact_match','mean'),n_seeds=('seed','nunique'),n_test=('n_test','mean')))
summary.to_csv(ROOT/'results'/'comparison_3seeds.csv',index=False)
class_rows=[]
for run in runs:
    for label,metrics in run['per_label'].items():
        if isinstance(metrics,dict) and 'f1' in metrics:
            class_rows.append({'modele':run['modele'],'entrainement':run['entrainement'],
                               'evaluation':run['evaluation'],'seed':run['seed'],'label':label,
                               'f1':metrics['f1'],'support':metrics.get('support',0)})
class_df=pd.DataFrame(class_rows)
if not class_df.empty:
    class_df.groupby(['modele','entrainement','evaluation','label'],as_index=False).agg(
        f1_moyen=('f1','mean'),f1_ecart_type=('f1','std'),support_moyen=('support','mean')
    ).to_csv(ROOT/'results'/'classwise_f1_3seeds.csv',index=False)
drop=[]
for (model,source),part in raw.groupby(['modele','entrainement']):
    for seed in sorted(part['seed'].unique()):
        same=part[(part.seed==seed)&(part.evaluation==source)]['macro_f1']
        cross=part[(part.seed==seed)&(part.evaluation!=source)]['macro_f1']
        if len(same) and len(cross):
            drop.append({'modele':model,'source':source,'cible':part[(part.seed==seed)&(part.evaluation!=source)]['evaluation'].iloc[0],
                         'seed':seed,'f1_domaine_source':same.iloc[0],'f1_transfert':cross.iloc[0],
                         'chute_macro_f1':same.iloc[0]-cross.iloc[0]})
pd.DataFrame(drop).to_csv(ROOT/'results'/'transfer_drops_3seeds.csv',index=False)
print(summary.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
print('\nChutes/gains transfert (positif = baisse):')
print(pd.DataFrame(drop).groupby(['modele','source'],as_index=False)['chute_macro_f1'].agg(['mean','std']).to_string(float_format=lambda x:f'{x:.3f}'))
