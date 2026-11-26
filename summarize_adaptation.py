#!/usr/bin/env python3
"""Compare, seed 42, fine-tuning seul vs pré-entraînement MLM dans le domaine cible."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
cases=[('electronique','mode'),('mode','electronique')]
rows=[]
for source,target in cases:
    slug=f'{source}_to_{target}_42'
    baseline=json.loads((ROOT/'results'/'joint'/f'metrics_{slug}.json').read_text(encoding='utf-8'))
    source_run=json.loads((ROOT/'results'/'joint'/f'metrics_{source}_to_{source}_42.json').read_text(encoding='utf-8'))
    dapt=json.loads((ROOT/'results'/'dapt_absa'/f'metrics_{slug}.json').read_text(encoding='utf-8'))
    base=baseline['review_macro_f1_12_labels']; adapted=dapt['review_macro_f1_12_labels']
    rows.append({'source':source,'target':target,'seed':42,'sans_DAPT':base,'avec_DAPT':adapted,
                 'delta_DAPT':adapted-base,'selected_epoch_base':source_run.get('selected_epoch'),
                 'selected_epoch_DAPT':dapt.get('selected_epoch'),'n_unlabeled_MLM':1500})
out=ROOT/'results'/'adaptation_ablation.csv'; pd.DataFrame(rows).to_csv(out,index=False)
print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.3f}'))
print(f'\nÉcrit : {out}')
