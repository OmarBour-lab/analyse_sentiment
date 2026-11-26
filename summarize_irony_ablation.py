#!/usr/bin/env python3
"""Compare pipeline sans/avec augmentation synthétique, graine 42."""
import json
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parent; rows=[]
for target in ('electronique','mode'):
    slug=f'electronique_to_{target}_42'
    base=json.loads((root/'results'/'pipeline'/f'metrics_{slug}.json').read_text(encoding='utf-8'))
    aug=json.loads((root/'results'/'pipeline_synthetic'/f'metrics_{slug}.json').read_text(encoding='utf-8'))
    b_err=json.loads((root/'results'/'analysis'/f'error_subgroups_pipeline_{slug}.json').read_text(encoding='utf-8'))
    a_err=json.loads((root/'results'/'analysis'/f'error_subgroups_pipeline_synthetic_{slug}.json').read_text(encoding='utf-8'))
    rows.append({'target_domain':target,'seed':42,'real_macro_f1':base['review_macro_f1_12_labels'],
                 'synthetic_augmented_macro_f1':aug['review_macro_f1_12_labels'],
                 'delta_macro_f1':aug['review_macro_f1_12_labels']-base['review_macro_f1_12_labels'],
                 'n_synthetic_train':aug.get('n_synthetic_irony_train',0),
                 'natural_irony_test_n':a_err.get('ironie_flagged',{}).get('n',0),
                 'natural_irony_exact_error_rate':a_err.get('ironie_flagged',{}).get('review_exact_error_rate')})
out=root/'results'/'synthetic_irony_ablation.csv'; pd.DataFrame(rows).to_csv(out,index=False)
print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.3f}'))
print(f'\nÉcrit : {out}. Les synthétiques sont train-only; les labels attendus sont faibles et non revus humainement.')
