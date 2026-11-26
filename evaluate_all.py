#!/usr/bin/env python3
"""Évalue toutes les prédictions enregistrées, avec bootstrap et erreurs exportées."""
import json, random
from pathlib import Path
from evaluation import read_jsonl, label_set, label_metrics

ROOT=Path(__file__).resolve().parent
gold_rows=read_jsonl(ROOT/'data_marc'/'absa_bio_annotateur_b.jsonl')
pred_dirs=[('baseline',ROOT/'results'/'baseline'),('joint',ROOT/'results'/'joint'),
           ('pipeline',ROOT/'results'/'pipeline'),('pipeline_synthetic',ROOT/'results'/'pipeline_synthetic'),
           ('dapt',ROOT/'results'/'dapt_absa')]
out=ROOT/'results'/'evaluation'; out.mkdir(parents=True,exist_ok=True)
done=0
for model,directory in pred_dirs:
    if not directory.exists(): continue
    for path in sorted(directory.glob('predictions_*.jsonl')):
        pred_rows=read_jsonl(path); by_id={str(r['review_id']):r for r in pred_rows}
        matched=[(r,by_id[str(r['review_id'])]) for r in gold_rows
                 if r.get('split')=='test' and str(r['review_id']) in by_id]
        if not matched: continue
        gs=[label_set(g) for g,p in matched]; ps=[label_set(p,predicted=True) for g,p in matched]
        metrics=label_metrics(gs,ps)
        for values in metrics['per_label'].values():
            values['binary_confusion_matrix']=[[values['tn'],values['fp']],[values['fn'],values['tp']]]
        rng=random.Random(42); boots=[]
        for _ in range(1000):
            sample=[rng.randrange(len(gs)) for _ in range(len(gs))]
            boots.append(label_metrics(gs,ps,sample)['macro_f1_12_labels'])
        boots.sort(); ci={'replicates':len(boots),'seed':42,'low':boots[24],'high':boots[974]}
        slug=path.stem.removeprefix('predictions_')
        report={'model_group':model,'prediction_file':str(path.relative_to(ROOT)),
                'n_gold':sum(r.get('split')=='test' for r in gold_rows),'n_matched':len(matched),
                'metrics':metrics,'bootstrap_macro_f1_95ci':ci}
        (out/f'{model}_{slug}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        errs=[]
        for (g,p),gset,pset in zip(matched,gs,ps):
            if gset!=pset:
                errs.append({'review_id':g['review_id'],'product_id':g.get('product_id'),'domain':g.get('domain'),
                             'text':g.get('text'),'gold':sorted(gset),'predicted':sorted(pset),
                             'missing':sorted(gset-pset),'extra':sorted(pset-gset)})
        (out/f'errors_{model}_{slug}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in errs),encoding='utf-8')
        done+=1
print(f'Configurations évaluées : {done}; rapports bootstrap/confusions dans {out}')
