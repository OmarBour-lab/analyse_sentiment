#!/usr/bin/env python3
"""Calcule les erreurs par phénomènes annotés pour chaque fichier de prédictions."""
import json
from pathlib import Path
from collections import defaultdict
from evaluation import read_jsonl, label_set

ROOT=Path(__file__).resolve().parent
gold_rows=[r for r in read_jsonl(ROOT/'data_marc'/'absa_bio_annotateur_b.jsonl') if r.get('split')=='test']
annotations=json.loads((ROOT/'data_marc'/'annotations_annotateur_b_normalisees.json').read_text(encoding='utf-8'))
flags_by_id=defaultdict(set)
for item in annotations:
    rid=str(item.get('data',{}).get('review_id',''))
    for ann in item.get('annotations',[]):
        for res in ann.get('result',[]):
            if res.get('from_name')=='flags': flags_by_id[rid].update(res.get('value',{}).get('choices',[]))
out=ROOT/'results'/'analysis'; out.mkdir(parents=True,exist_ok=True)
directories=['baseline','joint','pipeline','pipeline_synthetic','dapt_absa']
done=0
for folder in directories:
    directory=ROOT/'results'/folder
    if not directory.exists(): continue
    for path in sorted(directory.glob('predictions_*.jsonl')):
        preds={str(r['review_id']):r for r in read_jsonl(path)}; groups=defaultdict(list); errors=[]
        for row in gold_rows:
            rid=str(row['review_id'])
            if rid not in preds: continue
            g=label_set(row); p=label_set(preds[rid],predicted=True); mismatch=g!=p; flags=flags_by_id[rid]
            errors.append({'review_id':rid,'product_id':row.get('product_id'),'domain':row.get('domain'),'text':row.get('text'),
                           'gold':sorted(g),'predicted':sorted(p),'missing':sorted(g-p),'extra':sorted(p-g),
                           'flags':sorted(flags),'error':mismatch})
            for flag in ('ironie','negation','aspect_implicite'):
                groups[flag+'_flagged'].append(mismatch) if flag in flags else groups[flag+'_not_flagged'].append(mismatch)
        report={k:{'n':len(v),'n_errors':sum(v),'review_exact_error_rate':sum(v)/len(v) if v else None} for k,v in sorted(groups.items())}
        report['n_matched']=len(errors); report['n_prediction_mismatches']=sum(e['error'] for e in errors)
        report['test_flag_support']={f:sum(f in flags_by_id[str(r['review_id'])] for r in gold_rows) for f in ('ironie','negation','aspect_implicite')}
        slug=f'{folder}_{path.stem.removeprefix("predictions_")}'
        (out/f'error_subgroups_{slug}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        (out/f'error_examples_{slug}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in errors if x['error']),encoding='utf-8')
        done+=1
print(f'Analyses de sous-groupes : {done}; rapports dans {out}')
