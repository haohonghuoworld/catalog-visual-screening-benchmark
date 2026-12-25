"""Validate the recorded pilot using product boundaries and raw pair results."""
import csv, json
from pathlib import Path
base=Path(__file__).resolve().parent
s=json.loads((base/'summary.json').read_text())
images=json.loads((base/'images.json').read_text())['images']
pairs=list(csv.DictReader((base/'pairs.csv').open(encoding='utf-8-sig')))
ids={x['id']:x for x in images}
dev={x['group'] for x in images if x['split']=='development'}
test={x['group'] for x in images if x['split']=='held-out'}
assert not dev&test
assert len(set((p['a'],p['b']) for p in pairs))==len(pairs)
for p in pairs:
    a=ids[p['a']];assert a['split']==p['split']
    if p['expected']=='0':
        b=ids[p['b']];assert b['split']==p['split'] and a['group']!=b['group']
    else:assert p['b'].split('@')[0]==p['a']
for name,col in [('sha256','shaDistance'),('dhash','dhashDistance')]:
    for split,key in [('development','development'),('held-out','heldOut')]:
        ps=[p for p in pairs if p['split']==split];t=s['methods'][name]['threshold']
        r=s['methods'][name][key]
        assert r['pairs']==len(ps)
        assert r['truePositive']==sum(p['expected']=='1' and int(p[col])<=t for p in ps)
        assert r['falsePositive']==sum(p['expected']=='0' and int(p[col])<=t for p in ps)
assert s['methods']['sha256']['heldOut']['truePositive']==15
assert len(images)==30 and s['dataset']['failed']==0
result={'status':'passed','checks':['product separation','derived provenance','unique pairs','metric recomputation','source downloads'],'pairs':len(pairs),'images':len(images)}
(base/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
