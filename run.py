"""Reproducible CPU-only catalog photo screening pilot. No external model/API."""
import concurrent.futures, csv, hashlib, io, json, platform, statistics, time
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
import requests

BASE = Path(__file__).resolve().parent
SOURCES = [('Catfield',Path('D:/Catfield-iOS/App/Shop/CatfieldCatalog.json')),('Dogfield',Path('D:/Dogfield-iOS/App/Resources/DogfieldCatalog.json'))]

def pct(values, p=.95):
    return sorted(values)[min(len(values)-1, int((len(values)-1)*p+.999))] if values else None

def features(raw):
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    small=im.convert('L').resize((9,8),Image.Resampling.LANCZOS)
    px=list(small.getdata()); bits=0
    for y in range(8):
        for x in range(8): bits=(bits<<1)|int(px[y*9+x]>px[y*9+x+1])
    return hashlib.sha256(raw).hexdigest(), bits, im

def main():
    started=time.perf_counter(); run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    cache=BASE/'private-images';cache.mkdir(exist_ok=True)
    specs=[];products=[]; source_records=[]
    for brand,path in SOURCES:
        raw=path.read_bytes();d=json.loads(raw)
        source_records.append({'brand':brand,'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()})
        for p in d['products']:
            key=brand+':'+p['id'];products.append(key)
            for i,url in enumerate(p['images'][:6]):specs.append({'id':key+':'+str(i),'brand':brand,'productId':p['id'],'group':key,'url':url})
    groups=sorted(set(products)); dev=set(groups[::2])
    def fetch(s):
        try:
            f=cache/(hashlib.sha256(s['url'].encode()).hexdigest()+'.bin')
            if not f.exists():
                r=requests.get(s['url'],timeout=15);r.raise_for_status()
                if len(r.content)>20_000_000:raise ValueError('image too large')
                Image.open(io.BytesIO(r.content)).verify();f.write_bytes(r.content)
            raw=f.read_bytes();sha,dh,im=features(raw)
            return dict(s,file=str(f.relative_to(BASE)),sha256=sha,width=im.width,height=im.height,split='development' if s['group'] in dev else 'held-out'),raw
        except Exception as e:return dict(s,error=type(e).__name__+': '+str(e)[:100]),None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: fetched=list(pool.map(fetch,specs))
    assets={}; images=[];failed=[]
    for rec,raw in fetched:
        if raw is None:failed.append(rec);continue
        images.append(rec);assets[rec['id']]=raw
    pairs=[]
    for rec in images:
        raw=assets[rec['id']];im=Image.open(io.BytesIO(raw)).convert('RGB')
        for kind in ['exact','jpeg','resize','crop']:
            changed=im
            if kind=='resize':changed=im.resize((max(32,im.width//2),max(32,im.height//2)))
            if kind=='crop':
                w,h=im.size;changed=im.crop((int(w*.08),int(h*.08),int(w*.92),int(h*.92)))
            out=io.BytesIO();changed.save(out,format='JPEG',quality=65)
            b=raw if kind=='exact' else out.getvalue()
            key=rec['id']+'@'+kind;assets[key]=b
            pairs.append({'a':rec['id'],'b':key,'split':rec['split'],'kind':kind,'expected':1,'labelBasis':'synthetic same source transformation'})
    # Cross-product references are weak negatives, not human-confirmed variant labels.
    for i,a in enumerate(images):
        choices=[b for b in images if b['split']==a['split'] and b['group']!=a['group'] and b['sha256']!=a['sha256'] and b['id']>a['id']]
        for b in choices:pairs.append({'a':a['id'],'b':b['id'],'split':a['split'],'kind':'cross-product','expected':0,'labelBasis':'distinct catalog product IDs; weak label, no human review'})
    feat={k:features(v)[:2] for k,v in assets.items()}
    for p in pairs:
        p['shaDistance']=int(feat[p['a']][0]!=feat[p['b']][0]);p['dhashDistance']=(feat[p['a']][1]^feat[p['b']][1]).bit_count()
    def metric(ps,field,threshold):
        pos=[p for p in ps if p['expected']];neg=[p for p in ps if not p['expected']]
        tp=sum(p[field]<=threshold for p in pos);fp=sum(p[field]<=threshold for p in neg)
        return {'pairs':len(ps),'positives':len(pos),'negatives':len(neg),'truePositive':tp,'falsePositive':fp,'falseNegative':len(pos)-tp,'recall':tp/len(pos) if pos else None,'weakNegativeFalseAlarmRate':fp/len(neg) if neg else None}
    development=[p for p in pairs if p['split']=='development'];held=[p for p in pairs if p['split']=='held-out']
    choices=[]
    for t in range(25):
        m=metric(development,'dhashDistance',t)
        score=m['recall']-(m['weakNegativeFalseAlarmRate'] or 0)
        choices.append((score,-t,t))
    threshold=max(choices)[2] if choices else 0
    methods={}
    for name,field,t in [('sha256','shaDistance',0),('dhash','dhashDistance',threshold)]:
        methods[name]={'threshold':t,'development':metric(development,field,t),'heldOut':metric(held,field,t),'byTransformation':{k:metric([p for p in held if p['kind']==k],field,t) for k in ['exact','jpeg','resize','crop','cross-product']}}
    latency=[]
    for _ in range(5):
        for rec in images:
            t=time.perf_counter();features(assets[rec['id']]);latency.append((time.perf_counter()-t)*1000)
    notes=['Internal engineering pilot. Source photo redistribution and ownership are not verified. No photos are embedded in the public report.','Labels are generated from transformations and distinct product IDs. No human-labeled near-identical color or size variants were evaluated.','Product ID split prevents known product overlap, but broader product families and upstream photo provenance were not manually verified.','This is SHA-256 and 64-bit difference hashing on CPU. No neural image encoder, training, ONNX, TensorRT or NVIDIA GPU has run.','Threshold selected on development data only. Small held-out sample and weak negatives limit conclusions.','Latency includes image decoding and both features in memory, excludes network download and disk reads. Five serial passes, no warm-up exclusion.','No cloud compute was provisioned. Cost per 1,000 images and human review time are unmeasured.']
    summary={'schemaVersion':1,'runId':run_id,'status':'completed' if held else 'insufficient-data','dataset':{'sources':source_records,'products':len({x['group'] for x in images}),'images':len(images),'failed':len(failed),'developmentGroups':len(dev),'heldOutGroups':len(set(groups)-dev),'developmentPairs':len(development),'heldOutPairs':len(held)},'methods':methods,'latency':{'samples':len(latency),'meanMs':statistics.mean(latency) if latency else None,'p95Ms':pct(latency),'definition':'in-memory decode plus SHA256 and dHash extraction per image'},'environment':{'python':platform.python_version(),'platform':platform.platform(),'processor':platform.processor()},'limitations':notes,'artifacts':{'report':'report.html','english':'NVIDIA-CPU-Supplement.md','pairs':'pairs.csv','index':'images.json'},'elapsedSeconds':time.perf_counter()-started}
    (BASE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (BASE/'images.json').write_text(json.dumps({'images':images,'failed':failed},ensure_ascii=False,indent=2),encoding='utf-8')
    with (BASE/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]) if pairs else ['a','b']);w.writeheader();w.writerows(pairs)
    rows=[]
    for name,m in methods.items():
        r=m['heldOut'];rows.append(f"| {name} | {m['threshold']} | {r['truePositive']} / {r['positives']} | {r['falsePositive']} / {r['negatives']} |")
    errors=[dict(p,method=name) for name,field,t in [('sha256','shaDistance',0),('dhash','dhashDistance',threshold)] for p in pairs if int(p[field]<=t)!=p['expected']]
    (BASE/'errors.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
    report='''# Haohonghuo World | CPU catalog image screening pilot

Internal technical supplement. Photo usage rights require confirmation before external sharing. This report contains no source photos.

We completed an initial CPU experiment using images mapped to the Catfield and Dogfield iOS catalog snapshots. The goal was to test whether simple image fingerprints can flag transformed copies for human review. The experiment creates exact-copy, JPEG, resized and center-cropped examples. Distinct catalog product IDs provide weak negative examples. These labels were generated automatically and have not been validated by a merchandiser.

''' + f"Run {run_id}. Source images {len(images)} across {summary['dataset']['products']} product IDs. Development pairs {len(development)}, held-out pairs {len(held)}. Product groups are split before transformations.\n\n" + '''| Method | Distance threshold | Held-out detected duplicates | Held-out weak-negative alarms |
|---|---|---|---|
'''+'\n'.join(rows)+f"\n\nPer-image in-memory decoding and extraction p95 {summary['latency']['p95Ms']:.3f} ms across {len(latency)} measurements on {platform.processor()}. This combines SHA-256 and difference hashing and does not measure cloud request latency.\n\n"+'''The hash baseline gives us an inspectable starting point. Cropping failures and weak-negative alarms are candidates for further review. We do not claim that the current data proves reliable SKU or variant recognition. A human must approve catalog changes.

Our next step is to verify photo rights, annotate confusing colors and sizes, and reserve a product-family holdout. We would then compare a licensed image encoder on CPU with the same encoder on compatible NVIDIA hardware using ONNX and TensorRT. Neither Catfield nor Dogfield currently deploys NVIDIA acceleration. No GPU performance gain or model quality improvement has been measured.

We would welcome advice on a suitable encoder, model export and profiling. We will retain the CPU baseline if the GPU does not provide a practical benefit.

Limitations

'''+'\n'.join('- '+x for x in notes)
    (BASE/'NVIDIA-CPU-Supplement.md').write_text(report,encoding='utf-8')
    import markdown
    html='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Haohonghuo CPU image pilot</title><style>body{max-width:940px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#173d3b;background:#f7faf7}h1{line-height:1.25}table{width:100%;border-collapse:collapse;background:white}th,td{padding:12px;text-align:left;border-bottom:1px solid #abc}a{color:#006a62}li{margin-bottom:12px}</style>'+markdown.markdown(report,extensions=['tables'])+'<p><a href="summary.json">Machine-readable results</a> · <a href="pairs.csv">Pair observations</a></p></html>'
    (BASE/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
