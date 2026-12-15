"""Check origin and scope of the product pages and SWDE sample without a model."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, gzip

def check(up, pkg, swde):
    gt = json.loads((up / 'dataset/ground-truth.json').read_bytes())
    defs = pkg/'definitions'
    tasks = json.loads((defs/'tasks.json').read_bytes())['cases']
    if len(tasks)!=140 or set(gt)!={t['id'] for t in tasks}:
        raise ValueError('Product IDs differ from the upstream set')
    for rel in ('dataset/ground-truth.json','evaluate.py'):
        if (up/rel).read_bytes() != (defs/'upstream'/rel).read_bytes():
            raise ValueError('Mismatched upstream file')
    diffs=[]
    for t in tasks:
        rel = Path('dataset/html')/(t['id']+'.html.gz')
        if t['html_path']!=str(Path('upstream')/rel):
            raise ValueError('Unexpected product path')
        data=(up/rel).read_bytes()
        if data != (defs/t['html_path']).read_bytes() or hashlib.sha256(gzip.decompress(data)).hexdigest()!=t['html_sha256']:
            raise ValueError('Product bytes differ')
        for k in ('sku','availability','price'):
            truth=set(gt[t['id']].get(k,[]))
            if truth!=set(t['reference'].get(k,[])):
                raise ValueError('Original reference differs')
            if truth!=set(t['source_qualified_reference'].get(k,[])):
                diffs.append((t['id'],k))
    seen=set()
    by_site=Counter()
    with swde.open(encoding='utf-8') as stream:
        for line in stream:
            rec=json.loads(line)
            if rec['id'] in seen:
                raise ValueError('Duplicate SWDE page key')
            seen.add(rec['id'])
            by_site[(rec['domain'],rec['site'])]+=1
    return {'product':{'pages_equal':len(gt),'pages_with_revisions':len(set(i for i,k in diffs)),
            'revised_fields':len(diffs),'by_field':Counter(k for i,k in diffs),
            'upstream_labels_and_evaluator_equal':True},
            'swde':{'pages':len(seen),'sites':len(by_site),'domains':len({x for x,y in by_site}),
                    'sites_per_sample_size':dict(Counter(by_site.values())),
                    'manifest_sha256':hashlib.sha256(swde.read_bytes()).hexdigest()}}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ('upstream','distribution','swde'):
        ap.add_argument('--'+opt,type=Path,required=True)
    a=ap.parse_args()
    print(json.dumps(check(a.upstream,a.distribution,a.swde),sort_keys=True,indent=2))
