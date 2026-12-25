import json,re,unicodedata,sys,collections,hashlib
import numpy as np
def nm(s):
    s=unicodedata.normalize('NFKD',s);s=''.join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r'^(the|a|an) ','',' '.join(re.findall(r'\w+',s)))
def hit(g,xs):
    t=nm(g)+' ';return int(any(nm(x) and t.startswith(nm(x)+' ') for x in xs))
bi=json.load(open('binding_items.json')); it={x['item_id']:x for k in('val_bind','test_bind') for x in bi[k]}
T={x['item_id'] for x in bi['test_bind']}
rng=np.random.default_rng(99);I=rng.integers(0,240,(20000,240))
def ci(d,q=.0125): 
    J=I if len(d)==240 else rng.integers(0,len(d),(20000,len(d))); b=d[J].mean(1); return f'{d.mean():.3f} [{np.quantile(b,q):.3f},{np.quantile(b,1-q):.3f}]'
if __name__=='__main__':
  for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)];A=collections.defaultdict(dict);bad=0
    print(f,len(R),{r.get('mode') for r in R},{r.get('smoke') for r in R})
    for r in R:
        x=it[r['item_id']];assert r['item_id'] not in A[r['arm']];A[r['arm']][r['item_id']]=r
        a=hit(r['got'],[x['object_a'],*x['aliases_a']]);b=hit(r['got'],[x['object_b'],*x['aliases_b']]);bad+=(a!=r['hit_asked'])or(b!=r['hit_other']);r['a']=a;r['b']=b
    print('scorer disagreements',bad)
    for arm,d in A.items():
        if set(d)!=T: continue
        ids=sorted(d);a=np.array([d[i]['a'] for i in ids],float);b=np.array([d[i]['b'] for i in ids],float);o=np.array([it[i]['asked_first'] for i in ids])
        print(arm,d[ids[0]]['config'],'asked',ci(a),'other',ci(b),'gap1',ci((a-b)[o]),'gap2',ci((a-b)[~o]))
