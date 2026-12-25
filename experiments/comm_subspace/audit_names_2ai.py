# independent 2A-i recount: python names.py <raw.jsonl>...   (run from comm_subspace)
import json,sys,collections,re
import numpy as np
from audit_bind import hit,nm
s=json.load(open('splits_2a.json'))
ours={nm(re.sub(r'\(.*?\)','',json.loads(l)['name'])) for l in open('../concept_gap/entities.jsonl')}
FA=[f for f in map(json.loads,open('../deep_name/data/facts.jsonl')) if nm(re.sub(r'^the (novel|film|book) ','',f['subject'])) not in ours]
assert len(FA)==s['n_facts_filtered'],(len(FA),s['n_facts_filtered'])
SP={k:{'2ai_%d'%i:FA[i] for i in s[k]} for k in('val','test')}
SMK={k:{'2ai_%d'%i:FA[i] for i in s['smoke_'+k]} for k in('val','test')}
def cl_ci(d,cl,q=.0125,B=20000):
    u,inv=np.unique(cl,return_inverse=True);S=np.bincount(inv,d);N=np.bincount(inv).astype(float)
    g=np.random.default_rng(7);out=[]
    for _ in range(B//2000):
        J=g.integers(0,len(u),(2000,len(u)));out.append(S[J].sum(1)/N[J].sum(1))
    b=np.concatenate(out);return d.mean(),np.quantile(b,q),np.quantile(b,1-q)
f3=lambda t:'%+.4f [%+.4f, %+.4f]'%t
strip=lambda x:nm(re.sub(r'^\s*(the )?(novel|film|book) ','',x.strip(),flags=re.I))
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)];A=collections.defaultdict(dict);bad=meta=0;first={}
    for r in R:
        x=(SMK if r['smoke'] else SP)[r['split']][r['item_id']];k=(r['split'],r['arm']);assert r['item_id'] not in A[k],(k,r['item_id'])
        A[k][r['item_id']]=r;r['h']=hit(r['got'] or '',[r['want'],*r['aliases']]) if r.get('got') is not None else None
        if r['h'] is not None: bad+=r['h']!=r['hit']
        meta+=(r['cluster_id'],r['want'],r['aliases'])!=(x['subject'],x['object'],x['aliases'])
        if r['split']=='val' and r['arm'].startswith('val_'): first.setdefault(r['config'],len(first))
    print('\n##',f,len(R),'rows',{r['mode'] for r in R},{r['layer_pair'] for r in R},'scorer disagreements',bad,'source-fact mismatches',meta)
    V={c:np.mean([r['h'] for r in A['val','val_'+c].values()]) for c in first};n={len(A['val','val_'+c]) for c in first}
    full=lambda c:c.startswith('ridge') or c=='rotation'
    F=[c for c in first if full(c)];L=[c for c in first if not full(c)];print('val configs',len(F),len(L),'items each',n,'of',len(SP['val']))
    pick=lambda C:max(C,key=lambda c:(V[c],-first[c]));bf,bl=pick(F),pick(L)
    print('val pick full',bf,round(V[bf],4),'ties',[c for c in F if V[c]==V[bf]],'| low',bl,round(V[bl],4),'ties',[c for c in L if V[c]==V[bl]],'| legacy',round(V['ridge_scaled_lam0.1'],4))
    T={k[1]:d for k,d in A.items() if k[0]=='test'};H={}
    for a,d in T.items():
        ids=sorted(d);cl=np.array([d[i]['cluster_id'] for i in ids]);yr=np.array([d[i]['is_year'] for i in ids])
        if d[ids[0]].get('got') is None: continue
        h=np.array([d[i]['h'] for i in ids],float);H[a]=(ids,h,cl,yr)
        e='';
        if d[ids[0]].get('echo_raw') is not None:
            ex=[nm(d[i]['echo_raw'])==nm(d[i]['cluster_id']) for i in ids];es=[strip(d[i]['echo_raw'])==strip(d[i]['cluster_id']) for i in ids];e='echo raw %.3f stripped %.3f'%(np.mean(ex),np.mean(es))
        print('%-28s %-24s n=%d hit %s yr %.3f wd %.3f %s'%(a,d[ids[0]]['config'],len(ids),f3(cl_ci(h,cl)),h[yr].mean(),h[~yr].mean(),e))
    if 'best_low' in H:
        assert T['best_full'][H['best_full'][0][0]]['config']==bf and T['best_low'][H['best_low'][0][0]]['config']==bl,'test winners differ from my val pick'
        print('test complete',all(len(v[0])==len(SP['test']) for v in H.values()))
        def D(a,b):
            assert H[a][0]==H[b][0];d=H[a][1]-H[b][1];c=H[a][2];y=H[a][3];return cl_ci(d,c),cl_ci(d[y],c[y]),cl_ci(d[~y],c[~y])
        for a,b in(('best_low','best_full'),('best_full','legacy_ridge_scaled_0.1'),('best_low','legacy_ridge_scaled_0.1'),('best_low','random_ortho')):
            x=D(a,b);print(a,'-',b,f3(x[0]),'| years',f3(x[1]),'| words',f3(x[2]))
        m,lo,_=D('best_low','best_full')[0];print('2A-i rule ->','PASS' if m>=.05 and lo>0 else 'FAIL')
