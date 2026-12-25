# independent 2A-ii verdict: python verdict2.py <raw.jsonl of ceilings, single_fact, two_fact, refs...> (run from comm_subspace)
import json,sys,collections
import numpy as np
from audit_bind import it,T,hit
VB={k for k in it if k not in T};A=collections.defaultdict(dict);first=collections.defaultdict(dict);bad=0;vcs=set()
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l);r['split']=r['split'].replace('_bind','');x=it.get(r['item_id'])
        assert not r.get('smoke') and x is not None,'smoke or unknown row'
        assert (r['split']=='test')==(r['item_id'] in T) ;vcs.add(r['value_cond'])
        c=r['corpus'];k=(r['split'],c if r['split']=='val' else '',r['arm']);assert r['item_id'] not in A[k],(k,r['item_id'])
        r['a']=hit(r['got'],[x['object_a'],*x['aliases_a']]);r['b']=hit(r['got'],[x['object_b'],*x['aliases_b']]);bad+=(r['a']!=r['hit_asked'])+(r['b']!=r['hit_other'])
        A[k][r['item_id']]=r
        if r['split']=='val' and r['arm'].startswith('val_'): first[c].setdefault(r['config'],len(first[c]))
print('value conditions',vcs,'scorer disagreements',bad)  # ceilings use no map, so they are shared across conditions
isfull=lambda c:c.startswith('ridge') or c=='rotation'
for c in first:
    V={}
    for g in first[c]:
        d=A['val',c,'val_'+g];assert set(d)==VB,(c,g,len(d));V[g]=np.mean([r['a'] for r in d.values()])
    for nme,C in(('full',[g for g in V if isfull(g)]),('low',[g for g in V if not isfull(g)])):
        w=max(C,key=lambda g:(V[g],-first[c][g]));got={r['config'] for r in A['test','',f'{c}_{nme}'].values()}
        print(c,nme,len(C),'configs; val pick',w,round(V[w],4),'ties',sum(V[g]==V[w] for g in C),'test used',got);assert got=={w}
ids=sorted(T);g=np.random.default_rng(5);y=np.array([it[i]['asked_first'] for i in ids]);yr=np.array([A['test','','two_fact_full'][i]['is_year'] for i in ids])
def arm(n): d=A['test','',n];assert set(d)==T,(n,len(d));return np.array([[d[i]['a'],d[i]['b']] for i in ids],float).T
def ci(d):
    b=d[g.integers(0,len(d),(20000,len(d)))].mean(1);return d.mean(),np.quantile(b,.0125),np.quantile(b,.9875)
s=lambda t:'%+.3f [%+.3f, %+.3f]'%t
M={};
for k in list(A):
    if k[0]!='test': continue
    a,b=M[k[2]]=arm(k[2]);print('%-34s asked %s other %.3f gap1 %s gap2 %s yr %.3f wd %.3f'%(k[2],s(ci(a)),b.mean(),s(ci((a-b)[y])),s(ci((a-b)[~y])),a[yr].mean(),a[~yr].mean()))
sf,sl,tf,tl=(M[n][0] for n in('single_fact_full','single_fact_low','two_fact_full','two_fact_low'))
for n,d in(('two_low-two_full',tl-tf),('single_low-single_full',sl-sf),('two_full-single_full',tf-sf),('interaction',(tl-tf)-(sl-sf))): print(n,s(ci(d)),'| years',s(ci(d[yr])),'| words',s(ci(d[~yr])))
def gaps(n): a,b=M[n];return ci((a-b)[y])[1]>0 and ci((a-b)[~y])[1]>0
c=ci(tl-tf);phi=M['phi_own_L10'][0].mean()
v='UNINFORMATIVE' if phi<.8 else 'NO_COLLAPSE_TO_RESCUE' if sf.mean()>=.5 else 'SUBSPACE_RESCUE_PASS' if tl.mean()>=.5 and gaps('two_fact_low') and c[0]>=.05 and c[1]>0 else 'CORPUS_RESCUE_ONLY' if tf.mean()>=.5 and gaps('two_fact_full') else 'FAIL'
print('2A-ii rule ->',v)
