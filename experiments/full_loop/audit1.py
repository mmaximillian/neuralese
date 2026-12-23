import json,numpy as np,collections
R=[json.loads(l) for l in open('results_stage1/raw_test.jsonl')]; T=[r for r in R if 'subject' in r]; M=[r for r in R if 'made_up' in r]
y=np.array([r['unknown'] for r in T]); z=np.array([r['score'] for r in T]); rel=np.array([r['relation'] for r in T]); al=np.array([r['alarm'] for r in T]); ok=np.array([r['signal_right'] for r in T])
P=[(np.where((rel==g)&(y==1))[0],np.where((rel==g)&(y==0))[0]) for g in set(rel)]; P=[(a,b) for a,b in P if len(a) and len(b)]
def mk(z): return [np.sign(z[a][:,None]-z[b][None])/2+.5 for a,b in P]
def auc(C,w): return sum(w[a]@c@w[b] for (a,b),c in zip(P,C))/sum(w[a].sum()*w[b].sum() for a,b in P)
u,iv=np.unique([r['subject'] for r in T],return_inverse=True); C={k:mk(np.array([r[k] for r in T])) for k in('score','qwen_state','qwen_confidence','surface')}
print('AUROC',{k:round(auc(c,np.ones(len(y))),4) for k,c in C.items()})
for seed in range(6):
    rg=np.random.default_rng(seed); b=[];d=[];q=[];ct=[];fa=[]
    for _ in range(4000):
        w=np.bincount(rg.integers(0,len(u),len(u)),minlength=len(u)).astype(float)[iv]; s=auc(C['score'],w); b.append(s); d.append(s-auc(C['qwen_state'],w)); q.append(s-auc(C['qwen_confidence'],w)); ct.append((w*al*y).sum()/(w*y).sum()); fa.append((w*al*(1-y)).sum()/(w*(1-y)).sum())
    pc=lambda x:np.round(np.percentile(x,[2.5,97.5]),4).tolist(); print(seed,'alarm',pc(b),'minus qwen_state',pc(d),'minus qwen_conf',pc(q),'catch',pc(ct),'false',pc(fa))
print('by relation: n known/unknown, caught, false'); 
for g in sorted(set(rel)): k=rel==g; print(f"  {g:18s}{(k&(y==0)).sum():4d}{(k&(y==1)).sum():4d}  {al[k&(y==1)].sum()}/{(k&(y==1)).sum()}  {al[k&(y==0)].sum()}/{(k&(y==0)).sum()}")
print('answer from signal right: known, no alarm %.1f (n=%d) | known, alarm %.1f (n=%d) | unknown, no alarm %.1f (n=%d) | unknown, alarm %.1f (n=%d)'%sum(((100*ok[(y==a)&(al==b)].mean(),((y==a)&(al==b)).sum()) for a,b in((0,0),(0,1),(1,0),(1,1))),()))
print('made-up caught by relation',{g:round(np.mean([m['alarm'] for m in M if m['relation']==g]),2) for g in {m['relation'] for m in M}})
print('\nUNKNOWN items:'); [print('  ',r['relation'],'|',r['subject'],'| want',r['want'],'| english:',r['phi_english'][:45],'| signal:',r['phi_signal'][:40],'| alarm',r['alarm']) for r in T if r['unknown']]
