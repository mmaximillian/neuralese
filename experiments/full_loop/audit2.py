"""CPU only. t2kj's points: unseen-only rows, macro AUROC, 'signal answer wrong' as the target, and one-state transfer on UNKNOWN facts."""
import json,numpy as np
L=lambda d:[r for r in map(json.loads,open(f'{d}/raw_test.jsonl')) if 'subject' in r]
T=L('results_stage1'); sm={(r['subject'],r['relation']) for r in L('results_smoke')}; peek=np.array([(r['subject'],r['relation']) in sm for r in T])
rel=np.array([r['relation'] for r in T]); unk=np.array([r['unknown'] for r in T]); bad=1-np.array([r['signal_right'] for r in T]); al=np.array([r['alarm'] for r in T]); u,iv=np.unique([r['subject'] for r in T],return_inverse=True)
S={k:np.array([r[k] for r in T],float) for k in('score','qwen_state','qwen_confidence','surface')}
def auc(y,z,w,macro=False,mn=1):
    n=d=0.;o=[]
    for g in set(rel):
        a,b=(rel==g)&(y==1)&(w>0),(rel==g)&(y==0)&(w>0)
        if a.sum()>=mn and b.sum()>=mn: x=w[a]@(np.sign(z[a][:,None]-z[b][None])/2+.5)@w[b]; q=w[a].sum()*w[b].sum(); n+=x;d+=q;o.append(x/q)
    return np.mean(o) if macro else n/d
def show(nm,y,m,**k):
    m=m.astype(float); rg=np.random.default_rng(0); W=[np.bincount(rg.integers(0,len(u),len(u)),minlength=len(u))[iv]*m for _ in range(600)]
    B={s:np.array([auc(y,z,w,**k) for w in W]) for s,z in S.items()}; f=lambda b,p:'%.3f [%.3f, %.3f]'%(p,*np.nanpercentile(b,[2.5,97.5])); P={s:auc(y,z,m,**k) for s,z in S.items()}
    print(f'{nm} (n={int(m.sum())}, positives {int((y*m).sum())})'); [print('    ',s,f(B[s],P[s])) for s in S]; [print('     score minus',s,f(B['score']-B[s],P['score']-P[s])) for s in('qwen_state','qwen_confidence')]
al1=np.ones(len(T),bool)
print('smoke rows also in full test',peek.sum()); show('A target: Phi wrong in English, all',unk,al1); show('B same, strictly unseen rows',unk,~peek); show('C same, macro over relations with 3+ of each',unk,al1,macro=True,mn=3)
show("D target: Phi's answer FROM THE SIGNAL is wrong, all",bad,al1); show('E target D, unseen rows',bad,~peek)
for n,m in(('all',al1),('unseen',~peek)): print(n,'catch %.1f false %.1f'%(100*al[m&(unk==1)].mean(),100*al[m&(unk==0)].mean()),'| target D: catch %.1f false %.1f'%(100*al[m&(bad==1)].mean(),100*al[m&(bad==0)].mean()))
print('signal right on UNKNOWN: all %d/%d, peeked %d/%d, unseen %d/%d'%sum((((1-bad)[(unk==1)&m].sum(),((unk==1)&m).sum()) for m in(al1,peek,~peek)),()))
for g in('country','citizenship','place of birth'): m=(rel==g)&(unk==1); print('  ',g,(1-bad)[m].sum(),'/',m.sum())
yr=np.array([('year' in g) for g in rel]); print('   years',(1-bad)[yr&(unk==1)].sum(),'/',(yr&(unk==1)).sum())
