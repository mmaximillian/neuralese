"""Recount from raw.jsonl only; shares no code with stage1_v2.py."""
import json,re,unicodedata,numpy as np,collections
def nz(s): s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)).lower(); return re.sub(r'^(the|a|an) ','',' '.join(re.findall(r'\w+',s)))
R=[json.loads(l) for l in open('experiments/full_loop/results_v2/raw.jsonl')]; T=[r for r in R if r['split']=='test']; V=[r for r in R if r['split']=='validation']; ok=lambda r,t:any(nz(x) and (nz(t)+' ').startswith(nz(x)+' ') for x in [r['want'],*r['aliases']])
print('label mismatches',sum((not ok(r,r['L0']))!=bool(r['wrong']) for r in T+V)); K=[r for r in T if r['alarm'] is not None]; w=np.array([r['wrong'] for r in K]); al=np.array([r['alarm'] for r in K]); rel=np.array([r['relation'] for r in K]); U=sorted({r['subject'] for r in K})
def auc(k,ix=None):
    n=d=0; z=np.array([r[k] for r in K])
    for g in set(rel):
        a,b=z[(rel==g)&(w==1)],z[(rel==g)&(w==0)]
        n+=(a[:,None]>b).sum()+.5*(a[:,None]==b).sum(); d+=len(a)*len(b)
    return n/d
print('rows',len(T),len(K),'subjects',len(U),'| AUROC phi %.4f sender %.4f'%(auc('phi_score'),auc('sender_score')),'| catch %.3f false %.3f'%(al[w==1].mean(),al[w==0].mean()))
th=np.quantile([r['phi_score'] for r in V if r['wrong']==0 and r['phi_score']==r['phi_score']],.75); print('threshold',round(float(th),4),'alarms agree',all((r['phi_score']>th)==bool(r['alarm']) for r in K))
yr=np.array(['year' in g for g in rel])
for n,m in(('years',yr),('not years',~yr)): print(n,len(w[m]),'wrong',w[m].sum(),'catch %.3f false %.3f'%(al[m&(w==1)].mean(),al[m&(w==0)].mean()))
for g,c in collections.Counter(rel).most_common(): m=rel==g; print(f'   {g:18s} right {int((1-w)[m].sum())}/{c}  caught {al[m&(w==1)].sum()}/{(m&(w==1)).sum()}  false {al[m&(w==0)].sum()}/{(m&(w==0)).sum()}')
for sp in('made_up_told','made_up_neutral'): M=[r for r in R if r['split']==sp]; print(sp,len(M),'phi flags %.3f'%np.mean([r['phi_score']>th for r in M]))
print('Phi right from English but wrong from the message:'); [print('  ',r['subject'],'| want',r['want'],'| L0:',r['L0'][:30],'| L7:',r['L7'][:30],'| alarm',r['alarm']) for r in [r for r in K if r['wrong'] and ok(r,r['english'])][:14]]
