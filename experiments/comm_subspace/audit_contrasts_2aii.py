import json,collections,sys,numpy as np
from audit_bind import it,T,hit,ci
A=collections.defaultdict(dict);V=collections.defaultdict(list);yr={}
for m in('single_fact','two_fact','refs'):
    for l in open(f'results_2a_binding/unseen_values_{m}/raw.jsonl'):
        r=json.loads(l);x=it[r['item_id']];h=hit(r['got'],[x['object_a'],*x['aliases_a']])
        if r['item_id'] in T: A[r['arm']][r['item_id']]=h;yr[r['item_id']]=r['is_year']
        elif m=='two_fact': V[r['config']].append(h)
i=sorted(T);y=np.array([yr[j] for j in i]);a=lambda n:np.array([A[n][j] for j in i],float)
for p,q in(('ref_L7_to_L6_two_rs0.1','ref_L7_to_L6_single_rs0.1'),('ref_L7_to_L6_single_rs0.1','two_fact_full'),('ref_L7_to_L6_single_rs0.1','anchor_ridge_scaled_lam0.1')):
    d=a(p)-a(q);print(p,'-',q,ci(d),'years',ci(d[y]),'words',ci(d[~y]))
for n in('two_fact_full','two_fact_low'): print(n,'years',ci(a(n)[y]),'words',ci(a(n)[~y]))
for r in(16,32,64,128,256,512): print('two_fact val best at rank',r,round(max(np.mean(v) for c,v in V.items() if c.endswith('_r%d'%r)),3))
