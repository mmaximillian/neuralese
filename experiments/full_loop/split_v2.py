"""New split, no model run. Test = ~28% of old-train subjects per relation; val = old val; train = everything else Qwen gets right. Map pool = every fact whose subject is in neither val nor test."""
import json,re,sys,random,collections,hashlib,numpy as np
sys.argv=['x']; sys.path.insert(0,'../deep_name'); import step0 as s
facts=[json.loads(l) for l in open('../deep_name/data/facts.jsonl')]; ours={s.norm(re.sub(r"\(.*?\)","",json.loads(l)["name"])) for l in open('../concept_gap/entities.jsonl')}
facts=[f for f in facts if s.norm(re.sub(r"^the (novel|film|book) ","",f["subject"])) not in ours]
D=np.load(f'../deep_name/cache/Qwen3-4B-Instruct-2507_{len(facts)}.npz')['txt'].tolist(); q=[s.hit(a,f) for a,f in zip(D,facts)]
first={}; [first.setdefault(f['subject'],f['relation']) for i,f in enumerate(facts) if q[i] and f['split']=='train']
r=random.Random(2026); T=set()
for g in sorted(set(first.values())): L=sorted(k for k,v in first.items() if v==g); r.shuffle(L); T|=set(L[:round(.28*len(L))])
V={f['subject'] for f in facts if f['split']=='validation'}; assert not T&V
o=dict(test=[i for i,f in enumerate(facts) if q[i] and f['subject'] in T],validation=[i for i,f in enumerate(facts) if q[i] and f['subject'] in V],train=[i for i,f in enumerate(facts) if q[i] and f['subject'] not in T|V],map=[i for i,f in enumerate(facts) if f['subject'] not in T|V])
assert all(facts[i]['split']=='train' for i in o['test']); h=hashlib.sha256('\n'.join(sorted(T)).encode()).hexdigest(); json.dump(dict(o,hash=h),open('split_v2.json','w'))
print(h,{k:len(v) for k,v in o.items()}); print(collections.Counter(facts[i]['relation'] for i in o['test']))
