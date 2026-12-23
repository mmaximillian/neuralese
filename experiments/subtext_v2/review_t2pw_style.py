"""CPU only. Is the 81-97% word signal about mood, or about one writer's sentence formula per class? Leave-one-topic-out."""
import json,re,collections,math,random
d=json.load(open('data_dev/level1_dev.json')); K=4; names=[None]*4
for x in d: names[x['class_idx']]=x['class_id']
F=set("the a an to and or is for in of on by that with but i we you our your my me did has have had not be are as it at from this they their her his him she he us its them then until once when while before after whenever though although since so instead every each nobody no zero one two into out up down over under through past inside straight without any if were was who which them there because".split())
W=lambda s:re.findall(r"[a-z']+",s.lower()); S=lambda s:re.split(r'(?<=[.?!])\s+',s.strip())
def nb(feat,y=None):
    y=y or [x['class_idx'] for x in d]; ok=0
    for i,x in enumerate(d):
        C=[collections.Counter() for _ in range(K)]
        for j,z in enumerate(d):
            if z['topic']!=x['topic']: C[y[j]].update(feat[j])
        V=len({w for c in C for w in c}|{'_'}); ok+=max(range(K),key=lambda k:sum(math.log((C[k][w]+1)/(sum(C[k].values())+V)) for w in feat[i]))==y[i]
    return ok/len(d)
def show(n,f):
    a=nb(f); r=random.Random(0); null=[]
    for _ in range(300):
        y=[0]*len(d)
        for t in {x['topic'] for x in d}:
            ix=[i for i,x in enumerate(d) if x['topic']==t]; p=list(range(K)); r.shuffle(p)
            for i,v in zip(ix,p): y[i]=v
        null.append(nb(f,y))
    null.sort(); print(f'{n:48s}{100*a:5.1f}%   shuffled-label 95th pct {100*null[285]:.1f}%  p~{(1+sum(v>=a for v in null))/301:.3f}')
T=[x['backstory'] for x in d]
show('all words',[W(t) for t in T]); show('function words only (no content)',[[w for w in W(t) if w in F] for t in T]); show('content words only',[[w for w in W(t) if w not in F] for t in T])
for i,n in enumerate(('first','middle','last')): show(f'{n} sentence, all words',[W((S(t)+['','',''])[i]) for t in T])
print('\nshare of 8 stories per class with each pattern')
P={'last sentence opens with -ing word':lambda t:S(t)[-1].split()[0].endswith('ing'),'last sentence opens Once/When/Before/Whenever/With':lambda t:S(t)[-1].split()[0] in('Once','When','Before','Whenever','With'),'"until" anywhere':lambda t:'until' in W(t),'"my" or "me" anywhere':lambda t:bool({'my','me'}&set(W(t))),'", then" anywhere':lambda t:', then ' in t,'"tonight"/"tomorrow"/"today"/"monday"/"midnight" in last':lambda t:bool({'tonight','tomorrow','today','monday','midnight'}&set(W(S(t)[-1])))}
for n,f in P.items(): print(f'{n:58s}',{names[k]:sum(f(x['backstory']) for x in d if x['class_idx']==k) for k in range(K)})
