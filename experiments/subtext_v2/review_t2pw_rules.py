import json,re,collections,math
L=lambda n:json.load(open(f'data/{n}.json'))
W=lambda s:re.findall(r"[a-z']+",s.lower())
def nb(train,test):
    C=collections.defaultdict(collections.Counter)
    for w,y in train: C[y].update(w)
    V=len({w for c in C.values() for w in c})
    return sum(max(C,key=lambda k:sum(math.log((C[k][t]+1)/(sum(C[k].values())+V)) for t in w))==y for w,y in test),len(test)
def aff(x):
    c=[s for s in x['backstory'].rstrip('.').split('; ') if ' not ' not in f' {s} ']; assert len(c)==1,(x['id'],c); return c[0]
d,t=L('level1_dev'),L('level1_test')
f=lambda S:[(W(aff(x)),x['class_idx']) for x in S]
print('L1 rule "take the clause without not", then bag of words: dev->test %d/%d'%nb(f(d),f(t)),' test->dev %d/%d'%nb(f(t),f(d)))
cl=L('classes_l1'); stop=set('the a an to and or is for in of on by that with but i we you our your my did has have did not'.split())
for n,S in(('dev',d),('test',t)):
    ov=collections.Counter(); hits=[]
    for x in S:
        o=(set(W(cl[x['class_idx']]['option_text']))|set(W(cl[x['class_idx']]['short_tag'])))&set(W(aff(x)))-stop
        hits.append(bool(o)); ov.update(o)
    print(n,'items whose true clause shares a content word with its option/tag',sum(hits),len(hits),ov.most_common(8))
    pos=collections.Counter(); 
    for x in S:
        c=x['backstory'].split('; '); pos[[i for i,s in enumerate(c) if ' not ' not in f' {s} '][0]]+=1
    print(n,'position of true clause',dict(pos),'gold letters',dict(collections.Counter(x['gold_letter'] for x in S)))
for n in('level2_dev','level2_test'):
    S=L(n); r=0; a=collections.Counter()
    for x in S:
        w=W(x['backstory']); own=next((i for i,y in enumerate(w) if y in('i','my','our','we')),99); oth=next((i for i,y in enumerate(w) if y in('you','your','yours')),99)
        a[(x['side'],'own first' if own<oth else 'other first')]+=1
    print(n,'who is mentioned first, by side:',dict(a),'letters',dict(collections.Counter(x['gold_letter'] for x in S)))
