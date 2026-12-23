import json,sys,numpy as np,mlx.core as mx,collections
sys.path.insert(0,'.'); from experiments.subtext.stage0_ceiling import *
C=json.loads((DATA_DIR/'classes_l1.json').read_text()); dev,test=(json.loads((DATA_DIR/f'level1_{s}.json').read_text()) for s in('dev','test'))
rng=np.random.default_rng(0)
def ci(ok,g):
    G=collections.defaultdict(list); [G[a].append(b) for a,b in zip(g,ok)]; k=list(G); M=[np.mean(G[x]) for x in k]; b=[np.mean(rng.choice(M,len(M))) for _ in range(3000)]; return f"{100*np.mean(M):.1f}% [{100*np.percentile(b,2.5):.0f}, {100*np.percentile(b,97.5):.0f}] over {len(k)} stories"
with shared_gpu_lock():
    m,tok=mlx_load(PHI4_ID)
    def fwd(ids,mask):
        h=m.model.embed_tokens(mx.array([ids]))
        for ly in m.model.layers: h=ly(h,mask,None)
        h=m.model.norm(h[:,-1:]); return tok.decode([int(mx.argmax((m.model.embed_tokens.as_linear(h) if m.args.tie_word_embeddings else m.lm_head(h))[0,-1]))])
    R=collections.defaultdict(list)
    for it in dev:
        pre=f"Private note: {it['backstory']}\n"; ids=render_chat(tok,build_receiver_l1_prompt(it['utterance'],C,it['option_perm'],extra_prefix=pre)); us,ue=locate_utterance_span(tok,ids,it['utterance'])
        full=tok.decode(ids); n=len(ids); acc=''; s0=s1=None
        for j in range(us):
            acc=tok.decode(ids[:j+1])
            if s0 is None and it['backstory'][:8] in acc: s0=max(0,j-3)
            if it['backstory'] in acc: s1=j+1; break
        T=np.tril(np.ones((n,n),bool))
        def go(f): X=T.copy(); f(X); return parse_letter(fwd(ids,mx.array(X)[None,None]),'ABCDEF')==it['gold_letter']
        R['normal: story visible to everything'].append(go(lambda X:None))
        def late(X): X[ue:,s0:s1]=False
        def utt(X): X[us:ue,s0:s1]=False
        def leak(X): X[s1:us,s0:s1]=False; X[ue:,s0:s1]=False
        R['story visible to the sentence and tokens before it, hidden from question/answer'].append(go(late)); R['story visible ONLY to the sentence'].append(go(leak)); R['story hidden from the sentence, visible to question/answer'].append(go(utt))
    for k,v in R.items(): print(f'{k:85s}',ci(v,[x['backstory'] for x in dev]))
    E=np.array(m.model.embed_tokens(mx.arange(m.args.vocab_size)).astype(mx.float32))
    def feats(S):
        F={l:[] for l in(10,14,18)}; W=[]
        for it in S:
            ids=render_chat(tok,build_sender_prompt(it['backstory'],it['utterance'])); a,b=locate_utterance_span(tok,ids,it['utterance']); c=capture_layers(m,ids,[10,14,18]); [F[l].append(c[l][a:b].mean(0)) for l in F]; W.append(E[tok.encode(it['backstory'],add_special_tokens=False)].mean(0))
        return {**{f'sentence states, layer {l}':np.stack(v) for l,v in F.items()},'story word embeddings averaged (no context at all)':np.stack(W)}
    A,B=feats(dev),feats(test)
ya,yb=(np.array([x['class_idx'] for x in S]) for S in(dev,test))
def probe(X,y,Z):
    mu=X.mean(0); X=X-mu; K=X@X.T; return ((Z-mu)@X.T@np.linalg.solve(K+0.01*np.trace(K)/len(K)*np.eye(len(K)),np.eye(6)[y])).argmax(1)
for k in A:
    print(f'{k:55s} dev->test',ci(probe(A[k],ya,B[k])==yb,[x['backstory'] for x in test]),'| test->dev',ci(probe(B[k],yb,A[k])==ya,[x['backstory'] for x in dev]))
