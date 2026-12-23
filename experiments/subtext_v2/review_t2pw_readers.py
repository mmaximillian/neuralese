"""Post-stop diagnostic (t2pw): are the 32 stories clear to OTHER readers? English only, identical prompt to the oracle. No Phi run, no swaps; does not reopen the pilot."""
import json,sys,collections
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from experiments.subtext_v2.pilot_track_b import build_receiver_prompt,render_chat,parse_letter,predict_next_token,topic_cluster_ci,shared_gpu_lock
H=Path('experiments/subtext_v2'); D=json.loads((H/'data_dev/level1_dev.json').read_text()); C=json.loads((H/'data_dev/classes_l1.json').read_text()); N=[c['id'] for c in C]
out={}
with shared_gpu_lock():
    for name,p in(('Qwen3-4B','Qwen/Qwen3-4B-Instruct-2507'),('Llama-3.1-8B','/Users/guyma/code/curiosities/uor/vendor/meta-llama-3.1-8b-instruct')):
        m,t=load(p)
        for arm,pre in(('story',lambda x:f"Private note: {x['backstory']}\n"),('scrambled',lambda x:f"Private note: {x['scrambled_backstory']}\n"),('no story',lambda x:'')):
            pr=[parse_letter(predict_next_token(m,t,render_chat(t,build_receiver_prompt(x,C,pre(x))))) for x in D]
            ok=[float(a==x['gold_letter']) for a,x in zip(pr,D)]; c=topic_cluster_ci(ok,[x['topic'] for x in D]); pk=[N[x['option_perm']['ABCD'.index(a)]] if a and a in 'ABCD' else 'NONE' for a,x in zip(pr,D)]
            print(f"{name:13s}{arm:10s}{100*c['mean']:5.1f} [{100*c['lo']:.1f}, {100*c['hi']:.1f}] right:",{n:sum(k==n==x['class_id'] for k,x in zip(pk,D)) for n in N},'picks:',dict(collections.Counter(pk)),flush=True); out[f'{name}|{arm}']={'preds':dict(zip([x['id'] for x in D],pk)),**c}
        del m; mx.clear_cache()
(H/'results_pilot/review_t2pw_readers.json').write_text(json.dumps(out,indent=1))
