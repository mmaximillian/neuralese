"""English ceiling redone: relations with too few wrong English answers in train made every probe NaN. Diagnostic only."""
import sys; sys.argv=['x','--reuse']; src=open('experiments/full_loop/stage1_v2.py').read().split('if __name__ == "__main__":')[0]; src=src.replace('__file__','"experiments/full_loop/stage1_v2.py"')
src=src.replace('lo = 2 if SM else 5','lo = 5').replace('for a in ok for b in (0, 1))]; say("relations"','for a in ok for b in (0, 1)) and all(((rel == g) & (sp == "train") & (en == b)).sum() >= 5 for b in (0, 1))]; say("relations"')
i=src.index('    a, b = sel["phi_check"][4]'); src=src[:i]; src=src.replace('(("phi_check", A[prim], W[prim], N), ("sender_check", Q, W[prim], N), ("other_arm_check", A["L7" if prim == "L0" else "L0"], W["L7" if prim == "L0" else "L0"], N), ','(').replace('(~en).astype(int), n)):','(~en).astype(int), n),):')
exec(src); analyse(pickle.load(open(F0/'results_v2/states.pkl','rb')))
