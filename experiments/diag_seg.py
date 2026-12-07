"""Diagnostic for the four-segment design: segment-level learned-score bias/variance and selected mass (seg DGP, n=80k, b=.3, Γ=3)."""
import os, sys, json
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ.setdefault(v,"1")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT)
import numpy as np
from joblib import Parallel, delayed
from src.dgp import SegmentDGP
from src.learners import Nuisance
from src.bounds import cate_bounds, score_sb
from src.calibrate import tie_key, dkw_eps, calibrate_threshold, apply_rule
b,G=0.3,3.0
def rep(seed):
    rng=np.random.default_rng(seed); d=SegmentDGP(G0=2.0); D=d.sample(80000,rng)
    idx=rng.permutation(80000); tr,cal=idx[:32000],idx[32000:48000]
    nu=Nuisance(None,seed).fit(D["X"][tr],D["T"][tr],D["R"][tr],D["Y"][tr])
    Xb=d.X(100000,np.random.default_rng(1)); seg=d.seg(Xb)
    p=nu.predict(Xb); l,u=cate_bounds(p[1][0],p[1][1],p[0][0],p[0][1],G); s=score_sb(l,u,b)
    a1,c1=d.nuisances(Xb,1);a0,c0=d.nuisances(Xb,0); tl,tu=cate_bounds(a1,c1,a0,c0,G); ts=score_sb(tl,tu,b)
    pc=nu.predict(D["X"][cal]); lc,uc=cate_bounds(pc[1][0],pc[1][1],pc[0][0],pc[0][1],G)
    eps=dkw_eps(len(cal),28,0.02); out={}
    for name,sc_b,sc_c in [("s_b",s,score_sb(lc,uc,b)),("l",l,lc)]:
        rule=calibrate_threshold(sc_c,tie_key(D["X"][cal]),b,eps); pi=apply_rule(rule,sc_b,tie_key(Xb))
        out[name]=dict(mass_by_seg=[float(pi[seg==k].mean()/4) for k in range(4)],
                       Am=float(np.mean((pi-b)*np.where(pi,tl,tu))))
    out["seg_bias_s"]=[float((s-ts)[seg==k].mean()) for k in range(4)]; out["seg_sd_s"]=[float(s[seg==k].std()) for k in range(4)]
    out["seg_bias_l"]=[float((l-tl)[seg==k].mean()) for k in range(4)]; out["seg_sd_l"]=[float(l[seg==k].std()) for k in range(4)]
    return out
R=Parallel(n_jobs=2)(delayed(rep)(s) for s in range(30))
json.dump(R,open(os.path.join(ROOT,"results","diag_seg.json"),"w"))
m=lambda k,i: np.mean([r[k][i] for r in R])
print("segments C,A,B,D | oracle s_b:",[round(x,4) for x in [0.2328,0.0619,0.1078,-0.1062]][:4]," (b=.5 values; recomputed below)")
for k in ["seg_bias_s","seg_sd_s","seg_bias_l","seg_sd_l"]: print(k,[round(m(k,i),4) for i in range(4)])
for name in ["s_b","l"]: print(name,"mass by seg",[round(np.mean([r[name]["mass_by_seg"][i] for r in R]),4) for i in range(4)],"A- mean %.4f"%np.mean([r[name]["Am"] for r in R]))
