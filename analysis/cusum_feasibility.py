"""Niriksha Phase 2: CUSUM feasibility check (exploratory, NOT a reported result).
Uses CALIBRATION (spare) cars only; test cars are never touched. Masked CNN seed 0, pooled CQR ranges.
Compares the current alert rule (45 s outside the range) with a two-sided CUSUM on the CNN's standardized
residual, (reading - middle guess) / (range width / 3.29), with CUSUM's trigger level h chosen so its false-alarm
rate on these cars matches the current rule's. Faults: 120 s, reads 10%/20% low or high, or stuck (as in the plan).
Reads results/ only; writes nothing. Run from the project folder:  python -u -B analysis/cusum_feasibility.py .
"""
import numpy as np, sys
sys.argv=["x","."]
src=open("analysis/fault_injection.py").read().split("rng = np.random.default_rng(0)")[0]
exec(src)
full=T.full_windows(seg,30)
def cusum_alarms(r,k,h):        # two-sided tabular CUSUM; returns positions of alarms (reset after alarm)
    sp=sn=0.0; al=[]
    for i,x in enumerate(r):
        sp=max(0,sp+x-k); sn=max(0,sn-x-k)
        if sp>h or sn>h: al.append(i); sp=sn=0.0
    return al
def old_alarms(out):
    al=[];run=0
    for i,o in enumerate(out):
        run=run+1 if o else 0
        if run==45: al.append(i)
    return al
rng=np.random.default_rng(1)
for tg in ["eLoad","tPos","maf"]:
    data=[]
    for fold in range(4):
        d=np.load(f"results/fold{fold}/mcnn_{tg}_W30_s0.npz")
        q=cq(np.maximum(d["cal_p"][:,0]-d["cal_y"],d["cal_y"]-d["cal_p"][:,2]))
        o=np.argsort(d["cal_idx"]); ix=d["cal_idx"][o]; P=d["cal_p"][o]; y=d["cal_y"][o]
        lo,hi=P[:,0]-q,P[:,2]+q; mid=P[:,1]; s=np.maximum((hi-lo)/3.29,1e-6)
        for a,L in stretches(ix): data.append((y[a:a+L],lo[a:a+L],hi[a:a+L],mid[a:a+L],s[a:a+L]))
    hours=sum(len(x[0]) for x in data)/3600
    # fault placements (calibration cars only)
    pl=[(j,int(rng.integers(0,len(x[0])-120+1))) for j,x in enumerate(data) if len(x[0])>=180]
    def catch(fn,kind,size):
        c=0;n=0
        for j,off in pl:
            y,lo,hi,mid,s=data[j]
            if fn(y,lo,hi,mid,s,off,off+120,clean=True): continue
            yd=y.copy(); seg_=yd[off:off+120]
            yd[off:off+120]= seg_*(1-size) if kind=="low" else seg_*(1+size) if kind=="high" else seg_[0]
            n+=1; c+=fn(yd,lo,hi,mid,s,off,off+120)
        return c/max(n,1)
    def old_fn(y,lo,hi,mid,s,a,b,clean=False):
        al=old_alarms((y<lo)|(y>hi)); return any(a<=t<b for t in al) if not clean else any(a-45<=t<b for t in al)
    fa_old=sum(len(old_alarms((x[0]<x[1])|(x[0]>x[2]))) for x in data)/hours
    print(f"{tg}: OLD rule  false alarms {fa_old:.3f}/h | caught: low10 {catch(old_fn,'low',.1):.0%} low20 {catch(old_fn,'low',.2):.0%} high10 {catch(old_fn,'high',.1):.0%} high20 {catch(old_fn,'high',.2):.0%} stuck {catch(old_fn,'stuck',None):.0%}")
    for k in (0.25,0.5):
        # pick h so the false-alarm rate on these cars matches the old rule's rate
        lo_h,hi_h=1.0,200.0
        for _ in range(12):
            h=(lo_h+hi_h)/2
            fa=sum(len(cusum_alarms((x[0]-x[3])/x[4],k,h)) for x in data)/hours
            if fa<=fa_old: hi_h=h
            else: lo_h=h
        best=hi_h
        if best is None: print(f"   CUSUM k={k}: no h reaches the old false-alarm rate"); continue
        def cfn(y,lo,hi,mid,s,a,b,clean=False,k=k,h=best):
            al=cusum_alarms((y-mid)/s,k,h); return any(a<=t<b for t in al) if not clean else any(a-45<=t<b for t in al)
        print(f"   CUSUM k={k} h={best:.0f}: caught: low10 {catch(cfn,'low',.1):.0%} low20 {catch(cfn,'low',.2):.0%} high10 {catch(cfn,'high',.1):.0%} high20 {catch(cfn,'high',.2):.0%} stuck {catch(cfn,'stuck',None):.0%}")
