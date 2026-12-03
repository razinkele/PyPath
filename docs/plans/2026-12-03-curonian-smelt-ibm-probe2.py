"""Stub-IBM probe: calls/month, biomass agreement, prey charging, migration."""
import sys, warnings
import numpy as np
from pypath.core.ecopath import rpath
from pypath.core.ecosim import rsim_run, rsim_scenario
from pypath.core.params import create_rpath_params
from pypath.ibm.base import IBMGroup, IBMStepResult

class Stub(IBMGroup):
    def __init__(s, gi, ng, b0, cons):
        super().__init__(gi, ng); s.b=b0; s.cons=cons; s.calls=0; s.seen=[]
    def initialize_from_ecosim(s, *a, **k): pass
    def get_aggregate_biomass(s): return s.b
    def get_consumption_by_prey(s): return s.cons
    def compute_step(s, prey_available, predation_pressure, env_forcing, dt, spatial_context=None):
        s.calls += 1; import traceback,collections; fr=[x for x in traceback.extract_stack() if x.filename.endswith('ecosim.py')]; s.callers=getattr(s,'callers',collections.Counter()); s.callers[fr[-1].lineno if fr else None]+=1; s.keys=sorted(env_forcing)
        s.b *= s.f  # scripted: -1% per call
        return IBMStepResult(biomass=s.b, consumption_by_prey=s.cons.copy(), production=0.0, mortality_count=0.0, recruitment_count=0.0)

def build(mig):
    imm_v,em_v = mig if mig else (0,0)
    p = create_rpath_params(groups=["Phyto","Zoo","Smelt","Cod","Det","Fleet"], types=[1,0,0,0,2,3])
    m=p.model
    for i,(b,pb,qb,ee) in enumerate([(20,150,None,.8),(10,30,60,.9),(3,1.5,4,.8),(2,.5,2.5,.3)]):
        m.loc[i,"Biomass"]=b; m.loc[i,"PB"]=pb; m.loc[i,"EE"]=ee
        if qb: m.loc[i,"QB"]=qb
    m.loc[4,"Biomass"]=100.0; m["BioAcc"]=0.0; m["Unassim"]=0.2
    m.loc[0,"Unassim"]=0; m.loc[4,"Unassim"]=0; m.loc[5,["BioAcc","Unassim"]]=np.nan
    m["Det"]=1.0; m.loc[5,"Det"]=np.nan
    p.diet["Zoo"]=[1,0,0,0,0,0]; p.diet["Smelt"]=[0,1,0,0,0,0]; p.diet["Cod"]=[0,.3,.6,.1,0,0]; p.diet["Phyto"]=0.0
    m.loc[3,"Fleet"]=0.2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); mod=rpath(p)
    sc=rsim_scenario(mod,p,years=range(1,3))
    if mig:
        im=np.zeros(len(sc.params.B_BaseRef)) if hasattr(sc.params,"B_BaseRef") else None
        print("has Immigration attr:", hasattr(sc.params,"Immigration"), "Emig:", hasattr(sc.params,"Emig"))
        imm=np.zeros(mod.NUM_GROUPS+1); imm[3]=imm_v; em=np.zeros(mod.NUM_GROUPS+1); em[3]=em_v
        sc.params.Immigration=imm; sc.params.Emig=em
    return mod, sc


def run(method, mig, factor=0.99, cons_v=0.01, ibm=True):
    mod, sc = build(mig)
    cons=np.zeros(mod.NUM_GROUPS); cons[1]=cons_v
    st=Stub(3, mod.NUM_GROUPS, 3.0, cons); st.f=factor
    if ibm: sc.params.ibm_groups={3:st}
    out=rsim_run(sc, method=method)
    return out.out_Biomass, st
for mig in [(1.0,0),(0,2.4),(1.0,2.4)]:
    B,st=run("AB",mig); print("AB imm,emig=",mig,"Ecosim smelt",np.round(B[[0,1,2,6,12,24],3],3),"stub",round(st.b,3))
B,st=run("AB",False); print("AB callers",dict(st.callers),"env keys",st.keys)
B,st=run("RK4",False); print("RK4 callers",dict(st.callers))
B1,st=run("AB",False,factor=1.0,cons_v=0.0); B0,_=run("AB",False,ibm=False)
print("Zoo const-B zero-cons IBM:",np.round(B1[[1,12,24],2],4)," no IBM:",np.round(B0[[1,12,24],2],4), " smelt",np.round(B1[[1,12,24],3],4))
B2,st=run("AB",False,factor=1.0,cons_v=0.05); print("Zoo const-B cons=0.05/call:",np.round(B2[[1,12,24],2],4))
