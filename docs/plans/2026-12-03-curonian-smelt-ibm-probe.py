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
        s.calls += 1; s.seen.append(dict(env_forcing).get("month"))
        s.b *= 0.99  # scripted: -1% per call
        return IBMStepResult(biomass=s.b, consumption_by_prey=s.cons.copy(), production=0.0, mortality_count=0.0, recruitment_count=0.0)

def build(mig):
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
        imm=np.zeros(mod.NUM_GROUPS+1); imm[3]=1.0; em=np.zeros(mod.NUM_GROUPS+1); em[3]=2.4
        sc.params.Immigration=imm; sc.params.Emig=em
    return mod, sc

for method in ["AB","RK4"]:
  for mig in [False, True]:
    mod, sc = build(mig)
    cons=np.zeros(mod.NUM_GROUPS); cons[1]=0.01  # 0.01 t of Zoo per call
    st=Stub(3, mod.NUM_GROUPS, 3.0, cons); sc.params.ibm_groups={3:st}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); out=rsim_run(sc, method=method)
    B=out.out_Biomass
    print(f"{method} mig={mig}: months={B.shape[0]} calls={st.calls} ({st.calls/(B.shape[0]):.2f}/row) month-keys={st.seen[:4]}")
    print("  Ecosim smelt B[0:4]", np.round(B[:4,3],4), " stub final", round(st.b,4), " Ecosim final", round(B[-1,3],4))
