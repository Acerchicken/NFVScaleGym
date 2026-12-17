"""Run HPA and PPO-Lag-Margin in the simulator on sampled test days. Usage: python -m demo_live.dev.find_scenario out.jsonl"""
import sys,time,json,warnings; warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
from nfvscale.scenario import load_scenario
from nfvscale.demo.session import DemoSession
scn=load_scenario("A_fw_cesnet"); t0=time.time()
S=DemoSession(scn,"inst_0068","2024-07-05"); out=open(sys.argv[1],"w"); n=0
inst=[x["id"] for x in S.institutions if 4<=x["peak"]<=18]
days={k:[str(d.day.date()) for d in S.test_days.get(k,[]) if S._enough_data(d,S.live.H)] for k in inst}
print(inst,{k:len(v) for k,v in days.items()},flush=True)
for j in range(max(map(len,days.values()))):
  for k in inst:
    if j*5>=len(days[k]) or time.time()-t0>500: continue
    S.configure(k,S.policies,days[k][j*5])
    while not S.done: S.step(1.0)
    out.write(json.dumps({"s":k,"d":S.day_name,"c_max":S.day.series.c_max,"tot":[l["total"] for l in S.history[-1]["lanes"]],"h":[(h["time"],round(h["lam"]),h["need"],[l["target"] for l in h["lanes"]],[sum(l["minutes"]["viol"]) for l in h["lanes"]]) for h in S.history]})+"\n"); out.flush(); n+=1
print(n,"episodes",time.time()-t0)
