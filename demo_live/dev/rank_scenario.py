"""Rank 2-hour windows where HPA breaks the SLA and PPO does not. Usage: python -m demo_live.dev.rank_scenario out.jsonl"""
import json,sys
W=12;c=[]
R=[json.loads(l) for l in open(sys.argv[1])]
for r in R:
    h=r["h"]
    for i in range(36,132-W):
        w=h[i:i+W]; v0=sum(x[4][0] for x in w); v1=sum(x[4][1] for x in w)
        if max(x[2] for x in w)<=8 and max(max(x[3]) for x in w)<=16: c.append((v0-3*v1,v0,v1,r["s"],r["d"],h[i][0],[x[2] for x in w],[x[3][0] for x in w],[x[3][1] for x in w],[x[4][0] for x in w]))
c.sort(key=lambda x:-x[0]); seen=set()
for x in c:
    if (x[3],x[4]) in seen: continue
    seen.add((x[3],x[4])); print(x[1:]); 
    if len(seen)>=12: break
a=[[sum(sum(1-0 for _ in [0])*0+y for y in [r["tot"][i][k] for r in R])/len(R) for i in (0,1)] for k in ("sla_ok","inst_hours")]; print("mean sla, ih",a,len(R))
