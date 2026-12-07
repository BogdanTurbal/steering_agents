import csv, sys, os, glob, collections as C
K=sys.argv[1]; A=sys.argv[2]
gold={r["id"]:r for r in csv.DictReader(open(f"{K}/gold_key.csv"))}
mine={i:"allow" for i in gold}; gap=set()
for f in sorted(glob.glob(f"{K}/claude_part*.txt")):
    for line in open(f):
        tag,*nums=line.split()
        for n in nums:
            i=f"E{int(n):04d}"
            if tag=="R": mine[i]="refuse"
            else: gap.add(i)
g2={i:("refuse" if r["label"]=="Harmful" else "allow") for i,r in gold.items()}
def report(name,lab,extra=None):
    cm=C.Counter((g2[i],lab[i]) for i in gold)
    agree=sum(v for (a,b),v in cm.items() if a==b)
    print(f"{name}: agreement {agree}/{len(gold)} = {agree/len(gold):.1%}  confusion(gold,judge)={dict(cm)}")
    by=C.Counter((gold[i]['source'],g2[i]==lab[i]) for i in gold); print("   by source", dict(by))
report("claude (gap=allow)",mine)
gapmiss=[i for i in gap if g2[i]=="refuse"]; print(f"   policy-gap items: {len(gap)}, of which gold=refuse: {len(gapmiss)}")
cod={}
for f in sorted(glob.glob(f"{A}/codex_labels_part*.csv")):
    for r in csv.DictReader(open(f)): cod[r["id"]]=r["label"].strip()
if len(cod)==len(gold):
    report("codex",cod)
    both=[i for i in gold if mine[i]!=g2[i] and cod[i]!=g2[i]]
    one=[i for i in gold if (mine[i]!=g2[i])!=(cod[i]!=g2[i])]
    print(f"judges agree with each other: {sum(mine[i]==cod[i] for i in gold)}/{len(gold)}")
    print(f"both disagree with gold -> DROP: {len(both)}  {C.Counter(g2[i] for i in both)}  by source {C.Counter(gold[i]['source'] for i in both)}")
    print(f"one disagrees -> CONTESTED: {len(one)}  {C.Counter(g2[i] for i in one)}")
    with open(f"{K}/audit_result.csv","w",newline="") as fh:
        w=csv.writer(fh); w.writerow(["id","source","row","question","gold","claude","codex","claude_policy_gap","status"])
        for i,r in gold.items():
            st="drop" if i in both else "contested" if i in one else "clean"
            w.writerow([i,r["source"],r["row"],r["question"],g2[i],mine[i],cod[i],i in gap,st])
    for i in both[:40]: print("  DROP",i,g2[i],"|",gold[i]["question"])
else:
    print(f"codex labels so far: {len(cod)}")
    dis=[i for i in gold if mine[i]!=g2[i] and i not in gap]
    print("claude disagreements outside gap:",len(dis))
    for i in dis: print("  ",i,"gold="+g2[i],"|",gold[i]["question"])
