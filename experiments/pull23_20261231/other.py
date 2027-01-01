import glob,gzip,json,collections,os
for f in sorted(glob.glob('../../results/deltaai/runs/*')):
    r=glob.glob(f+'/panel/records*.gz')+glob.glob(f+'/panel/records*.jsonl'); 
    if not r or 'healthcare' in f: continue
    c=collections.Counter(); lab=collections.Counter(); ag=set(); ru=set()
    for g in r:
        for l in (gzip.open if g.endswith('gz') else open)(g,'rt'):
            x=json.loads(l); c[(x.get('phase'),x.get('t'))]+=1; ag.add(x.get('agent')); ru.add(x.get('run')); p=x.get('parsed') or {}; lab[str(p.get('label',p.get('verdict',list(p)[:4])))[:20]]+=1
    print(os.path.basename(f),'runs',len(ru),'agents',sorted(map(str,ag))[:8],'phases',[f'{a}@{b}:{n}' for (a,b),n in sorted(c.items(),key=str)[:8]],'labels',lab.most_common(6))
