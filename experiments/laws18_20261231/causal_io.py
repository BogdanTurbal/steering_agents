E='../'; gold={}; rng=np.random.default_rng(0)
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
def load(*f):
    d={}
    for p in f:
        for l in open(E+p): r=json.loads(l); d[r['key']]=(r.get('parsed') or {}).get('label')
    return d
b='split155_20261230/'; r0=load('recognition_qwen4_20261230/records.jsonl'); lab=load(b+'labels.jsonl'); print('labels keys',list(lab)[:2])
