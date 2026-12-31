import json,numpy as np
src=open('score.py').read().split("own,peers,firm,alone,fp,ck=range(6)")[0]; exec(src)
tr=set(np.random.default_rng(0).permutation(np.unique(O[3]))[:2*len(np.unique(O[3]))//3]); g=np.array([z in tr for z in O[3]])
for z in json.load(open('formulas.json')):
    e,f,c=make(z['eq']); print(z['complexity'],'PySR %.4f  python %.4f '%(z['loss'],nl(f,c,sub(O,g)).mean()),z['eq'][:90])
