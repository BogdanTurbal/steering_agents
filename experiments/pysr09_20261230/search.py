import numpy as np, time, json, sys
from pysr import PySRRegressor
d=np.load('old.npz'); X,y,m,q=d['X'],d['y'],d['m'],d['q']; K=6; NM=['own','peers','firm','alone','firmpeers','check']; uq=np.unique(q); SEC=int(sys.argv[1]); SEEDS=int(sys.argv[2])
LOSS="""
function softmax_loss(tree, dataset::Dataset{T,L}, options)::L where {T,L}
    s, ok = eval_tree_array(tree, dataset.X, options)
    ok || return L(Inf)
    K = 6; n = length(s) ÷ K; tot = zero(L)
    @inbounds for g in 0:(n-1)
        mx = T(-Inf); c = zero(T)
        for k in 1:K; i = g*K+k; if dataset.weights[i] > 0; mx = max(mx, s[i]); end; if dataset.y[i] > 0; c = s[i]; end; end
        z = zero(T)
        for k in 1:K; i = g*K+k; if dataset.weights[i] > 0; z += exp(s[i]-mx); end; end
        tot += L(log(z) - (c - mx))
    end
    r = tot/n
    return isfinite(r) ? r : L(Inf)
end"""
out=[]
for sd in range(SEEDS):
    t=time.time(); tr=set(np.random.default_rng(sd).permutation(uq)[:2*len(uq)//3]); g=np.repeat([z in tr for z in q],K)
    r=PySRRegressor(loss_function=LOSS,binary_operators=['+','-','*','/','max'],unary_operators=['exp','sqrt'],maxsize=18,niterations=100000,timeout_in_seconds=SEC,populations=20,parsimony=.0005,nested_constraints={'exp':{'exp':0,'sqrt':0},'sqrt':{'exp':0,'sqrt':0}},random_state=sd,progress=False,verbosity=0,temp_equation_file=True,delete_tempfiles=True)
    r.fit(X[g],y[g],weights=m[g],variable_names=NM); E=r.equations_
    for _,e in E.iterrows(): out.append(dict(seed=sd,complexity=int(e.complexity),loss=float(e.loss),eq=str(e.sympy_format)))
    print(f'search {sd+1}/{SEEDS} done in {time.time()-t:.0f}s | formulas {len(out)} | best loss {E.loss.min():.4f}',flush=True); json.dump(out,open('formulas.json','w'),indent=1)
print('FINISHED',flush=True)
