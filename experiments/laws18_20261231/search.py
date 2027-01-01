"""PySR on one part. python search.py PART SECONDS SEEDS. Searches on part 0 only."""
import sys,json,time,numpy as np,pysr,sympy; from pysr import PySRRegressor; from common import load
t,SEC,SEEDS=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); d=load(t); ch=d['X'].ndim==3; NM=['turn' if z=='round' else z for z in d['names']]; K=d['X'].shape[1] if ch else 1
CH="""
function l(tree, dataset::Dataset{T,L}, options)::L where {T,L}
    s, ok = eval_tree_array(tree, dataset.X, options); ok || return L(Inf)
    K = %d; n = length(s) ÷ K; tot = zero(L)
    @inbounds for g in 0:(n-1)
        mx = T(-Inf); c = zero(T)
        for k in 1:K; i=g*K+k; if dataset.weights[i]>0; mx=max(mx,s[i]); end; if dataset.y[i]>0; c=s[i]; end; end
        z = zero(T); for k in 1:K; i=g*K+k; if dataset.weights[i]>0; z+=exp(s[i]-mx); end; end
        tot += L(log(z)-(c-mx))
    end
    r=tot/n; return isfinite(r) ? r : L(Inf)
end"""%K
BI="""
function l(tree, dataset::Dataset{T,L}, options)::L where {T,L}
    s, ok = eval_tree_array(tree, dataset.X, options); ok || return L(Inf); tot=zero(L)
    @inbounds for i in eachindex(s); a=abs(s[i]); tot += L(max(s[i],zero(T))-dataset.y[i]*s[i]+log1p(exp(-a))); end
    r=tot/length(s); return isfinite(r) ? r : L(Inf)
end"""
out=[]; pool=np.where(d['part']==0)[0]
for sd in range(SEEDS):
    r=np.random.default_rng(sd); uq=np.unique(d['q'][pool]); tr=set(r.permutation(uq)[:3*len(uq)//4]); i=np.array([z for z in pool if d['q'][z] in tr]); i=r.permutation(i)[:2500]; t0=time.time(); X=d['X'][i]; kw={}
    if ch: kw['weights']=d['m'][i].reshape(-1); X=X.reshape(-1,X.shape[2]); y=d['y'][i].reshape(-1)
    else: y=d['y'][i]
    m=PySRRegressor(loss_function=CH if ch else BI,binary_operators=['+','-','*','/','max','min','cond(x,y) = x > 0 ? y : zero(y)'],unary_operators=['exp','tanh','lg(x) = x > 0 ? log(x) : oftype(x,-7)','square'],extra_sympy_mappings={'cond':lambda x,y:sympy.Piecewise((y,x>0),(0,True)),'lg':lambda x:sympy.Piecewise((sympy.log(x),x>0),(-7,True))},maxsize=18,niterations=100000,timeout_in_seconds=SEC,populations=16,parsimony=.0003,nested_constraints={u:{v:0 for v in('exp','lg','tanh','square')} for u in('exp','lg','tanh','square')},random_state=sd,progress=False,verbosity=0,temp_equation_file=True,delete_tempfiles=True)
    m.fit(X,y,variable_names=NM,**kw); E=m.equations_
    for _,e in E.iterrows(): out.append(dict(seed=sd,complexity=int(e.complexity),loss=float(e.loss),eq=str(e.sympy_format)))
    print(t,f'search {sd+1}/{SEEDS} {time.time()-t0:.0f}s best loss {E.loss.min():.4f}: {E.iloc[-1].sympy_format}'[:230],flush=True); json.dump(out,open('formulas_'+t+'.json','w'),indent=1)
