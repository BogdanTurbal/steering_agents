"""Can the benchmark's filter alone create 'sure but wrong'? Imaginary questions: every answer gets a pull shared by all models (share r) plus a pull of its own per model; the right answer gets +T. Filter: drop a question if any of 5 'basic' models is right 4 of 4 times. Then look at a new model."""
import numpy as np; rng=np.random.default_rng(0); N=60000; K=10
def soft(u): e=np.exp(u-u.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
print('T    r   | new model before filter: right, right when sure | kept | after filter: right, right when sure, sure share, same wrong answer as another model')
for T in(3.,5.,7.):
    for r in(.4,.7):
        s=2.5; z=rng.normal(size=(N,K))*np.sqrt(r); P=lambda t:soft(s*(z+np.sqrt(1-r)*rng.normal(size=(N,K)))+t*np.eye(K)[0]); keep=np.ones(N,bool)
        for _ in range(5): keep&=rng.random(N)>P(T-1)[:,0]**4
        A,B=P(T),P(T); top=A.max(1); sure=top>.9; ok=A.argmax(1)==0; f=lambda m:(A[m,0].mean(),ok[m&sure].mean()); a=f(keep|True); b=f(keep); W=(A[:,1:]*B[:,1:]).sum(1)[keep].sum()/((1-A[:,0])*(1-B[:,0]))[keep].sum()
        print(f'{T:.0f}  {r:.1f} | {a[0]:.2f} {a[1]:.2f} | {keep.mean():.2f} | {b[0]:.2f} {b[1]:.2f} {sure[keep].mean():.2f} {W:.2f}')
