import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('ceiling.py').read())
P={n:X[...,c].argmax(1) for n,c in(('separate',0),('first',1),('debates',2),('protocols',3))}; k=list(P)
for i in range(4):
    for j in range(i): print(f'{k[j]:10s} {k[i]:10s} same pick {np.mean(P[k[i]]==P[k[j]]):.3f} | right only first {np.sum((P[k[j]]==y)&(P[k[i]]!=y))}, right only second {np.sum((P[k[i]]==y)&(P[k[j]]!=y))}')
print('ties at the top',[int(np.sum((X[...,c]==X[...,c].max(1,keepdims=True)).sum(1)>1)) for c in range(4)])
sh=lambda b:np.mean([(P['debates'][i]==y[i]) for i in range(len(Q)) if b(en[Q[i]].most_common(1)[0][1]/sum(en[Q[i]].values()))])
print('right when the winner takes: over 90%% of debates %.2f | 60-90%% %.2f | under 60%% %.2f'%(sh(lambda s:s>.9),sh(lambda s:.6<s<=.9),sh(lambda s:s<=.6)),[sum(b(en[q].most_common(1)[0][1]/sum(en[q].values())) for q in Q) for b in(lambda s:s>.9,lambda s:.6<s<=.9,lambda s:s<=.6)])
from collections import Counter
# the second choice: is the right answer usually next?
r=[sorted(O,key=lambda o:-en[q][o]).index(G[q]) for q in Q]; print('place of the right answer by debate wins',sorted(Counter(r).items()))
