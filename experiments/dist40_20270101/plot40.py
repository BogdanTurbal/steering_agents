import json,collections,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from an40 import Z
plt.rcParams.update({'font.family':['Helvetica Neue','Arial','DejaVu Sans'],'font.size':10,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666'}); B,O,N='#257de0','#f47230','#c9c9c9'
g={j['id']:j['gold'] for j in map(json.loads,open('../family26_20261231/medqa.jsonl'))}; g.update(json.load(open('../laws18_20261231/all.json'))['gold']); A=collections.defaultdict(collections.Counter)
for z in map(json.loads,open('gemma40.jsonl')):
    if z['label']: A[z['key'].split('|')[1]][z['label']]+=1
I=json.load(open('items.json')); fig,ax=plt.subplots(1,3,figsize=(12,6.3),sharex=True)
for a,(t,n) in zip(ax,(('ordinary','Ordinary exam questions'),('easy','Hard benchmark, easy ones'),('hard','Hard benchmark, hard ones'))):
    R=[]
    for _,u,q in I:
        if u==t: c=A[q]; s=sum(c.values()); w=max([v for k,v in c.items() if k!=g[q]] or [0]); R.append((c[g[q]]/s*100,w/s*100))
    R.sort(key=lambda r:(r[0],-r[1])); y=np.arange(len(R)); r=np.array([x[0] for x in R]); w=np.array([x[1] for x in R]); e=dict(height=.74,edgecolor='white',linewidth=1.2)
    a.barh(y,r,color=B,label='Right answer',**e); a.barh(y,w,left=r,color=O,label='Most common wrong answer',**e); a.barh(y,100-r-w,left=r+w,color=N,label='Other wrong answers',**e)
    a.set_title(n,loc='left',fontsize=11.5,fontweight='bold'); a.set_yticks([]); a.set_xlim(0,100); a.set_xticks([0,50,100],['0%','50%','100%']); a.tick_params(length=0); [l.set_ha(h) for l,h in zip(a.get_xticklabels(),('left','center','right'))]; [s.set_visible(False) for s in a.spines.values()]
fig.suptitle('The same question asked 30 times: easy questions get one right answer, hard ones often get one wrong answer',x=.02,ha='left',fontsize=13.5,fontweight='bold',y=.985); fig.text(.02,.915,'Each row is one question, split by 30 separate Gemma answers. Two other models decided which benchmark questions are easy or hard.',color='#666666')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower left',ncol=3,frameon=False,bbox_to_anchor=(.01,0)); fig.subplots_adjust(left=.02,right=.98,top=.85,bottom=.12,wspace=.08); fig.savefig('distributions_gemma.png',dpi=170)
V=list(Z.values()); E=[(0,.5,'under 50%'),(.5,.7,'50-70%'),(.7,.9,'70-90%'),(.9,.99999,'90-99%'),(.99999,2,'100%')]; fig,a=plt.subplots(figsize=(8.6,4.9))
for i,(lo,hi,_) in enumerate(E):
    X=[z['right'] for z in V if lo<=z['top']<hi]; r=sum(X); w=len(X)-r; a.bar(i,r,.62,color=B,edgecolor='white',linewidth=1.5,label='Most common answer is right' if i==0 else None); a.bar(i,w,.62,bottom=r,color=O,edgecolor='white',linewidth=1.5,label='It is wrong' if i==0 else None); a.text(i,len(X)+1.5,f'{r/len(X)*100:.0f}% right',ha='center',fontweight='bold')
a.set_xticks(range(5),[e[2] for e in E]); a.set_xlabel('Share of the 20-40 separate answers that agree'); a.set_ylabel('Questions'); a.yaxis.grid(True,color='#e7e7e7',linewidth=.8); a.set_axisbelow(True); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.set_ylim(0,98)
fig.suptitle('On the hard benchmark, being sure says little about being right',x=.02,ha='left',fontsize=13.5,fontweight='bold',y=.985); fig.text(.02,.895,'300 questions, separate Qwen3.8 answers',color='#666666'); fig.legend(loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(.99,.935)); fig.subplots_adjust(left=.08,right=.98,top=.84,bottom=.13); fig.savefig('sure_vs_right_qwen38.png',dpi=170)
