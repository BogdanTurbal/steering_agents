"""Note 40, free: distribution of answers over the options of each question."""
import json,collections,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Helvetica Neue','Arial','DejaVu Sans'],'font.size':10,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666'}); B,O='#257de0','#f47230'; rng=np.random.default_rng(0)
a=json.load(open('../laws18_20261231/all.json')); gq=a['gold']; g={j['id']:j['gold'] for j in map(json.loads,open('../family26_20261231/medqa.jsonl'))}; g.update(gq); A=collections.defaultdict(collections.Counter)
for z in map(json.loads,open('gemma40.jsonl')):
    if z['label']: A[z['key'].split('|')[1]][z['label']]+=1
I=json.load(open('items.json')); T=(('ordinary','Ordinary exam questions (4 options)'),('easy','Hard benchmark, easy ones (10 options)'),('hard','Hard benchmark, hard ones (10 options)'))
import sys; PER=5 if 'compact' in sys.argv else 10; fig=plt.figure(figsize=(13,12.2 if PER==10 else 7.4)); top=.905 if PER==10 else .9; bh=.285
for b,(t,name) in enumerate(T):
    Q=[q for _,u,q in I if u==t][:PER]; y0=top-b*(bh+.012); fig.text(.035,y0-.012,name,fontsize=12,fontweight='bold')
    for i,q in enumerate(Q):
        L='ABCD' if t=='ordinary' else 'ABCDEFGHIJ'; n=sum(A[q].values()); x=fig.add_axes([.055+(i%5)*.187,(y0-.135-(i//5)*.122) if PER==10 else y0-.235,.168,.088 if PER==10 else .165]); v=[A[q][l]/n*100 for l in L]
        x.bar(range(len(L)),v,.72,color=[B if l==g[q] else O for l in L]); x.set_xticks(range(len(L)),list(L),fontsize=8.5); x.set_ylim(0,104); x.set_yticks([0,50,100],['0','50','100%'] if i%5==0 else ['']*3,fontsize=8); x.yaxis.grid(True,color='#e7e7e7',linewidth=.7); x.set_axisbelow(True); x.tick_params(length=0); [s.set_visible(False) for s in x.spines.values()]
        k=L.index(g[q]); x.get_xticklabels()[k].set(color=B,fontweight='bold')
fig.text(.035,.972,'How 30 separate answers spread over the options of each question',fontsize=14.5,fontweight='bold'); fig.text(.035,.948 if PER==10 else .935,f'Gemma, the first {PER} randomly drawn questions of each group. The letter of the right answer is blue and bold.',color='#666666')
fig.legend([plt.Rectangle((0,0),1,1,color=c) for c in(B,O)],['Right answer','Wrong answer'],loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(.985,.96)); fig.savefig('options_per_question.png' if PER==10 else 'options_compact.png',dpi=140)
if PER==5: sys.exit()
sc=json.load(open('../laws18_20261231/samples.json')); q4={w['q']:sum(x==gq[w['q']] for x in w['l']) for w in a['first'] if None not in w['l']}
def ranks(v): c=sorted(collections.Counter(v).values(),reverse=True); return (np.array(c+[0]*(10-len(c)))/len(v))[:10]
G=[('Easy: 4 of 4 Qwen4 answers right',[q for q in sc if q4.get(q)==4]),('Middle: 1 to 3 right',[q for q in sc if q4.get(q) in(1,2,3)]),('Hard: none right',[q for q in sc if q4.get(q)==0])]
fig,ax=plt.subplots(1,3,figsize=(12,4.3),sharey=True)
for x,(n,Q) in zip(ax,G):
    R=np.array([ranks(sc[q]) for q in Q]); m=R.mean(0)[:5]*100; rt=np.array([[0 if collections.Counter(sc[q]).most_common()[k:k+1]==[] else collections.Counter(sc[q]).most_common()[k][0]==gq[q] for k in range(5)] for q in Q],float); x.bar(range(5),m,.66,color=B)
    print(n,len(Q),'average share by rank',m.round(1),'| chance this rank is the right answer',rt.mean(0).round(2))
    for i,y in enumerate(m): x.text(i,y+2,f'{y:.0f}%',ha='center')
    x.set_title(f'{n} ({len(Q)})',loc='left',fontsize=11,fontweight='bold'); x.set_xticks(range(5),['1st','2nd','3rd','4th','5th']); x.set_yticks([]); x.set_ylim(0,105); x.tick_params(length=0); [s.set_visible(False) for s in x.spines.values()]
fig.suptitle('Average share of the most common answer, the second most common, and so on',x=.02,ha='left',fontsize=13.5,fontweight='bold',y=.985); fig.text(.02,.885,'Qwen3.8, benchmark questions, 20 or 40 separate answers each',color='#666666'); fig.subplots_adjust(left=.02,right=.98,top=.77,bottom=.1,wspace=.08); fig.savefig('options_by_rank.png',dpi=160)
# same shape, sure-right against sure-wrong; and letters
L='ABCDEFGHIJ'; n=len(sc); key=np.array([sum(gq[q]==l for q in sc) for l in L])/n; ans=np.mean([[v.count(l)/len(v) for l in L] for v in sc.values()],0); print('letter: share of right answers',dict(zip(L,key.round(2))),'\nletter: share of model answers',dict(zip(L,ans.round(2))))
U=[q for q in sc if collections.Counter(sc[q]).most_common(1)[0][1]/len(sc[q])<.9]; ok=[q for q in U if collections.Counter(sc[q]).most_common(1)[0][0]==gq[q]]
print('not sure (<90%):',len(U),'| average shape when top is right',np.mean([ranks(sc[q]) for q in ok],0)[:5].round(2),len(ok),'| wrong',np.mean([ranks(sc[q]) for q in U if q not in ok],0)[:5].round(2),len(U)-len(ok))
two=[q for q in U if ranks(sc[q])[:2].sum()>=.9]; print('of these, two answers hold >=90%:',len(two),'; right one is among the two: %.2f'%np.mean([gq[q] in [k for k,_ in collections.Counter(sc[q]).most_common(2)] for q in two]),'; in the more scattered ones: %.2f'%np.mean([gq[q] in [k for k,_ in collections.Counter(sc[q]).most_common(2)] for q in U if q not in two]))
