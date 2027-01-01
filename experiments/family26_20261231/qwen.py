"""Does mixing models beat more samples of one model? Majority vote (ties shared) over n answers, all from one model or half and half. Questions with saved answers of both. Bootstrap by question."""
import json,glob,collections,numpy as np; import sys;sys.path.insert(0,"../pull23_20261231");from runs import B; rng=np.random.default_rng(0)
A=json.load(open('../laws18_20261231/all.json')); G=A['gold']; S3=collections.defaultdict(list); S4=collections.defaultdict(list)
for f in glob.glob(B+'sc20_vote_*')+glob.glob(B+'vanilla_debate_2*')+glob.glob(B+'r5_4agents*')+glob.glob(B+'r5_test*')+glob.glob(B+'r10_transcript*')+glob.glob(B+'vanilla_debate_confirm*'):
    for l in open(f+'/panel/decisions.jsonl'):
        r=json.loads(l)
        if r['round']==0: S3[r['id']]+=[x for a,x in r['labels'].items() if x and not('vanilla_debate_confirm' in f and a in('a1','a2','a3','a4') and 'repeat' not in f)]
for f in glob.glob(B+'r10_qwen4*'):
    for l in open(f+'/panel/decisions.jsonl'):
        r=json.loads(l)
        if r['round']==0: S4[r['id']]+=[x for x in r['labels'].values() if x]
for w in A['first']: S4[w['q']]+=w['l']
Q=[q for q in S3 if len(S4.get(q,[]))>=4 and len(S3[q])>=8]; Q8=[q for q in Q if len(S4[q])>=8]

if __name__=='__main__': json.dump(sorted(Q,key=lambda q:hash(q)%997 if 0 else int(''.join(ch for ch in q if ch.isdigit()))*7919%10007),open('questions.json','w')); print(len(Q),'questions')
