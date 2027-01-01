import glob,json,os,collections
B=os.environ.get('BF','../../../followup')+'/results/deltaai/runs/healthcare_'
def run(name,blk=None):
    """all split debates of one saved run"""
    f=sorted(glob.glob(B+name+'_2*'))[0]+'/panel/decisions.jsonl'; d=collections.defaultdict(dict)
    for l in open(f): r=json.loads(l); d[r['run']][r['round']]=[r['labels'].get(f'a{i}') for i in range(1,len(r['labels'])+1)]
    o=[]
    for k,v in d.items():
        H=[v[t] for t in sorted(v)]
        if None not in H[0] and len(set(H[0]))>1: o.append(dict(q=k.split('#')[0],H=H,run=name,blk=k.split('#')[0]+'|'+(blk or name)))
    return o
PROMPTS=['r0_eliminate_to_two_200x2','r0_evidence_only_200x2','r0_if_wrong_200x2','r0_if_wrong_repeat2_200x2','r0_split_halves_200x2','r0_split_quarters_200x2','r0_three_correct_200x2','r0_trap_half_200x2','r0_two_correct_distinct_200x2','r0_two_correct_duel_200x2','r0_two_correct_keep_pool_200x2','r0_two_correct_pro_con_200x2','r0_two_probabilities_200x2','ranked_two_hidden_vanilla_debate_confirm200x2','ranked_two_revealed_vanilla_debate_confirm200x2','two_answer_vanilla_debate_confirm200x2','one_or_two_hidden_vanilla_debate_confirm200x2','ac_greedy_debate_confirm200x2','prompt_ac_greedy_debate_confirm200x2']
VAN=['vanilla_debate_confirm200x2','vanilla_debate_confirm_repeat2_200x2']
