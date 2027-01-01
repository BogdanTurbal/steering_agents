"""Report on the work after the first full experiment log (HTML -> PDF with headless Chrome). Numbers come from notes/experiments/17-38."""
import os,re,subprocess,tempfile
H=os.path.dirname(os.path.abspath(__file__))
css='''@page{size:A4;margin:13mm 17mm 14mm;@bottom-right{content:counter(page);font:8.5pt -apple-system,Arial,sans-serif;color:#66645e}}body{font:9.7pt/1.4 -apple-system,"Helvetica Neue",Arial,sans-serif;color:#1c1b19;margin:0}
h1{font-size:20pt;line-height:1.2;margin:0 0 3pt}h2{font-size:14.5pt;margin:14pt 0 4pt;break-after:avoid}h3{font-size:11.5pt;margin:12pt 0 3pt;break-after:avoid}p{margin:0 0 5pt}.sub{color:#66645e;margin-bottom:10pt}
.tl{background:#f1f5fb;padding:10pt 13pt;border-radius:5pt}.tl h2{margin:0 0 4pt;font-size:13pt}ul,ol{margin:0 0 6pt;padding-left:15pt}li{margin-bottom:2.5pt}
table{border-collapse:collapse;width:100%;margin:5pt 0 8pt;break-inside:avoid;font-size:9.2pt}th,td{text-align:left;padding:2.4pt 7pt 2.4pt 0;border-bottom:.5pt solid #d9d7d0;vertical-align:top}th{color:#66645e;font-weight:600}.n td:not(:first-child),.n th:not(:first-child){text-align:right}
.f{background:#f6f5f1;border-radius:4pt;padding:7pt 12pt;margin:5pt 0 8pt;font-size:10.3pt;text-align:center;break-inside:avoid}.q{background:#f6f5f1;border-radius:4pt;padding:6pt 11pt;margin:4pt 0 7pt;font-size:9.2pt;break-inside:avoid}.k{break-after:avoid}.m{break-inside:avoid}.s{font-size:9.2pt;color:#4b4a45}a{color:#1f5fae}
.b{margin:6pt 0 9pt;break-inside:avoid}.b div{display:flex;align-items:center;margin:3pt 0}.b span{width:128pt}.b i{display:block;height:11pt;background:#2a6fbb;border-radius:0 3pt 3pt 0;margin-right:6pt}'''
def tb(h,rows,c='n'): return f'<table class="{c}"><tr>'+''.join(f'<th>{x}</th>' for x in h)+'</tr>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for r in rows)+'</table>'
def ex(t,q,did,res,mean): return f'<h3>{t}</h3><p class="k"><b>Question.</b> {q}</p><p><b>What we did.</b> {did}</p><div><p class="k"><b>Result.</b></p>{res}</div><p class="m"><b>What it means.</b> {mean}</p>'
bars=lambda R:'<div class="b">'+''.join(f'<div><span>{n}</span><i style="width:{v*6}pt"></i>{v:.1f}%</div>' for n,v in R)+'</div>'

strong=ex('Can a bigger model find answers that the debate misses?','When small agents disagree, is the right answer really hard to recognise, or are the agents too weak to see it?',
'We took 684 questions where four Qwen4 agents disagreed and a debate was already saved. DeepSeek answered each question twice. <b>As referee</b>, it saw only the different answers the four agents had proposed, in random order, without votes or arguments. <b>Alone</b>, it saw all ten options and nothing from the agents. We wrote down the two questions to answer before the run.',
bars([('First vote of 4 agents',34.2),('Debate',39.5),('Agents + DeepSeek referee',47.9),('DeepSeek alone',48.1)])+'<p class="s">630 questions where DeepSeek gave both answers. In the other 54, at least one answer is missing because it ran out of space.</p>'+
tb(['Difference, points','630 questions','All 684, missing answers count as wrong'],[('<b>Referee minus debate</b>','<b>+8.4 (+4.7 to +12.4)</b>','<b>+7.5 (+3.9 to +11.3)</b>'),('DeepSeek alone minus debate','+8.6 (+4.4 to +12.8)','+6.1 (+2.2 to +10.2)'),('<b>Referee minus DeepSeek alone</b>','<b>−0.2 (−3.8 to +3.5)</b>','<b>+1.5 (−2.0 to +5.0)</b>')]),
'The gain comes from the bigger model. It brings its own knowledge and thinks longer, so this is not a better debate. The four small agents add nothing overall: DeepSeek alone is as good, and cheaper: about 0.08 cents per question, against about 0.14 for four first answers and the referee, and about 0.29 for four first answers and a debate. An earlier small test on 94 other questions pointed the same way.')
strong+=ex('When do the small agents help DeepSeek?','The referee and DeepSeek alone score the same. Do they win on the same questions?','We split the same 630 questions into groups. We did this after seeing the main result.',
tb(['Group','Questions','Debate','DeepSeek alone','Referee'],[('At least one agent had the right answer','424','58.3%','64.4%','<b>71.2%</b>'),('No agent had it','206','1.0%','<b>14.6%</b>','0%'),('Three against one, the lone agent is right','130','19.6%','55.4%','<b>69.2%</b>'),('Three against one, the majority is right','160','<b>95.6%</b>','75.6%','77.5%')]),
'A short list helps when the right answer is on it (+6.8 points, +2.1 to +11.8) and hurts when it is not. The two cancel out. The referee saves many lone right agents, but it also rejects right majorities more often than a debate does.')
strong+=ex('Is it knowledge or just longer thinking?','DeepSeek also thinks longer than our small agents. Can Qwen4 do the same if we let it think longer?',
'This was a small trial on 40 of the 684 questions. Qwen4 answered alone and as referee, with the same two prompts as DeepSeek, once with low and once with high thinking effort. High effort gave two to three times longer answers.',
tb(['40 questions','Low effort','High effort'],[('Qwen4 alone','32.5%','40.0%'),('Qwen4 as referee','35.0%','35.0%'),('Debate on the same questions, for comparison','46.3%','')]),
'We see no sign that longer thinking lets Qwen4 beat debate. But 40 questions are too few to decide. On these 40, DeepSeek was also below debate (42.5% alone, 37.5% as referee), so the sample favours debate by chance.')
strong+=ex('Are some official answers wrong?','Sometimes every model agrees and the official answer says they are all wrong. Who is mistaken?',
'We looked at 94 questions answered by four Gemma and four Qwen4 agents. All eight agreed on 26 of them. DeepSeek then answered alone, without seeing their answer.',
'<ul><li>When all eight agents agreed, they were right on only 14 of 26 questions (54%).</li><li>On the other 12, DeepSeek gave the same “wrong” answer on 10. With ten options, blind guessing would match about once.</li><li>In the larger test, both DeepSeek answers and the finished debate agreed on 275 questions. By the official key they were right on only 57.5%.</li></ul>',
'Either some official answers are wrong, or three different model families share the same mistakes. Our data cannot tell which. A clinician should check those 10 questions first. Their MedXpertQA numbers are Text-1135, 1456, 2006, 2117, 2170, 2381, 242, 305, 559 and 765.')

math=f'''<h3>The formula we have now</h3><p>It gives the chance that an agent picks an answer in the next round. Only answers that somebody holds right now can be picked. Each gets a score:</p>
<div class="f">score = own weight (if it is my answer) + peer weight × number of peers who hold it<br>+ push (if it is the right answer) + <b>hidden pull</b><br><br>chance = exp(score) / sum of exp(score) over the answers on the table</div>
<ul><li><b>Hidden pull</b> is a preference that all agents share for some answers on a question. We cannot see it directly. We estimate its usual size from how agents move together.</li><li><b>Push</b> is how much agents lean to the right answer beyond votes and the pull. To use it you must already know the right answer, so it explains debates but cannot choose an answer.</li><li>The first round has its own weights for the own answer and for peers.</li></ul>'''
math+=ex('Is this formula better than the earlier ones?','Two earlier formulas exist. One scores an answer by what the model knows alone, by own answer, peers and the push. The other uses one number: 1.39 × the number of supporters who keep their answer when they check it alone. Is the new one better?',
'All formulas predicted how Qwen4 agents answer after the first debate round. For a fair test, fitted formulas were scored on questions they had not seen. Lower error is better. The first column measures knowledge with 4 fresh answers per question, as the formula intends. The second uses 4 private re-checks instead.',
tb(['Formula','Error, 155 questions','Error, 528 questions'],[('Own answer and votes only','0.505','0.389'),('Knowledge formula, its original numbers','0.497','0.348'),('Knowledge formula, numbers refitted','0.490','0.346'),('1.39 × firm supporters','0.457','0.356'),('<b>Current formula with hidden pull</b>','<b>0.444</b>','<b>0.335</b>'),('Knowledge formula + hidden pull','0.445','0.320'),('Current formula + firm supporters','0.416','0.315')]),
'The hidden pull was the missing part. With it, both older ideas improve. Against the refitted knowledge formula on 528 questions, the gain of the current one alone is not certain (0.011, −0.003 to 0.027).')
math+=ex('What is the hidden pull?','Does it belong to the question, to one debate, to one round or to one agent?',
'We used 454 Qwen3.8 debates on 182 questions. Most questions were debated more than once, so we could separate the parts. We also compared debates on the same question started with different prompts.',
tb(['The pull belongs to…','Size'],[('<b>the question</b> (the same in every debate on it)','<b>1.25 ± 0.06</b>'),('<b>the round</b> (new each round)','<b>0.79 ± 0.13</b>'),('one debate','0.11 ± 0.09'),('one agent','0.00 ± 0.12')])+'<ul><li>About 70% of the pull stays with the question and about 30% is new in each round.</li><li>Six other ways to start a debate shared 85 to 100% of the question’s pull with a plain debate.</li><li>When agents could not see each other’s arguments, the question’s pull was about half as strong.</li></ul>',
'Changing the prompt or the rules mostly repeats the same preferences. This is our best explanation for why ten different protocols scored about the same.')
math+=ex('Does the formula work elsewhere?','A formula can look good only on the data it was made from.',
'We kept all numbers fixed and applied it to other debates.',
tb(['Test without refitting','Result'],[('5 agents instead of 4 (53 questions)','Better than without the pull. Predicts how strongly growing answers keep growing: 0.47, real 0.52'),('21 ways to set up a debate, Qwen3.8','Better than votes alone in 21 of 21'),('Gemma, a model from another company','Better than votes alone on both question sets')],'')+'<p>We also added 17 other terms, one at a time. The best one lowered the error by only 0.3%.</p><p>The formula still has three clear failures: it predicts too few changes in late rounds, it cannot rank debate set-ups by accuracy, and for Gemma it predicts too few right answers (36% against a real 41% on hard questions, 59% against 70% on ordinary ones).</p>',
'How votes move is similar across models. How strongly a model leans to the right answer is not, and must be measured for each model.')
math+=ex('Why do growing answers keep growing?','An answer that has just gained supporters tends to gain more, even when the vote is now equal. Agents do not see the vote history. What carries this?',
'We took all 39 saved debates that stood at two against two where one answer had just gained. Four agents continued each debate under three conditions. If nothing carries the trend, the growing answer should get 50%.',
tb(['What agents see','The growing answer gets'],[('Votes and all arguments','61.5% (52.6 to 70.5)'),('<b>Votes and only their own argument</b>','<b>65.4% (56.4 to 73.7)</b>'),('Votes only','48.1% (38.5 to 57.7)')]),
'The agent’s own written reason is enough to carry the trend (+17.3 points against votes only, 6.4 to 28.2). Other agents’ arguments add nothing we can see. This is a small test with one model.')
math+=ex('Does debate make agents better at seeing the truth?','Agents move to right answers more often than to wrong ones. Is that because of the discussion?',
'We compared the same 2,060 Qwen4 agents, from the same first answers, once re-checking alone and once in the first debate round.',
tb(['Weight of…','Alone','In debate','Change'],[('own answer','2.45','1.53','−0.92 (−1.18 to −0.72)'),('each peer','0.41','1.34','+0.92 (+0.80 to +1.06)'),('the right answer','0.60','0.64','+0.04 (−0.16 to +0.27)')])+'<p>Peers have some weight even when the agent cannot see them, because all agents share the same pull. So about 31% (25 to 37) of what looks like following others is really shared opinion.</p>',
'We see no sign that debate improves judgement. Votes create pressure and arguments make agents less attached to their own answer. Debate wins because a lone agent holds out more often when it is right.')

wall=ex('Can we get more from one model by asking it more?','Maybe one debate is just too little. What if we use everything?',
'For 200 hard questions we had 42 debates, 20 runs of ten other protocols and 32 separate answers, all from Qwen3.8. We combined them in several ways, including weights learned on other questions.',
tb(['Final answer taken from','Right'],[('<b>One plain debate</b>','<b>41.9%</b>'),('32 separate answers, most common','41.0%'),('42 debates, most common winner','41.0%'),('20 protocol runs, most common winner','41.0%'),('Everything, learned weights','41.0%')])+'<ul><li>When one answer won more than 90% of the debates, it was right only half of the time.</li><li>The right answer appeared at least once on 90% of the questions. The model says it but does not choose it.</li></ul>',
'For this model and these questions, more debates, votes or protocols are very unlikely to add more than about 2 points.')
wall+=ex('Is the limit the debate, or the benchmark?','MedXpertQA was built to be hard for AI. Its authors removed questions that a basic model got right four times out of four, and kept those that all models got wrong (<a href="https://arxiv.org/pdf/2501.18362">paper</a>). Does this create the limit?',
'Gemma answered 149 of our hard questions and the full MedQA test set of ordinary medical exam questions, which did not go through this filter. Four agents each, with debates when they disagreed.',
tb(['Gemma','Hard questions, 149','Ordinary questions, about 1,270'],[('One answer is right','35.2%','89.3%'),('<b>All four agree: right</b>','<b>43.7%</b>','<b>95.0%</b>'),('When they disagree, vote → debate','29.5% → 41.0%','62.6% → 72.4%'),('Gain of debate when they disagree, points','+11.5 (+3.8 to +19.9)','+9.8 (+4.0 to +15.8)'),('Gain of debate over all questions, points','','+1.3 (+0.5 to +2.2)')])+'<p>A first sample of ordinary questions showed a gain of 19 points, which was mostly luck. On the 973 questions added later the gain was 6.9 points (0.0 to 13.7), so on new questions alone it is not certain.</p>',
'“All agents agree but are wrong” is mostly a feature of this benchmark or of its difficulty. On ordinary questions agreement is a good sign. Debate helps when agents disagree, but this is rare there, so the total gain is about 1 point.')
wall+=ex('Do different models make different mistakes?','If two models fail on different questions, mixing them should help.',
'We mixed first answers of Qwen4 and Qwen3.8 on 282 questions, and of Qwen4 and Gemma on 94 questions.',
'<ul><li>When both Qwen models were wrong, they gave the same wrong answer 71% of the time. A two-plus-two vote scored 40.7%, four Qwen4 answers 41.9%.</li><li>Gemma and Qwen4: two-plus-two 37.2%, Qwen4 alone 38.6%, all eight together 35.5%.</li></ul>',
'Mixing votes of these models does not help. We did not run a real debate between different models.')

ways=tb(['Idea','What happened','Verdict'],[
('<b>Show who is firm.</b> Agents see which peers kept their answer when asked again alone','Gemma, 55 disagreements: 70.9% right, plain debate 67.3%. Difference +3.6 points (−3.6 to +10.9)','Not confirmed. Only a large effect would show'),
('<b>Force doubt.</b> When all agree, someone must argue against the answer','20 saved Qwen3.8 runs: repaired 5.3% of wrong agreements, broke 6.0% of right ones','No gain'),
('<b>Look it up.</b> Agents get passages from 18 medical textbooks. This tests agents with a tool, so it is not a better debate','Ordinary questions, all four wrong: 20% repaired, 10% with unrelated passages (+10 points, 1.8 to 19.1). Hard questions, all four right: still right 76%, against 90%','No net gain with simple keyword search'),
('<b>Trust a lone agent if a majority agent joins it when re-checking alone</b>','Gemma, fresh re-checks: +0.6 points (−0.6 to +2.3). The signal is real (lone agent right in 14 of 18 cases, otherwise 16%), but debate usually finds these answers itself','Not confirmed'),
('<b>Read the arguments with a small neural network</b>','Same accuracy as counting votes (39.8%). It did find a planted test clue, so a strong clue is probably not there','No gain')],'')

html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>What limits AI agents that debate medical questions?</title><style>{css}</style>
<h1>What limits AI agents that debate medical questions?</h1><p class="sub">Findings of the second part of the project · 31 December 2026 and 1 January 2027</p>
<div class="tl"><h2>Short version</h2><ul>
<li><b>No protocol that uses only the small models clearly beats debate.</b> We tried several new ones.</li>
<li><b>A bigger model does better, but it does not need the small agents.</b> On questions where four small agents disagree, debate is right 40% of the time. DeepSeek choosing between their answers is right 48% of the time, and DeepSeek alone also 48%. This is the bigger model’s own ability, not a better way to work together.</li>
<li><b>We have a better formula for how agents move.</b> It adds a hidden preference that all agents share. It works on other models and set-ups without new fitting.</li>
<li><b>This shared preference explains the limit.</b> Repeating a debate or changing its rules mostly repeats the same mistakes. 42 debates together were no better than one.</li>
<li><b>Debate helps when agents disagree.</b> On ordinary medical questions this is rare, so the total gain is only about 1 point.</li>
<li><b>Some official answers may be wrong.</b> On 10 questions, three model families agree with each other and not with the official answer. A clinician should check them.</li></ul></div>

<h2>Setup</h2>
<p><b>Background.</b> In the first part of the project we tested many ways to reach a final answer after four agents give their first answers. None clearly beat a plain debate. This part asks why, and what could.</p>
<p><b>How a debate works.</b> Four copies of one model answer a question alone. If they all agree, that is the final answer. If not, each agent sees the answers and short arguments of the others and answers again, for at most five rounds. The most common answer wins. The <b>first vote</b> is the most common answer before any debate.</p>
<p class="k"><b>Questions.</b></p><ul><li><b>Hard questions:</b> MedXpertQA, text only, 10 options. Used in all tests unless we say otherwise.</li><li><b>Ordinary questions:</b> the MedQA test set, 1,273 medical exam questions, 4 options.</li></ul>
<p class="k"><b>Models.</b></p>{tb(['Model','Role'],[('<a href="https://openrouter.ai/qwen/qwen4-35b-a3b">Qwen4-35B-A3B</a>','Small agent in most debates'),('Qwen3.8-27B','Small agent in the saved debates from the Princeton cluster runs'),('<a href="https://openrouter.ai/google/gemma-4-26b-a4b-it">Gemma 4 26B</a>','Small agent from another company'),('<a href="https://openrouter.ai/deepseek/deepseek-v4.1-flash-1214">DeepSeek V4.1 Flash 1214</a>','Bigger model, used as referee and alone. It also thinks longer than the small agents')],'')}
<p><b>How to read the numbers.</b> A range in brackets, such as (+4.7 to +12.4), is a 95% confidence interval. If it includes zero, the difference may be only luck. “Points” means percentage points. A right answer in a two-way tie counts as half. Accuracy looks low when we show only questions where agents disagree, because these are the hard ones.</p>
<p><b>Cost.</b> All new paid runs cost $2.15 together. Most of the work used saved answers.</p>

<h2>1. How agents move in a debate</h2>{math}
<h2>2. Where the limit is</h2>{wall}
<h2>3. Ways to beat debate that did not work</h2><p class="k">All of these used only small models.</p>{ways}
<h2>4. What a bigger model tells us</h2>{strong}

<h2>What we got wrong on the way</h2>
<ul><li><b>“Debate gains 19 points on ordinary questions.”</b> This came from 43 debates. With 174 it is about 10, and about 7 on the new ones alone.</li>
<li><b>“The hidden pull never changes.”</b> About 30% of it is new each round. An early simulation that seemed to fit perfectly had an error.</li>
<li><b>“Nothing more can be found on these questions.”</b> More output from one small model did not help. But a bigger model does find more right answers, so the official answers are not the whole problem.</li></ul>

<h2>What we think is going on</h2>
<ol><li>Copies of one model share preferences for certain answers, right or wrong. Votes and arguments spread them.</li>
<li>Debate gains a little because right lone agents hold out more often than wrong ones.</li>
<li>More talk between the same agents brings no new knowledge. So the limit is mostly what the model knows and can recognise.</li>
<li>A bigger model moves this limit by itself. We have no case where agents working together clearly add something that one good model lacks.</li></ol>

<h2>What to do next</h2>
<ol><li><b>Compare methods only with the same model.</b> Otherwise we measure the model and not the teamwork. The direct next test is Qwen4 with high thinking effort, alone and as referee, on all 684 questions, for about $0.70. If the referee wins, the agents’ answers add something real. If both lose to debate, DeepSeek’s advantage is probably knowledge.</li>
<li><b>Ask a clinician to check the 10 questions</b> where three model families agree against the official answer.</li>
<li><b>Test debate between copies of a strong model.</b> All our debates used small ones.</li>
<li><b>Report results on ordinary questions too.</b> MedXpertQA alone makes agreement look much less reliable than it is.</li></ol>

<h2>Limits</h2>
<ul><li>The main result uses one strong model, one benchmark and only questions where the small agents disagreed.</li>
<li>DeepSeek may have seen these public questions in training. We did not check this. The same is true for Gemma and MedQA.</li>
<li>DeepSeek differs from the small agents in two ways: it is another model and it thinks longer. We have not separated the two. Our trial with longer thinking is too small.</li>
<li>61 of 1,368 DeepSeek answers are missing, because the model ran out of space twice. They are harder questions than average, so we show both ways of counting.</li>
<li>We tried many ideas on the same saved questions. Results with a plan written before the run are the most reliable: the DeepSeek test on 684 questions, the test with growing answers, and the tests of showing firmness, looking things up and trusting a lone agent.</li></ul></html>'''
open(H+'/report.html','w').write(html)
with tempfile.TemporaryDirectory() as t: subprocess.run([os.environ.get('CHROME','/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'),'--headless=new','--disable-gpu','--no-pdf-header-footer','--user-data-dir='+t,'--print-to-pdf='+H+'/debate_limits_followup.pdf','file://'+H+'/report.html'],check=True,capture_output=True,timeout=60)
