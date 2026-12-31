# The math of debate in the V6 report

Explains Section 10 of `healthcare_panel_results_v6.pdf`. The report states no formal theorems. The propositions below are its claims written out as theorems, with the assumptions each one needs. Remarks marked **Note** are ours, not the report's.

Data behind the fits: Qwen3.8-27B, 4 agents, Vanilla Debate, 200 MedXpertQA questions x 4 repeats.

## Main idea

A debate does two jobs:

1. **Supply:** does any agent propose the right answer?
2. **Use:** if so, does the panel end on it?

The report's conclusion is that supply is easy to raise and use is the bottleneck.

## Symbols

| Symbol | Meaning | Vanilla value |
|---|---|---|
| $\pi_q(o)$ | chance that one agent, alone, answers option $o$ on question $q$ | from 40 samples |
| $p_q = \pi_q(g)$ | chance that one agent is right ($g$ = right answer) | mean 0.39 |
| $K_t$ | number of right agents after round $t$, out of $n$ | |
| $C$ | ceiling: share of questions where someone proposes $g$ in round 0 | 0.54 |
| $V_0$ | round-0 vote accuracy (a tie counts as wrong) | 0.371 |
| $H = C - V_0$ | headroom: $g$ was proposed but the vote missed it | 0.164 |
| $\rho$ | recovery: share of headroom questions that end right | 0.34 |
| $\delta$ | damage: share of right votes that end wrong | 0.03 |
| $\iota$ | share of uncovered questions that end right | about 0.007 |
| $A$ | final accuracy | 0.419 |

## 1. Supply

**Proposition 1 (ceiling).** If agents answer independently given the question and $p_q \sim \text{Beta}(a,b)$, then

$$C_n = 1 - \frac{B(a,\,b+n)}{B(a,b)}, \qquad 1 - C_n \sim \frac{\Gamma(a+b)}{\Gamma(b)}\, n^{-a}.$$

*Why:* all $n$ agents miss with probability $(1-p_q)^n$; average that over the Beta distribution.

*Fit:* $a = 0.15$, $b = 0.23$. This is U-shaped: most questions are almost always right or almost always wrong. Halving the uncovered share takes about $2^{1/a} \approx 100$ times more samples, so resampling runs out quickly.

**Proposition 2 (where headroom lives).** For 4 agents, where $c$ is the chance that two wrong agents agree, a question contributes

$$h(p) = 4p(1-p)^3 + 6c\,p^2(1-p)^2.$$

*Why:* the vote misses $g$ when exactly one agent is right, or when it is 2 against 2.

It peaks at $p \approx 0.34$ and is zero at $p = 0$ and $p = 1$, so only medium-difficulty questions give headroom.

**Proposition 3 (large votes).** If the most common wrong answer takes a share $w$ of all wrong answers, a very large vote is right exactly when

$$p_q > p^* = \frac{w}{1+w}.$$

*Why:* the vote converges to the most likely option, so $g$ needs $p_q > w(1-p_q)$.

Here $w = 0.80$, so $p^* \approx 0.45$. Wrong answers cluster so strongly that ten options behave almost like two.

## 2. Use

**Proposition 4 (accounting identity).** Always, with no assumptions,

$$A = V_0 + H\rho - V_0\,\delta + (1-C)\,\iota.$$

Ignoring the last term, debate helps exactly when $\rho/\delta > V_0/H$ (2.3 for Vanilla). High starting accuracy hurts twice: less to gain, more to lose.

**Proposition 5 (copying gains nothing).** If every agent keeps its answer with the same probability and otherwise copies a random peer, then

$$\mathbb{E}[K_{t+1} \mid K_t] = K_t,$$

and a panel that ends unanimous is right with probability $K_0/n$.

*Why:* each agent has the same total influence on the next round, so the average is preserved. The final probability follows because $K_t$ is a martingale.

So discussion alone creates no accuracy. A gain needs agents to lean towards the right answer.

**Note:** the "same probability" condition matters. With unequal stubbornness the result changes.

**Measured behaviour.** Chance that the final decision is right, given $k$ right agents in round 0:

| $k$ | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Copying ($k/4$) | 0 | 0.25 | 0.50 | 0.75 | 1 |
| Measured $R_k$ | 0.01 | 0.21 | 0.65 | 0.95 | 1.00 |

One right agent is too few; two are usually enough.

## 3. The choice model

This is the core model. In the next round an agent picks option $o$ with probability

$$\Pr(o) \propto \exp\big(\theta \log \pi_q(o) + \kappa\,\mathbf{1}[o = \text{own}] + \lambda_{m(o)} + \tau\,\mathbf{1}[o = g]\big),$$

where $m(o)$ is the number of peers holding $o$, and $\lambda_0 = 0$.

| Term | Meaning | Round 1 | Later rounds |
|---|---|---|---|
| $\theta$ | trust in own knowledge | 0.54 | 0.31 |
| $\kappa$ | persistence | 1.15 | 0.93 |
| $\lambda_1, \lambda_2, \lambda_3$ | conformity to 1, 2, 3 peers | 1.59, 2.60, 3.37 | 2.80, 3.90, 6.17 |
| $\tau$ | discernment: extra pull of an answer because it is right | 0.60 [0.25, 1.01] | 0.07 [-0.34, 0.49] |

Nearly all useful selection happens in round 1. After that, agents mostly conform.

**Proposition 6 (lone right agent).** Against three peers who agree on a wrong option $w$, the model favours $g$ over $w$ only if

$$\theta \log\frac{\pi_q(g)}{\pi_q(w)} > \lambda_3 - \kappa - \tau.$$

In round 1 this means the model alone must find $g$ about 20 times as likely as $w$. In that case three peers would rarely have picked $w$.

## 4. Adding noise or diversity

**Proposition 7 (value of a replacement).** Replace one agent's round-0 answer with a source that is right with probability $u_q$. If its wrong answers are of the same kind as before,

$$\Delta A = \mathbb{E}_q\big[(u_q - p_q)\,G_q\big], \qquad G_q = \mathbb{E}\big[R_q(K'+1) - R_q(K')\big],$$

where $K'$ counts the right answers among the other $n-1$ agents.

*Why:* the replacement changes the chance of one extra right answer by $u_q - p_q$, and $G_q$ is what one extra right answer is worth.

On hard questions ($p_q < 0.1$) $G_q$ is about 0.01: the panel does not listen. $G_q$ is largest on medium questions, where a replacement must beat the model itself to help.

In simulation, noise pays only if $\tau$ is higher than the fitted value. Hence the report's advice: improve discernment first, diversity second.

## 5. Weak points

1. **$\tau$ is a label, not an explanation.** It uses the right answer as an input, so it measures leftover accuracy without saying where it comes from. It also absorbs errors in $\pi_q$: it fell from 0.70 to 0.60 as the estimate went from 10 to 40 samples.
2. **Arguments are invisible.** The model sees labels only, so strong and weak arguments count the same.
3. **All agents are identical.** One persistence and one conformity value for everybody.
4. **The validation is weaker than it looks.** The report predicts 19 runs with a mean error of 0.9 points. Those runs barely differ: always guessing their average (0.419) gives an error of about 0.97 points. This is our check, using the accuracies in Tables 12-14 and assuming those are the 19 runs. That average is computed from the same runs, so it is a slightly generous baseline.
5. **It describes one protocol.** All values come from one debate prompt, one model and four agents.
