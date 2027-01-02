# Solutions — Week 4.11

Mark your committed attempt against `rubric.md` first. Numbers are reproduced by `tests/test_solutions.py`.

---

## W. The *Why?* prompts

**Section 3.** *Factual* and *any model*. The guarantee concerns answers "without a claim that our annotators would mark as false", and it is not 90 % of the content that is right but 90 % of the answers that are free of such claims. It does hold for any model, but for one model at a time: the one whose outputs were annotated, with its sampling rule, its verifier and its archive. To be added: on average over prompts like those of the calibration sample (with their source and date), so not for a given topic; how claims were annotated and how often annotators overlook an error; and what the filter removes, that is the share of empty answers, the share of true claims deleted, and the error among answers that are not empty.

**Section 7.** *Weakest:* from the rates alone, success is between $1 - 20 \times 0.02 = 0.60$ and $0.98$, if 2 % is the actual marginal error rate of each step *in a run*. *Benchmark as benchmark:* 2 % was measured in correct contexts of random tasks, $\mathbb E[h_t(Z)] = 0.02$. If all hazards increase with one common difficulty, $0.67$ is a lower bound for the success rate, and the run does better than the colleague says. *Strongest:* if in addition all tasks are equally difficult, 0.67 is the value. The conditions can fail: contexts in a real run are longer than in the test, and if the hazard grows with their length, 2 % is not the rate that applies. Besides, each 2 % from 1000 tasks has a standard error of 0.44 %, which gives the product of 20 separately measured factors one of about 0.013. A sample of whole runs answers the question directly.

---

## P1

(a) $k = \lceil 30 \times 0.9 \rceil = 27$; the third-largest score, $\hat\lambda = 1.9$.

(b) $5.0$ and $2.2$. The claim at 1.9 is not strictly above the threshold.

(c) Empty answers contain no false claim, so $P(\text{false} \mid \text{not empty}) \le 0.10/0.88 = 0.114$.

(d) $(n + 1) \times 0.02 \ge 1$: $n = 49$.

## P2

(a) Result 1 of the notes. Let $C_\lambda(X)$ be the set of worlds in which all claims of $F_\lambda = \{j : v_j > \lambda\}$ are correct, and $Y$ the world described by the annotations. Assume: units exchangeable; splitter and verifier fixed without them; the empty answer correct. For $\lambda \le \lambda'$, $F_{\lambda'} \subseteq F_\lambda$, so $C_\lambda \subseteq C_{\lambda'}$. $Y \in C_\lambda(X)$ means that no $j$ with $a_j = 0$ has $v_j > \lambda$, that is $\lambda \ge S = \max\{v_j : a_j = 0\}$. The $S_i$ are one fixed function applied to exchangeable units, hence exchangeable. If $k \le n$, the quantile lemma gives $P(S_{n+1} \le S_{(k)}) \ge k/(n+1) \ge 1 - \alpha$; if $k > n$, nothing is kept. $\qquad\blacksquare$

(b) *Nestedness*: the event becomes $S \le \lambda$, a half-line. *Fixed verifier*: $S_i$ is the same function for all $i$, including the new one. *Exchangeability*: in the quantile lemma. *Annotation rule*: in the definition of $Y$, hence of $S$. (i) The truth is covered as far as the annotation rule finds it. (ii) The probability is over prompts and calibration sets; this prompt has no probability of its own in the statement. (iii) Next year's prompts are exchangeable with the calibration prompts only if neither the questions, the model, the archive nor the rule has changed.

(c) $L_i(\lambda) = \mathbf 1\{S_i > \lambda\}$. C2: non-increasing. C3: right-continuous, since the indicator is 0 at $\lambda = S_i$; take the closed set of settings $[-\infty, +\infty]$. C4: $B = 1$. C5: $L_i(+\infty) = 0 \le \alpha$. The rule asks for the smallest $\lambda$ with $\#\{S_i > \lambda\} + 1 \le \alpha(n + 1)$, that is $\#\{S_i \le \lambda\} \ge (n + 1)(1 - \alpha)$: $S_{(k)}$.

(d) A false claim at $v = 2$ and a true one at $v = 1$. At $\lambda = 0$ one of two kept claims is false, $\tfrac12$; at $\lambda = 1$ the only one left is false, 1.

## P3

(a) Result 2 of the notes. Given the confidences and truths of the new answer and the calibration data, $\hat\lambda$ and the kept claims are fixed. If a false claim is kept, it is annotated false with probability at least $1 - \eta$, and then a claim annotated false is kept. So $(1 - \eta)P(G) \le P(A) \le \alpha$. $\eta$ must bound the probability of overlooking a claim *given its confidence* (and everything else listed), not on average over claims.

(b) $0.05/0.75 = 0.067$. For 0.05: $\alpha = 0.05 \times 0.75 = 0.0375$.

(c) The bound is unchanged: in the derivation a false alarm can only add to the event $A$. The scores $S_i$ become larger, so the threshold rises and more true claims are deleted.

(d) N1. An annotator who sees a high confidence will tend to accept, and lapses then concentrate on the false claims that the filter keeps. Annotation must be blind to the confidence.

## P4

(a) $0.98^{20} = 0.668$. Range: $1 - 20 \times 0.02 = 0.60$ to $0.98$. With $U$ uniform on $(0, 1)$: all steps wrong together if $U < 0.02$ gives 0.98; step $t$ wrong if $U$ lies in the $t$-th of 20 adjacent intervals of length 0.02 gives 0.60.

(b) $0.8 \times 0.005 + 0.2 \times 0.08 = 0.02$. Success: $0.8 \times 0.995^{20} + 0.2 \times 0.92^{20} = 0.8 \times 0.905 + 0.2 \times 0.189 = 0.761$.

(c) $h_{20} = \dfrac{0.8 \times 0.995^{19} \times 0.005 + 0.2 \times 0.92^{19} \times 0.08}{0.8 \times 0.995^{19} + 0.2 \times 0.92^{19}} = 0.0090$. Runs still free of errors after 19 steps are mostly of the easy kind. No step has become easier.

(d) If the 2 % was measured in correct contexts of random tasks, for each step of the run, and the hazards of all steps are non-decreasing in one common difficulty (notes, section 7c).

## P5

(a) A: $\min(3.0, 1.2, 2.5) = 1.2$. B: $0.7$. C: $-\infty$. D: $\min(2.0, 2.8) = 2.0$; what follows the first wrong step does not matter. Harm at $\lambda = 1.0$ in A and D. (B stops at step 1, C at step 1 although nothing is wrong, since $1.0$ is not above $1.0$.)

(b) $n + 1 \ge 20$: 19. Step-wise $n + 1 \ge 25/0.05 = 500$: 499.

(c) Stop: $0.1 \times 0.3 = 0.030$. Redone: $0.03/(0.03 + 0.9 \times 0.9) = 0.03/0.84 = 0.036$ for this one step. In addition the run goes on, and the later steps add their own chances of harm.

(d) J3: in use, the trajectory up to the stop is the one that would have been seen without the rule. A redone step is not in the calibration record.

## P6

(a) For pass probability $\pi$ given the past, the expected factor is $\frac73\pi + \frac37(1 - \pi) = \frac37 + \frac{40}{21}\pi$, increasing in $\pi$ and equal to 1 at $\pi = 0.3$. For $\pi \le 0.3$ the product is a non-negative supermartingale started at 1, and Ville's inequality bounds $P(\sup_s M_s \ge 20)$ by $1/20$. Seven passes and two fails: $(7/3)^5 = 69 \ge 20$, accepted. Six and three: $(7/3)^3 = 12.7$, not yet.

(b) $(0.6 + 5)/(2 + 5) = 0.80$. V1: the pass probability given the past exceeds 0.3, although it is 0.3 for a first check. The factors are then expected to grow.

(c) $r_\text{obs} = 0.20$; a share $0.06/0.30 = 0.2$ of the switchers is accidental; $r = 0.20/0.8 = 0.25$. Assumptions: the accidental switches occur at the same rate beside those caused by the hint; they do not mention the hint. The interval is wide: 0.13 to 0.40.

---

## C1

The rate of the calibrated filter scatters around 0.10 as a Beta variable, and the audit adds binomial scatter: standard deviation $\sqrt{0.09\,(1/200 + 1/502)} = 0.025$. The observed 0.15 is 2.0 of these above 0.10. The beta-binomial probability of 30 or more is 0.036, against 0.016 from the binomial test, which treats the rate of this filter as exactly 0.10. It is weak evidence of a shift. It is not evidence that the guarantee was broken, which allows single calibrations above 0.10. What can be done with either reading: audit more, with a confidence sequence if one wants to look repeatedly.

## C2

$\sqrt{0.8^2 + 1.2^2/9} = \sqrt{0.64 + 0.16} = 0.89$; the limit is 0.8. A user who assumes independent evidence states $1.2/3 = 0.4$, less than half. It is the fixed pattern of Week 1.5: nine frames reduce the read noise and not the non-uniformity of the response.

## C3

Answer if $P(\text{wrong} \mid x) \le 0.2$ (Chow). The threshold acts on the probability of each prompt, and the error among answers is then an average of values up to 0.2, which depends on how the prompts are distributed: close to 0 in an easy stream, near 0.2 in a hard one. A guarantee at 0.10 fixes that average, joint or selective, and lets the threshold follow from the stream: in an easy stream it can admit prompts with a probability far above 0.2, because the average stays low, and in a hard one it can refuse prompts well below 0.2. Implementing the cost rule needs calibrated probabilities (Week 2.8), for which the guarantee is no substitute; conversely the cost rule promises no error rate.
