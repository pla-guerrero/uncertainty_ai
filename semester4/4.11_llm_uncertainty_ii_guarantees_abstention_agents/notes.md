# Week 4.11 — LLM uncertainty II: guarantees, abstention, agents

Notation: [NOTATION.md](../../NOTATION.md), and that of Weeks 2.11 and 2.13: scores $S_1, \dots, S_{n+1}$, $S_{(k)}$ the $k$-th smallest of the first $n$, $k = \lceil (n+1)(1-\alpha) \rceil$; $L_i(\lambda)$ the loss of case $i$ at setting $\lambda$, bounded by $B$. Cross-checks are in section 13. Answers to the *Why?* prompts are in `solutions/problems_solutions.md`, section W.

Additional symbols: $X_i$ a prompt, $c_{i1}, \dots, c_{im_i}$ the claims of the model's output, $v_{ij}$ the **confidence** a verifier gives to claim $j$ (large if supported), $a_{ij} \in \{0, 1\}$ its **annotation** (1 = correct under a stated annotation rule), $t_{ij}$ its truth; $F_\lambda$ the claims kept at setting $\lambda$; $\eta$ the probability that an annotator overlooks a false claim; $\varphi$ the share of prompts answered; $T$ the number of steps of an agent; $E_t$ the event that step $t$ is wrong, $p_t = P(E_t)$; $Z$ the difficulty of a task.

## 1. The problem

Confidence scores for a language model, the subject of "LLM uncertainty I: confidence estimation and its evaluation", rank outputs. They do not say how often an accepted output is wrong. This week turns scores into statements with error rates: for the claims of an answer, for the decision to answer at all, and for a sequence of actions. The mathematics is that of Semester 2. What is new is the question *of what* the rate is a rate, and that is where most of the mistakes are made.

The numbers marked "lab" come from a simulation: outputs are sets of claims drawn from a stated stochastic model with known truth, and the verifier is a small network trained on synthetic sentences. No language model was run.

## 2. Result 1: conformal factuality

The filter keeps $F_\lambda = \{j : v_j > \lambda\}$. Raising $\lambda$ deletes claims, so $F_{\lambda'} \subseteq F_\lambda$ for $\lambda' \ge \lambda$.

**The nested sets.** Let a *world* $y$ assign correct or not correct to every claim, and let $Y_i$ be the world that the annotations of prompt $i$ describe. To a shortened answer belongs the set of worlds in which everything it says is correct:

$$C_\lambda(X) = \{y : \text{every claim in } F_\lambda \text{ is correct in } y\}, \qquad C_\lambda \subseteq C_{\lambda'} \text{ for } \lambda \le \lambda' .$$

Saying less excludes fewer worlds. The output is a prediction set for the world, in the sense of Week 2.11, and "no kept claim is annotated false" is the event $Y \in C_\lambda(X)$.

**Assumptions.** **F1** The $n + 1$ units (prompt, output, confidences, annotations) are exchangeable: one prompt source, one model version, one sampling rule, one annotation rule. Claims within a unit may depend on each other in any way. **F2** The program that splits outputs into claims and the verifier were fixed without these units. **F3** The family $C_\lambda$ is nested as above, and the empty answer ($\lambda = +\infty$) counts as correct.

**Claim.** Let $S_i = \inf\{\lambda : Y_i \in C_\lambda(X_i)\} = \max\{v_{ij} : a_{ij} = 0\}$ ($-\infty$ if no claim is annotated false), and $\hat\lambda = S_{(k)}$, or $+\infty$ if $k > n$. Then

$$P\big(\text{no claim in } F_{\hat\lambda}(X_{n+1}) \text{ is annotated false}\big) \ge 1 - \alpha .$$

*Derivation.* *Step 1: one number per unit.* By nestedness the settings $\lambda$ with $Y_i \in C_\lambda(X_i)$ form a half-line to the right. A claim annotated false is kept exactly if $v_{ij} > \lambda$, so none is kept if and only if $\lambda \ge \max\{v_{ij} : a_{ij} = 0\} = S_i$. The half-line is closed: $Y_i \in C_\lambda(X_i) \iff S_i \le \lambda$.

*Step 2: exchangeable scores.* By F2, $S_i$ is the same fixed function of unit $i$ for every $i$. By F1, $S_1, \dots, S_{n+1}$ are exchangeable.

*Step 3: the quantile lemma.* If $k > n$ nothing is kept and the event is certain (F3). Otherwise step 1 at $\lambda = \hat\lambda$, which depends on the first $n$ units only, and Result 1 of Week 2.11 give $P(Y_{n+1} \in C_{\hat\lambda}(X_{n+1})) = P(S_{n+1} \le S_{(k)}) \ge k/(n+1) \ge 1 - \alpha$. $\qquad\blacksquare$

*The same through risk control.* $L_i(\lambda) = \mathbf 1\{S_i > \lambda\}$ is non-increasing, right-continuous, bounded by $B = 1$ and zero at $\lambda = +\infty$: conditions C2 to C5 of Week 2.13. The rule $\big(\sum_i L_i(\lambda) + 1\big)/(n+1) \le \alpha$ returns $S_{(k)}$.

- **Tightness.** If the finite scores have no ties, the probability is at most $k/(n+1) + P(S_{(k)} = -\infty)$. The last term matters only if the unfiltered model is already nearly good enough.
- **Any nested back-off works.** A claim may be replaced by a weaker one that it implies ("sown in March" by "sown in spring") and later by nothing. This is the algorithm of Mohri and Hashimoto: the output becomes progressively less specific. F3 must hold: the annotation of the weaker claim must not be stricter than that of the stronger one.
- **The unit is the prompt.** With claims as units, a prompt with eight claims would count eight times, and the claims of one prompt are not exchangeable with those of the next.

## 3. What is guaranteed, and what is not

| The guarantee is | It is not |
|---|---|
| an average over prompts drawn like the calibration prompts | a statement about this prompt or this topic. Lab: 0.10 overall is 0.06 for the common topic and 0.24 for the rare one |
| an average over calibration sets | the rate of the calibration set in use, which for independent units is a Beta variable (Week 2.11): with $n = 500$ between 0.877 and 0.921 in 90 % of cases |
| relative to the **annotation rule** | truth. If "correct" meant "supported by the archive", the guarantee is about the archive (section 4) |
| a statement about what is said | a statement about what was deleted. "The crop is maize" can be correct and misleading once "on half of the plot" is gone |
| satisfied by an empty answer | a promise of usefulness. Lab: pure noise as verifier is valid, with 45 % empty answers and 14 % of the true claims kept, against 1 % and 83 % for the trained verifier |

**The reader's rate.** A share $e$ of answers is empty and counts as correct. Hence $P(\text{false claim} \mid \text{not empty}) \le \alpha/(1 - e)$, and this can be far above $\alpha$: for the noise verifier it is 0.18 in the lab.

**Shifted prompts.** If the next unit comes from $\tilde P$ while the calibration units are independent draws from $P$, then for every value of $\hat\lambda$, $\tilde P(S > \hat\lambda) \le P(S > \hat\lambda) + d_\text{TV}(P_S, \tilde P_S)$, by the definition of the distance. Averaged over calibration sets, the error is at most $\alpha + d_\text{TV}(P_S, \tilde P_S)$. Two shifts from the lab, $\alpha = 0.10$, $n = 500$:

- *Mix.* 20 % of the calibration prompts and 70 % of the later ones are about the rare topic: error 0.19. The topic is known for each prompt and the errors *given the topic* are unchanged, so the weights of Week 2.12 (0.375 and 3.5) restore the guarantee (0.095), with an effective sample of 195 prompts. Separate calibration per topic does the same and holds within each topic.
- *Model update.* The same prompts, a new model version with more errors: 0.18. The ratio of the inputs is 1 everywhere. This is a concept shift (Week 3.7), and the repair is new annotations.

Cherian, Gibbs and Candès address two weaknesses: validity that varies with the topic, and scores that remove too many valid claims.

> **Why?** A provider states: "Our answers are 90 % factual, with a mathematical guarantee that holds for any model." Which two words have to change, and what has to be added?

## 4. Result 2: an imperfect annotator

Let the calibration use annotations $a$, while the interest is in the truth $t$.

**Assumptions.** F1 to F3, and **N1**: each false claim of the new unit would be overlooked ($a = 1$ although $t = 0$) with probability at most $\eta < 1$ *given* the confidences and truths of all claims of the unit and the calibration data. Lapses on different claims may be dependent, and true claims may be flagged by mistake.

**Claim.** $P\big(F_{\hat\lambda} \text{ contains a false claim}\big) \le \dfrac{\alpha}{1 - \eta} .$

*Derivation.* Condition on everything named in N1. This fixes $\hat\lambda$, the kept claims and whether the event $G$ = "a false claim is kept" occurs. On $G$ choose one kept false claim. It is annotated false with probability at least $1 - \eta$, and then the event $A$ = "a claim annotated false is kept" occurs. So $P(A \mid \cdot) \ge (1 - \eta)\,\mathbf 1_G$. Taking expectations, $(1 - \eta)P(G) \le P(A) \le \alpha$ by Result 1. $\qquad\blacksquare$

- **The condition on the confidences is the whole content.** In the lab a tired annotator overlooks 30 % of the false claims at random: error 0.135 against a bound of 0.143. An annotator who first consults the archive, and stops if it agrees, overlooks only 13 %, yet the error is 0.149: of the false claims to which the verifier gives a probability above 0.9, he overlooks 92 %. N1 holds for him with $\eta$ close to 1 only, and the bound is empty.
- The error *by the annotator's own rule* is 0.10 in both cases. Calibration data cannot reveal what the annotation rule does not see. A subsample judged by an independent source can, as in Week 2.14, or with the prediction-powered estimate of Week 2.13.
- A language model used as annotator is a case for this section, not an exemption from it.

## 5. Rates in place of events, and generation until something fits

**How much is false.** An answer with twenty claims may tolerate one that is false. The loss $L(\lambda)$ = (false claims kept)/(claims emitted) is non-increasing, so risk control holds its mean at any $\alpha$. The more natural (false claims kept)/(claims *kept*) is not monotone: with a false claim at $v = 2$ and a true one at $v = 1$ it is $\tfrac12$ at $\lambda = 0$ and 1 at $\lambda = 1$. Then use learn-then-test, or the envelope $\sup_{\lambda' \ge \lambda}L(\lambda')$ (Week 2.13). In the lab, control of the first at 0.02 leaves the second at 0.030.

**Sampling until acceptable.** Draw outputs one after another and return the set of the first $\lambda$. The loss $\mathbf 1\{\text{no acceptable output among the first } \lambda\}$ is non-increasing in $\lambda$, and Result 3 of Week 2.13 chooses $\lambda$. Condition C5 deserves attention: if the model produces nothing acceptable within $\lambda_\text{max}$ samples for more than a share $\alpha$ of the prompts, no setting is good enough, and that has to be reported. Quach et al. calibrate a stopping rule for the sampling together with a rejection rule that removes poor candidates. With two rules there is no single direction of caution, and testing of settings (learn-then-test) replaces the monotone argument.

## 6. Result 3: selective generation

Now the whole answer is given if its confidence $g(X)$ is at least $\lambda$, and withheld otherwise. Let $W = 1$ if the answer would be wrong, and $\varphi = P(g \ge \lambda)$.

- **Joint target**, $P(\text{given and wrong}) \le \alpha$. The loss is monotone. Result 1 applies with $S_i = g(X_i)$ for wrong answers and $-\infty$ otherwise (and "given" meaning $g > \lambda$).
- **Selective target**, $R(\lambda) = P(W = 1 \mid g \ge \lambda) \le \alpha$. This is the selective risk of Week 3.7. It equals the joint error divided by $\varphi$, and it is not monotone in general.

**Assumptions.** **G1** The pairs $(g(X_i), W_i)$ are independent and identically distributed. **G2** A finite list of thresholds $\lambda_1, \lambda_2, \dots$ and its order were fixed without these data.

**Claim.** Let $M$ answers be given at $\lambda$ and $K$ of them be wrong. Then $p_\lambda = P(\mathrm{Bin}(M, \alpha) \le K)$ is a p-value for $H_\lambda: R(\lambda) > \alpha$. Testing $\lambda_1, \lambda_2, \dots$ at level $\delta$ until the first failure certifies only settings with $R(\lambda) \le \alpha$, with probability at least $1 - \delta$.

*Derivation.* Given which answers are given, hence given $M$, the indicators $W_i$ of the given answers are independent with success probability $R(\lambda)$, by G1: $K \mid M \sim \mathrm{Bin}(M, R)$. Let $G_\alpha$ and $G_R$ be the distribution functions of $\mathrm{Bin}(M, \alpha)$ and $\mathrm{Bin}(M, R)$. For $R > \alpha$ the second variable is stochastically larger, $G_R \le G_\alpha$, so $p_\lambda = G_\alpha(K) \ge G_R(K)$, and $P(G_R(K) \le u) \le u$ for any distribution function. Averaging over $M$ keeps the inequality. The rest is Result 4 of Week 2.13: the first unacceptable setting in the order is not random, and nothing unacceptable is certified unless it passes. $\qquad\blacksquare$

(Here "given which answers are given" means given the events $g(X_i) \ge \lambda$ at this one $\lambda$.) In the lab 47 % of the full answers contain a false claim. Calibrated on 2000 answers, the joint rule at 0.10 gives 40 % of them, of which 24 % are wrong; the selective rule at 0.15 gives about 30 %, of which 11 % are wrong on average over calibration sets.

- **Which confidence?** By Week 3.7 the ranking by $P(W = 1 \mid X)$ has the lowest selective risk at every $\varphi$. Validity holds for any $g$; the share answered depends on it.
- **A price in place of a quota.** If a wrong answer costs 1 and silence costs $c$, answer where $P(W = 1 \mid x) \le c$ (Week 1.12). This needs probabilities that are right, whereas the two rules above need only an order.
- **Filter or withhold?** At the same joint target the filter of section 2 leaves 99 % of the answers non-empty, since one weak claim costs a claim and not the answer.

## 7. Result 4: errors along a trajectory

An agent takes $T$ steps and succeeds if none is wrong; repair of a wrong step is not modelled. Let $h_t = P(E_t \mid E_1^c \cap \dots \cap E_{t-1}^c)$ be the **hazard**, and $h_t(z)$ the same given the difficulty $Z = z$.

**Claim.** (a) *Chain rule.* $P(\text{success}) = \prod_t(1 - h_t)$ for any dependence; under independence this is $\prod_t(1 - p_t)$. (b) *Fréchet bounds.* Given only the rates,

$$\max\Big(0,\ 1 - \sum_t p_t\Big) \le P(\text{success}) \le 1 - \max_t p_t,$$

and both bounds are attained. (c) *Positive dependence.* If every $h_t(z)$ is non-decreasing in one scalar difficulty $z$, then

$$P(\text{success}) \ge \prod_t\big(1 - \mathbb E[h_t(Z)]\big) .$$

*Derivation.* (a) $P(\bigcap_t E_t^c) = \prod_t P(E_t^c \mid E_1^c \cap \dots \cap E_{t-1}^c)$.

(b) $P(\bigcup_t E_t) \le \sum_t p_t$ is the union bound, and $P(\bigcup_t E_t) \ge P(E_s) = p_s$ for every $s$. *Attained:* let $U$ be uniform on $(0, 1)$. With $E_t = \{U < p_t\}$ the events are nested and the union has probability $\max_t p_t$. With $E_t = \{U \in I_t\}$ for adjacent intervals $I_t$ of length $p_t$, the union has probability $\sum_t p_t$ if this is at most 1; otherwise let the intervals overlap so that they cover $(0, 1)$, and success has probability 0.

(c) By (a) given $Z$, $P(\text{success}) = \mathbb E\big[\prod_t f_t(Z)\big]$ with $f_t = 1 - h_t(z) \ge 0$ non-increasing. For two non-increasing functions $f, g$ and an independent copy $Z'$ of $Z$, $(f(Z) - f(Z'))(g(Z) - g(Z')) \ge 0$, and its expectation is $2\,(\mathbb E[fg] - \mathbb E[f]\,\mathbb E[g])$. So $\mathbb E[fg] \ge \mathbb E[f]\,\mathbb E[g]$. Products of non-negative non-increasing functions are non-increasing; apply the inequality $T - 1$ times. $\qquad\blacksquare$

**Reading it.**

- $\mathbb E[h_t(Z)]$ is what a **step benchmark** measures: the agent is put into a correct context of a random task. Under (c) the product of benchmark accuracies is a *lower* bound. Lab, $T = 12$: 0.56 against an actual 0.65.
- The actual hazards fall along the trajectory (0.048 to 0.028 in the lab), because those still without error are the easy tasks. This is selection, not learning.
- Errors that **propagate** raise the marginal rates $p_t$ of later steps and do not change $P(\text{success})$, which was lost at the first error. The product of marginals is then too pessimistic (0.28).
- The direction is not a law. If steps exclude each other's errors, or $\mathbb E[h_t(Z)]$ is measured in short contexts and the hazard grows with the context, the product is too optimistic. From the rates alone nothing better than the Fréchet bounds follows, and the lower one is the union bound.
- Under independence, 90 % success over 20 steps needs an error of 0.53 % per step. This is why per-step accuracy is a poor summary of an agent.

> **Why?** An agent's steps were each tested on 1000 random tasks, with an error rate of 2 % at every step. A colleague concludes that a 20-step run succeeds with probability $0.98^{20} = 0.67$. What can be said, from the weakest to the strongest assumption?

## 8. Result 5: calibrating on trajectories

A monitor gives step $t$ a confidence $v_t$ before it is executed. Rule: execute while $v_t > \lambda$; at the first $v_t \le \lambda$ stop and ask. *Harm* means that a wrong step was executed.

**Assumptions.** **J1** $n + 1$ trajectories, recorded with the same agent, tools, task source and **without intervention**, are exchangeable as whole sequences of $(v_t, \mathbf 1_{E_t})$; lengths may differ. **J2** The monitor was fixed without them. **J3** In use, the trajectory up to the stop is the one that would have been seen without the rule.

**Claim.** Let $t_i^\ast$ be the first wrong step of trajectory $i$, $S_i = \min_{s \le t_i^\ast}v_{is}$ ($-\infty$ if there is none) and $\hat\lambda = S_{(k)}$. Then $P(\text{harm}) \le \alpha$.

*Derivation.* By J3 the executed steps are the initial stretch on which all confidences exceed $\lambda$. If any wrong step is executed, so is the first wrong one, and that happens if and only if $v_s > \lambda$ for all $s \le t^\ast$, that is $S > \lambda$. So the harmless settings are the half-line $\lambda \ge S$. By J1 and J2 the scores are exchangeable, and the quantile lemma gives $P(S_{n+1} > S_{(k)}) \le \alpha$; if $k > n$ nothing is executed. $\qquad\blacksquare$

**What it buys.** The alternative is a threshold $\lambda_t$ per step with $P(E_t, v_t > \lambda_t) \le \alpha/T$ and the union bound. It is valid too, and needs $n + 1 \ge T/\alpha$: 119 trajectories for $T = 12$, $\alpha = 0.1$, against 9. Calibration on trajectories takes the actual dependence between steps into account without modelling it. Lab, $n = 500$: 61 % of the runs reach the end, against 29 % with step-wise thresholds.

**What it costs.** One annotated trajectory is one observation, however many steps it has. And J3 is strict: if the agent *redoes* a flagged step until the monitor accepts it, the trajectories are new ones, and the harm in the lab rises from 0.10 to 0.15. Calibrate with the complete policy, retries included.

## 9. Result 6: where adaptive stopping calls for e-values

The maximum or minimum over a trajectory, calibrated as a whole, already accounts for all its looks. E-values are the tool when the number of looks is *not* part of what was calibrated: checks repeated until the evidence suffices, or the monitoring of a deployed system without an end date.

**Repeated checks of one claim.** **Assumption V1.** If the claim is false, each check passes with probability at most $\pi_0$ *given all earlier checks*. Fix $\pi_1 > \pi_0$ and let $M_s$ be the product over $s$ checks of $\pi_1/\pi_0$ for a pass and $(1 - \pi_1)/(1 - \pi_0)$ for a fail. **Claim.** For a false claim $P(\sup_s M_s \ge 1/\alpha) \le \alpha$: accepting at the first $s$ with $M_s \ge 1/\alpha$ is safe under any stopping rule.

*Derivation.* If the next check passes with probability $\pi \le \pi_0$, the expected factor is $\pi\,\frac{\pi_1}{\pi_0} + (1 - \pi)\frac{1 - \pi_1}{1 - \pi_0}$. It is increasing in $\pi$, since $\pi_1/\pi_0 > 1 > (1 - \pi_1)/(1 - \pi_0)$, and equals $\pi_1 + 1 - \pi_1 = 1$ at $\pi = \pi_0$. So $M_s$ is a test martingale in the sense of Week 1.4, and Ville's inequality applies. $\qquad\blacksquare$

With $\pi_0 = 0.3$, $\pi_1 = 0.7$ and at most 60 checks the lab accepts 3 % of the false claims, against 18 % if a binomial test at 5 % is repeated after every check. **V1 is the weak point.** If the verifier has a claim-specific bias, with pass probability 0.3 only on average over claims, the e-process accepts 26 %. A run of passes then shows that the verifier is consistently fooled. Repetition removes the verifier's noise and not its bias (Week 1.5). The remedy is to calibrate the outcome of the whole checking procedure on claims of known truth (section 2).

**Monitoring.** Audit answers of the deployed system one by one, $L_t = 1$ if harmful. If the rate given the past is at most $\alpha$, the factors $1 + \kappa(L_t - \alpha)$, $0 \le \kappa \le 1/\alpha$, have expectation at most 1, and the alarm at wealth 20 is false with probability at most 5 %, at whatever time. For $\alpha = 0.10$ and a true rate of 0.18 the best fixed bet, $\kappa = 0.89$, gains 0.0295 per audit on average: about 100 audits. The confidence sequence of Week 1.4 answers the same question with an interval.

## 10. Stated reasoning as evidence

A model that writes down reasons before its answer offers what looks like an explanation. It is **faithful** if the stated reasons are those that determine the answer. Nothing in the training to produce plausible text ensures this, and plausibility is not a test of it (Week 4.3). It is an empirical question about a model, a task and a kind of reason, and it is answered by intervention (Weeks 4.6 and 4.8). According to their abstracts:

- Turpin et al. added biasing features to the prompts, for example an ordering in which the answer is always "(A)". The answers followed the bias, and the written explanations systematically did not mention it.
- Lanham et al. intervened on the written reasoning itself, by inserting mistakes or paraphrasing it. How far the answer depended on the text varied greatly between tasks, and larger models were less faithful on most of the tasks studied.
- Chen et al. gave reasoning models hints and examined cases in which the hint was used. The use was revealed in at least 1 % of such cases for most combinations of setting and model, but often in fewer than 20 %. They conclude that monitoring the reasoning can find undesired behaviour and cannot rule it out.

**Measuring a reveal rate.** "The hint was used" is inferred from a changed answer, and answers also change by chance. Let a share $s$ of the prompts switch to the hinted answer, and a share $c < s$ would have switched anyway. **If** accidental switches happen at rate $c$ beside those caused by the hint and never mention it, the observed reveal rate among switchers is $r_\text{obs} = r\,(s - c)/s$, hence $r = r_\text{obs}/(1 - c/s)$. With $s = 0.30$, $c = 0.06$ and 12 of 60 switchers mentioning the hint, $r_\text{obs} = 0.20$ and $r = 0.25$, with a 95 % interval from 0.13 to 0.40 (Clopper–Pearson, with $c/s$ taken as known).

**What follows for this week.** Stated reasoning may be *used* as an input of a verifier: Results 1, 2, 3 and 5 hold for any fixed score, faithful or not. It may not be *read* as the reason that a guarantee holds, and a trajectory whose written plan looks sound is not thereby a trajectory without error.

**Further questions.** Kirchhof et al. argue that the division into aleatoric and epistemic uncertainty fits interactive agents poorly, and propose to study underspecified requests, questions back to the user, and uncertainty expressed in words. Oh et al. name challenges specific to agents, among them the choice of estimator, the dynamics of uncertainty over an interaction and the lack of fine-grained benchmarks. Zhang et al. survey uncertainty as a control signal: when to think longer, to call a tool, to ask.

## 11. Worked example

1. **Filter.** $n = 19$, $\alpha = 0.1$: $k = 18$. Ten calibration answers have no false claim; the other scores are $-2.1, -0.8, 0.3, 0.9, 1.4, 1.7, 2.2, 2.6, 3.5$. $\hat\lambda = 2.6$. An answer with confidences $4.1, 3.0, 1.2, -0.5$ keeps two claims.
2. **Shift.** Fifteen of the 19 were about the common topic (weight 0.375), four about the rare one (3.5). A new prompt on the rare topic has the mass $3.5/23.125 = 0.15 > \alpha$: $\hat\lambda = +\infty$, and nothing may be said. Four relevant examples do not support a 90 % statement.
3. **Selective.** 150 answers given, 14 wrong: $P(\mathrm{Bin}(150, 0.15) \le 14) = 0.028$, certified at $\delta = 0.1$. With 150 given, up to 16 wrong are allowed.
4. **Trajectory.** $T = 20$, $p = 0.05$ at each step: 0.358 under independence, between 0 and 0.95 without assumptions. If the accuracy of a task is a $\mathrm{Beta}(3.8, 0.2)$ variable (mean 0.95) and steps are independent given it, success has probability $\mathbb E[q^{20}] = 0.68$.
5. **Checks.** With $\pi_0 = 0.3$, $\pi_1 = 0.7$ a pass multiplies by $7/3$ and a fail by $3/7$. Wealth 20 needs four more passes than fails.

## 12. What breaks, and common misconceptions

| Assumption | If it fails |
|---|---|
| F1, one source of prompts, one model version | Error up to $\alpha + d_\text{TV}$; 0.19 and 0.18 in the lab |
| F2, verifier fixed beforehand | A verifier tuned on the calibration answers makes their scores too small |
| F3, nested and annotated consistently | $S_i$ is not the edge of a half-line; the event and the score separate |
| N1, lapses not tied to the confidence | 0.149 with 13 % overlooked; no usable bound |
| G2, thresholds fixed beforehand | The search is not paid for (Week 2.13) |
| J3, no reaction to the monitor | 0.15 in place of 0.10 with retries |
| V1, checks that fail independently | 26 % in place of 5 % |

1. *"90 % of the claims are correct."* At least 90 % of the **answers** contain no claim annotated false. The share of false claims is another quantity (section 5).
2. *"The guarantee needs a good verifier."* Validity does not. Usefulness does.
3. *"Ten checks by the same model are ten pieces of evidence."* They are one piece of evidence about the claim and ten about the verifier.
4. *"Steps are 95 % accurate, so the agent is."* See worked example 4.
5. *"The reasoning mentions no doubt, so there was none."* What is mentioned and what had influence are different questions.

## 13. Summary and cross-checks

| Result | Statement | Needs |
|---|---|---|
| Conformal factuality | $\hat\lambda = S_{(k)}$, $S_i = \max\{v_{ij}: a_{ij} = 0\}$: no kept claim annotated false with probability $\ge 1 - \alpha$ | F1–F3 |
| Annotator | error against the truth $\le \alpha/(1 - \eta)$ | N1 |
| Selective generation | $P(\mathrm{Bin}(M, \alpha) \le K)$, fixed sequence | G1, G2 |
| Compounding | $\prod(1 - h_t)$; Fréchet $[\,(1 - \sum p_t)_+,\ 1 - \max p_t\,]$; common difficulty: $\ge \prod(1 - \mathbb E h_t(Z))$ | nothing; rates only; monotone $h_t(z)$ |
| Trajectories | $S_i = \min_{s \le t^\ast}v_s$: harm $\le \alpha$ with $n + 1 \ge 1/\alpha$ | J1–J3 |
| Repeated checks | accept at $M_s \ge 1/\alpha$ | V1 |

- Conformal factuality: Mohri & Hashimoto (arXiv:2402.10978). Topic-dependent validity and better scores: Cherian, Gibbs & Candès (arXiv:2406.09714). Generation until acceptable: Quach et al. (arXiv:2306.10193). Risk control, learn-then-test, weights, e-values: the sources of Weeks 2.13, 2.12 and 1.4.
- Agents: Kirchhof et al. (arXiv:2505.22655); Oh et al. (arXiv:2602.05073); Zhang et al. (arXiv:2601.15690). Stated reasoning: Turpin et al. (arXiv:2305.04388); Lanham et al. (arXiv:2307.13702); Chen et al. (arXiv:2505.05410). For these, for Mohri & Hashimoto, Quach et al. and Cherian et al. the notes rely on the abstracts only.
- Results 2 and 5 are short consequences of the quantile lemma and are derived here; no source is claimed for them in this form.
- Numbers of this week: `tests/test_solutions.py` (analytic) and `tests/test_lab.py` (simulated) in this folder.
