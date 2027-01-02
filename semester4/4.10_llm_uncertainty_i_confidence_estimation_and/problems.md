# Problems — Week 4.10

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=4.10`.

**Core (0.5 h, the time in the README): the closed-book derivation is P2(a)–(b); add P1.** Everything else is optional and worth doing when the cards bring the week back.

---

## Section A — this week

### P1. Strings and meanings (completion) — core

A model answers with five strings of probability 0.30, 0.20, 0.10 (meaning 1) and 0.25, 0.15 (meaning 2).

(a) Complete: the pushforward is $(\underline{\quad}, \underline{\quad})$, so $H(C) = \underline{\quad}$; $H(S) = \underline{\quad}$; hence $H(S \mid C) = \underline{\quad}$.
(b) Complete: ten samples give 8 answers with meaning 1 and 2 with meaning 2. The plug-in estimate is $\underline{\quad}$, and with the Miller–Madow correction $\underline{\quad}$.
(c) The expected plug-in value is below $H(C)$. By about how much at $M = 10$, and by at most how much?

### P2. Pushforward and bias (goal and hint) — core

(a) Show that $H(\kappa(S)) = H(S) - H(S \mid \kappa(S))$ for a fixed map $\kappa$, and say when equality $H(\kappa(S)) = H(S)$ holds.
(b) Show that the plug-in entropy of $M$ independent samples satisfies $\mathbb E\hat H - H = -\mathbb E\,\mathrm{KL}(\hat p\,\|\,P)$, and obtain the leading term $-(K - 1)/2M$.
(c) Show that the bias is never below $-\log\big(1 + (K - 1)/M\big)$.

*Hint.* (a) Factor $p(s)$ into the probability of its cluster and the conditional probability. (b) $\mathbb E\hat p_c = P_c$ lets you write $H$ as an expectation over $\hat p$. (c) Jensen, twice.

### P3. Ten samples of an ignorant model (bare)

A model has no idea and distributes its answers evenly over 40 meanings.

(a) Compute $H(C)$, the largest possible plug-in estimate from ten samples, and the expected number of different meanings seen.
(b) With what probability are all ten meanings different? Give the Miller–Madow value in that case.
(c) Another model has four meanings of comparable probability. How many samples make the leading bias 0.05? Why does the same calculation mean nothing for a model with a softmax output?

### P4. An imperfect judge (bare)

(a) Derive $A' = \tfrac12 + (1 - \alpha - \beta)(A - \tfrac12)$ and state the assumption about the judge.
(b) Two scores have $A = 0.67$ and $0.60$; the judge has $\alpha = 0.10$, $\beta = 0.05$. What is measured?
(c) The judge tends to call long answers wrong. Which conclusion of (a) is lost?

### P5. The length baseline (bare)

Right answers have share $a = 0.7$. A lexical metric accepts an answer if it is right and short; a share $q = 0.5$ is short, independently of being right.

(a) Compute the AUROC of "long" for errors as defined by the metric. What is it for real errors?
(b) A score has $A = 0.80$ for real errors and ignores the form. What does the metric report?
(c) ROUGE-L F1 above 0.5 against a two-word reference: which lengths pass? The reference is replaced by a nine-word sentence in which the name takes two words, and a *wrong* answer uses the same sentence frame and shares no word of the name. What is its F1?

### P6. The blind spot, quantified (bare)

(a) State the assumption under which misconceptions have expected AUROC $\tfrac12$ against known facts, and prove it.
(b) In the lab 35.5 % of the errors are misconceptions. What is the ceiling of Result 3?
(c) In the lab semantic entropy has AUROC 0.666 for all errors and 0.798 for the errors that are not misconceptions. Infer its AUROC for misconceptions against all right answers. Why is it below one half?

---

## Section C — cumulative (unlabelled)

### C1.

Two networks give a question the probabilities $(0.9, 0.1)$ and $(0.1, 0.9)$ over two meanings; for another question both give $(0.95, 0.05)$, and the first meaning is false. Compute total entropy, its mean over the members and the difference, for both questions. Which question is the dangerous one?

### C2.

A wrong answer costs 1, a right one 0, and abstaining costs 0.2. A model states a confidence of 0.95 for every answer and is right in 59.8 % of the cases. What does the optimal rule do if it believes the statement, what does that cost per question, and what would have been better?

### C3.

A pixel is averaged over ten frames. The noise per frame is 2 %, and the pixel's response is off by a fixed amount with standard uncertainty 1 %. What uncertainty does the scatter of the frames suggest for the average, and what is it really? State the analogue in this week's subject.
