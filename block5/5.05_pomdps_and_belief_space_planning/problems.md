# Problems — Week 5.5

Closed-book, into `attempt.md`. Commit, then `make reveal WEEK=5.5`.

**Core (1 h, the time in the README): P2, which is the closed-book derivation (40 min), and P1 (20 min).** Everything else is optional: P3 to P6 take about 15 minutes each, the cumulative section 20 minutes.

Plot problem unless told otherwise: leave costs 30 if the plot is stressed, treat costs 10 if it is healthy, a look costs 1 and is right with probability 0.8, hovering for one step costs 0.5 and shows nothing. $b = P(\text{stressed})$, $\gamma = 1$. All values are invented.

---

## Section A — this week

### P1. A better sensor (completion)

The look is now right with probability **0.9**. At most one look or hover, then decide.

(a) At $b = 0.25$ the reading "stressed" has probability $\underline{\quad}$ and leads to $b = \underline{\quad}$; "healthy" has probability $\underline{\quad}$ and leads to $b = \underline{\quad}$.
(b) The vector of "look, then follow the reading" is $(\alpha(\text{healthy}), \alpha(\text{stressed})) = (\underline{\quad}, \underline{\quad})$.
(c) Looking is optimal for $\underline{\quad} < b < \underline{\quad}$, and $V_1(0.25) = \underline{\quad}$.
(d) QMDP's value at $b = 0.25$ is $\underline{\quad}$, its action is $\underline{\quad}$, and the return it obtains is $\underline{\quad}$. Which of these changed when the sensor improved from 0.8 to 0.9?

### P2. The derivation (goal and hint)

(a) From the Markov assumptions, derive the belief update, and say where it is used that actions are chosen from the history.
(b) Show by induction that with finite $\mathcal S$, $\mathcal A$, $\mathcal O$ the finite-horizon value function is $V_n(b) = \max_{\alpha \in \Gamma_n}\alpha \cdot b$ with finite $\Gamma_n$. Give the vectors of stage $n$ in terms of those of stage $n - 1$.
(c) State in one sentence what an alpha-vector is.

*Hint.* In (b), multiply $V_{n-1}(\tau(b, a, o))$ by $P(o \mid b, a)$ before doing anything else.

### P3. Zero value (bare)

(a) Prove that the gross value of an observation is non-negative, and give the condition for zero.
(b) For the 0.8 sensor and a final decision after one look, find the range of $b$ in which the gross value is positive. Compare with the range $3/26 < b < 1/2$ in which looking is optimal.

### P4. QMDP without the hover action (bare)

(a) Prove $V_n(b) \le \max_a\sum_s b(s)Q_n^\text{MDP}(s, a)$.
(b) Hovering is no longer possible. QMDP at $b = 0.25$ may take up to one look. What does it do and what does it obtain?
(c) The same with up to two looks. Compute its return and compare with the optimal value, $-4$.

### P5. Two looks (bare)

Another crop: both errors cost 10, the prior is $b = 0.1$, and the look is right with probability 0.8.

(a) Show that one look has gross value 0.
(b) Compute the gross value of two looks.
(c) Each look has price $p$. Describe the best plan that uses up to two looks, and find the largest $p$ for which it beats deciding at once.

### P6. One state per node (bare)

A tree search for the descend problem of the lab keeps, in every observation node, only the state that created it. The plot's state does not change; the right final decision costs 0, holding costs 1, descending costs 3.

(a) To which values of "hold" and "down" at the root does the search tend, and why do they not depend on the noise levels?
(b) What does the vehicle do over an episode with at most twelve looks?
(c) Which step of POMCPOW prevents this?

---

## Section C — cumulative (unlabelled)

### C1.

Healthy and stressed plots differ by 0.5 in $F$. A look at 10 m has independent noise of 0.25, and all looks of the flight share a calibration error of standard deviation 0.2. The planner knows only the independent noise. After three looks at 10 m, what is $D$, the squared separation of the two hypotheses in units of the standard deviation of the mean reading: (a) according to the planner, (b) in truth, (c) in truth after infinitely many looks? What is the probability of a wrong classification at the midpoint in each case?

### C2.

For the plot problem, compute the expected value of perfect information at $b = 0.25$. Express QMDP's rating of "look" by it.

### C3.

In the lab, 80 flights of 25 plots gave a 95 % half-width for the mean return of 0.80 with plots as units and 1.54 with flights as units. Estimate the correlation of the returns of two plots of the same flight, and the number of independent plots to which the 2000 plots are equivalent.
