# Problem zero — Week 1.14

Thirty minutes, before you read the notes.

1. The posterior of offset and gain of the calibration line of Week 1.9 is a bivariate normal with standard deviations 35.1 DN and 0.332 and correlation $-0.91$. You are only allowed to describe it as a product of two independent normal densities. Which two widths would you choose? Give two defensible answers that differ by more than a factor of two, and say what each one gets right.
2. You can evaluate the joint density $p(y, \theta)$ at any $\theta$, but not the evidence $p(y)$. You have a trial density $q(\theta)$ that you can sample from and evaluate. Propose a number, computable from these, that is largest when $q$ is the posterior.
3. Sketch the posterior density of a between-session standard deviation $\tau \ge 0$ estimated from eight sessions. Now approximate it by a normal density centred at its peak, with the curvature of the log density at the peak. Name two features this gets wrong. Would $\log\tau$ be a better variable, and is "the peak" the same point in both variables?
4. In the hierarchical model $\theta_j \sim \mathcal N(\mu, \tau^2)$, $y_j \sim \mathcal N(\theta_j, s_j^2)$, an optimiser is asked for the most probable joint values of $(\mu, \tau, \theta_1, \dots, \theta_8)$. Set all $\theta_j = \mu$ and let $\tau \to 0$. What happens to the joint density, and what does the optimiser return?
5. You need the derivative with respect to $m$ of $\mathbb E[g(\theta)]$, $\theta \sim \mathcal N(m, s^2)$, and you can only draw samples. Write down two different estimators. Which one needs the derivative of $g$?

Write your attempt at the top of `attempt.md`. Then read the notes.
