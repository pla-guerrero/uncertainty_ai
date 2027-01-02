# Problem zero — Week 3.3

Thirty minutes, before you read the notes.

A network with one hidden layer of 20 tanh units, $f(x) = \sum_j v_j\tanh(a_jx + b_j) + c$, is fitted to 40 points. The inputs lie in two clusters, $[-2, -0.7]$ and $[0.7, 2]$, with nothing in between. The noise is known. Every weight has a normal prior.

1. Write down the posterior of the 61 weights up to its normalising constant. Given one weight vector, how many others give exactly the same function $f$? What does that number say about sampling the weight posterior, and does it matter for predictions?
2. A Gaussian with a diagonal covariance is fitted to the posterior by minimising $\mathrm{KL}(q\,\|\,\text{posterior})$. Every weight's standard deviation comes out roughly ten times smaller than the true one. Is the uncertainty of $f(x)$ therefore too small at the data? Between the clusters? (Think of offset and gain of the calibration line of Week 1.9, and of the signal at the centre of the levels.)
3. To minimise that divergence by gradient descent you need the gradient of an expectation over $q$ with respect to the mean and the width of $q$. You can afford one sample of the weights per step. Propose an estimator. Which part of the objective needs no sampling at all?
4. A colleague trains with dropout ($p = 0.1$) and keeps it switched on at test time: 100 forward passes give a spread, which he reports as the uncertainty of the network. He then collects ten times more data and retrains. What happens to the spread? What should happen to a posterior?
5. Someone samples the weights with noisy gradient steps and finds that a "colder" distribution, $p(\theta \mid \mathcal D)^{1/T}$ with $T < 1$, gives a better test log-likelihood than $T = 1$. If the prior and the likelihood described the data correctly and the sampler worked, could that happen? What are the possible explanations?

Write your attempt at the top of `attempt.md`. Then read the notes.
