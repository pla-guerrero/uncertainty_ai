# Hints — Week 3.13

## P1
1. Average the probabilities first, then take the entropy; the second term is the average of the entropies.
2. The averaged probabilities are 0.50, 0.50 and 0.97.
3. Pixel b, label 1: the weights are proportional to 0.9 and 0.1. By symmetry the label 0 gives the same entropy.

## P2
1. $H[\theta] - \mathbb E_yH[\theta \mid y] = \mathbb E_{y,\theta}\ln\big[p(\theta \mid y)/p(\theta)\big]$.
2. Bayes: $p(\theta \mid y)/p(\theta) = p(y \mid \theta)/p(y)$.
3. The entropy of a normal distribution is $\tfrac12\ln(2\pi e\,\text{variance})$.

## P3
1. Put $f = \mu + su$ and integrate over $u < z$.
2. $\int_{-\infty}^z u\,\phi(u)\,du = -\phi(z)$.
3. $z_A = -2$, $z_B = -0.8$.

## P4
1. $\lambda^2 = 1/0.636^2$; $n$ frames multiply it by $n$.
2. $d_s = n\lambda^2/(1 + n\lambda^2)$; $\ln 2$ is the step in $\ln n$.
3. Posterior variance over prior variance is $e^{-2\,\mathrm{EIG}}$. For (d): what do the two images share when $F$ is fixed?

## P5
1. The half-width is 1.645 times the standard deviation of the chosen group.
2. Noisy group covered with $P(\lvert Z\rvert < 0.1645)$ if calibrated on the quiet one.
3. $r/\sigma(x)$ has a distribution that does not depend on $x$.

## P6
1. Jensen for the logarithm of an unbiased estimate.
2. In the linear-Gaussian case with one component $e^{2\,\mathrm{EIG}} - 1 = \lambda^2$.
3. Which of the two numbers controls the bias, and which the error bar?

## C1
1. Week 1.12: when is the expected value of sample information zero?
2. No outcome changes the action.
3. Which later decision does the depth enter?

## C2
1. $\lvert X^\top X\rvert = n\,S_{xx}$.
2. $S_{xx} = 4500$ and $8100$.
3. Week 1.9, section 7: what can two levels not reveal?

## C3
1. The expected minimum of ten standard normal draws is $-1.54$.
2. Back from the logarithm: $1 - e^{-0.154}$.
3. Week 1.4: selection and estimation on the same data.
