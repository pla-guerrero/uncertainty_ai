# Diagnostic for Part I — generative and scientific machine learning

20 minutes, closed-book, ten items, one point each. Answers in `solutions/diagnostic_part_i_answers.md`. Eight or more: a week of Part I whose subject you already know may be done in sprint mode. Five or fewer: read the prerequisite pointers in the answers before Week 3.10.

1. $u \sim \mathcal N(0, 1)$ and $x = e^{0.5u}$. Evaluate the density of $x$ at $x = 1$.
2. The score of a density is $\frac{d}{dx}\log p(x)$. Evaluate it at $x = 3$ for $\mathcal N(2, 0.5^2)$.
3. $x = \xi + \delta$ with $\xi \sim \mathcal N(1, 0.6^2)$ and independent noise $\delta \sim \mathcal N(0, 0.8^2)$. Compute $\mathbb E[\xi \mid x = 2]$, once by conditioning and once from the score of $x$.
4. A process follows $\mathrm dx = -x\,\mathrm dt + 0.6\,\mathrm dW$ from $x(0) = 2$. Give the mean and the variance at $t = 1$, and the variance as $t \to \infty$.
5. Simulation-based calibration with 1000 replicates sorts the ranks into ten equal bins. The first and the last bin hold 160 each. Is this compatible with a correct posterior, and if not, what is wrong with it?
6. A scalar measurement $y = 2x$ has noise 0.03. The factor 2 comes from an emulator whose output has an error of 0.04, independent of the noise and the same at every call with the same $x$. The prior is flat. Give the standard deviation of $x$ for one measurement, and for the mean of 100 measurements of the same $x$.
7. A Gaussian process has prior variance 1 everywhere. One observation with noise variance 0.25 is made at a point whose correlation with $x_\ast$ is 0.8. Give the posterior variance of the noise-free function at $x_\ast$.
8. Two equally weighted ensemble members give a pixel the probabilities 0.9 and 0.1 of being stressed. Compute the entropy of their mean forecast, the mean of their entropies, and the difference. What is the difference called?
9. A quantity with prior variance 0.04 is measured with noise variance 0.01. How much information about it, in nats, does the measurement give?
10. Five plots have the values 1, 2, 2, 4 and 6. Give the standard deviation of the ordinary bootstrap distribution of the mean. If the five values get random weights from $\mathrm{Dirichlet}(1, \dots, 1)$ instead, the variance of the weighted mean is $s_n^2/(n + 1)$, with $s_n^2$ the variance with divisor $n$: give the standard deviation.
