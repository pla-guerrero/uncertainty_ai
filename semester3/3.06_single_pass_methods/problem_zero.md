# Problem zero — Week 3.6

Thirty minutes, before you read the notes.

1. Every observation in a data set comes from its own input, seen once. Someone proposes that $y$ is normal with mean $\mu$ and variance $\sigma^2$, that $\mu$ itself is normal around $\gamma$ with variance $\sigma^2/\upsilon$, and wants to learn $\gamma$, $\sigma^2$ and $\upsilon$ for that input from the likelihood of $y$. Fix $\sigma^2$ and write down the distribution of $y$. Can $\upsilon$ be learned from any number of such observations?
2. What would you have to measure to make $\upsilon$ learnable? (Think of repeated measurements and Week 1.10.)
3. A network has an output called "epistemic uncertainty". You train it on 1000 and then on 4000 samples of the same scene, and the output stays the same. Give one reason why that could be correct and one why it would be a fault.
4. A network maps inputs to a hidden vector $h(x)$, and a Gaussian process on $h$ provides the uncertainty. Describe a map $h$ for which the uncertainty at an input far from all training data is as small as at the data. What property must $h$ have to exclude it?
5. The band depth of your filters drifts by 1 % between training and flight. The shifted inputs look like ordinary scenes with a different fluorescence. Which method that looks only at the inputs could notice?

Write your attempt at the top of `attempt.md`. Then read the notes.
