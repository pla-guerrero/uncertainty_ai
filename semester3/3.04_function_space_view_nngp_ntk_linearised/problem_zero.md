# Problem zero — Week 3.4

Thirty minutes, before you read the notes.

A network with 150 weights has been trained on 20 noisy points (noise standard deviation 0.2) with a normal prior on the weights. Around the trained weights $\hat\theta$ you have a Gaussian approximation of the posterior, $\mathcal N(\hat\theta, \Sigma)$, from the Laplace method of Week 1.14.

1. At most how many directions of the 150-dimensional weight space can 20 observations constrain? What must any honest Gaussian approximation say about the remaining directions?
2. There are two ways to turn $\mathcal N(\hat\theta, \Sigma)$ into a prediction: (i) draw weights and run the network; (ii) propagate $\Sigma$ through the derivative of the output with respect to the weights, as in the law of propagation of Week 1.1. In Week 1.1 you trusted (i) whenever the two disagreed. Guess which of them fits the 20 training points better here, and write down one reason why the other answer could be right.
3. Take the same architecture with random weights, before any training, and look at its output at one input as the number of hidden units grows. What distribution does the output approach? How must the size of the output weights change with the number of units for a limit to exist at all?
4. Train 50 copies of a wide network from 50 random initialisations on the same 20 points, each until it fits. At one of the training inputs, by how much do the 50 predictions differ: by about the noise (0.2), by about the noise divided by $\sqrt{20}$, or by much less? Which of the three would be the right answer to "how well is the function known there"?
5. To fit 20 points, a network with a million weights need only change each weight slightly. If every weight moves by an amount that shrinks with the width, what happens during training to the derivative of the output with respect to the weights? What kind of model is a network whose derivative does not change?

Write your attempt at the top of `attempt.md`. Then read the notes.
