# Problem zero — Week 3.1

Thirty minutes, before you read the notes.

A small network is to learn the fluorescence along a transect from superpixels of your camera. In a dark strip the retrieved value of a superpixel scatters by 0.036, in the bright canopy by 0.089, and in the canopy the true fluorescence oscillates from crop row to crop row with an amplitude of 0.6. The network has two outputs per position: a mean and a variance, fitted together by maximum likelihood.

1. Write the loss for one superpixel. By what factor does a superpixel count in the gradient of the mean, as a function of the variance the network currently reports for it? Is such a factor a good idea?
2. Early in training the mean follows the smooth trend and misses the rows. What value does the variance output in the canopy move towards? What does that do to the factor of question 1, and to the chance that the rows are ever fitted?
3. Suppose the network ends in that state. Would its 95 % intervals in the canopy cover 95 % of new labels? Name a check that would pass this network and one that would fail it.
4. A classifier trained on 300 noisy pixels labels a new pixel "stressed" with a softmax output of 0.97. You train for ten times as many steps and the output becomes 0.999. Has the probability that the label is right changed? What has?
5. Your flight frames have no ground truth for fluorescence. Propose a way to manufacture a labelled test from them, and name one error of the retrieval that your test could never detect.

Write your attempt at the top of `attempt.md`. Then read the notes.
