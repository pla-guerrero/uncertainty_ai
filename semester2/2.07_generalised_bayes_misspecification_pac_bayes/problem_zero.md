# Problem zero — Week 2.7

Thirty minutes, before you read the notes.

A plot is seen in 40 frames from a UAV whose height above the canopy varies between 20 m and 60 m. Each frame gives one retrieval of the plot's fluorescence. Your camera noise model says that a single retrieval scatters by 0.10. Your forward model ignores the air between canopy and sensor.

1. The 40 retrievals scatter by 0.145, not by 0.10. You compute the posterior with 0.10 all the same. Roughly how often will your 95 % interval contain the value that an endless flight of this kind would converge to? Propose a repair that needs one number only, and say how you would get that number from the 40 retrievals.
2. Does your repair move the centre of the interval? The ignored air lowers every retrieval by about 0.37. What follows for the chance that the repaired interval contains the true fluorescence of 1.5?
3. Suppose you insist that the interval contain the truth in 95 % of flights and achieve it by discounting the data. As how many frames must the 40 be counted? Guess, then guess again for a flight of 160 frames.
4. Bayes' rule is usually presented as a theorem about conditional probabilities. Try to write it as the solution of an optimisation problem instead: what is minimised, and over which set?
5. You choose a brightness threshold that separates sunlit from shaded pixels on 1000 labelled pixels, and it misclassifies 12 % of them. Assuming nothing about how brightness is distributed, what can you say about its error rate on new pixels? What do you need to know about how the threshold was chosen?

Write your attempt at the top of `attempt.md`. Then read the notes.
