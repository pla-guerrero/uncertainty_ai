# Problem zero — Week 1.13

Thirty minutes, before you read the notes.

A retrieval returns $\hat F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ with $d = 0.40$ known, true radiances 62.62 and 154.29, and independent errors of 0.3 % on each radiance. The true fluorescence is 1.5.

1. You want the probability that the retrieval returns a negative value. You simulate ten thousand retrievals and count. The true probability turns out to be about 3 in 10 000. How reliable is your count? Propose a way to simulate smarter, and say what you would have to correct for.
2. A posterior of two parameters can be integrated on a grid of a thousand points per axis. Why is that not an option for ten parameters, and why does the average of random draws not have the same problem? What does have a problem?
3. You can evaluate a posterior density up to an unknown constant, and you cannot draw from it. Invent a rule for a random walk that, in the long run, spends time in each region in proportion to its probability. Which property does your rule need, and does it need the constant?
4. Your random walk returns 40 000 draws, each close to the one before. How many independent draws are they worth? How would you find out from the draws alone, and how would you decide whether the walk has run long enough?
5. A physicist proposes: read $-\log$ of the posterior as a potential energy, give the point a random kick, and follow Newton's equations for a while before looking at it again. Why might that explore faster than a random walk? The equations must be integrated numerically: which properties should the integrator have for the result to remain a valid sampler?

Write your attempt at the top of `attempt.md`. Then read the notes.
