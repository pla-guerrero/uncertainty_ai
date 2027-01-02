# Problem zero — Week 3.11

Thirty minutes, before you read the notes.

A network has been trained to remove noise: given $x_t = a\,x_0 + s\,\varepsilon$ with known $a$, $s$ and $\varepsilon \sim \mathcal N(0, 1)$, it returns $\mathbb E[x_0 \mid x_t]$ for values $x_0$ from some population. It has never seen a measurement.

1. The population is $\mathcal N(0, 1)$ and $a^2 + s^2 = 1$. What does the perfect network return for a given $x_t$, and how uncertain is $x_0$ then?
2. You now also have a measurement $y = x_0 + n$, $n \sim \mathcal N(0, \sigma^2)$. Write down the distribution of $y$ given $x_t$. Someone proposes to use instead the distribution of $y$ given that $x_0$ equals the network's output. In what respect is theirs wrong, and is it too sure or too unsure?
3. A sampler that uses their version produces an ensemble. Do you expect its spread to be too small, right or too large? Does the error matter more with a good instrument or with a bad one?
4. You have no reference posterior. Name a test that could still show that an ensemble generator is wrong.
5. Two generators draw from exactly the same distribution; one returns 10 members, the other 50. You compute the CRPS of each ensemble against many outcomes. Which one scores better, and should it?

Write your attempt at the top of `attempt.md`. Then read the notes.
