# Problem zero — Week 4.6

Thirty minutes, before you read the notes.

1. A network has one hidden unit and must pass on two input features, each present in 5 % of the inputs and zero otherwise. It reads out with $\hat x_i = \max(0, w_i h)$, $h = w_1x_1 + w_2x_2$. Can it reproduce both features most of the time? Choose $w_1, w_2$. What goes wrong, and how often?
2. The same network without the $\max(0, \cdot)$. Does your answer survive?
3. You fit a linear classifier to a hidden layer of a land-cover network and it predicts the sun elevation with 99 % accuracy. Write down two explanations in which the network's output does not depend on the sun elevation at all.
4. Two units each feed an OR gate, and both are on. You switch one off and the output does not change. You conclude that the unit is irrelevant. What experiment would have told you otherwise?
5. Somebody claims that "the network first computes the sum of $a$ and $b$, then adds $c$". The network returns the right answer for all inputs. What further test would you demand, and what should it predict?

Write your attempt at the top of `attempt.md`. Then read the notes.
