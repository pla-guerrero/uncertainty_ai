# Problem zero — Week 4.7

Thirty minutes, before you read the notes.

A network turns each pixel into a vector $\mathbf x$ of 32 numbers. You fit $\mathbf x \approx \sum_jz_j\mathbf d_j$ with 128 directions $\mathbf d_j$, few non-zero $z_j \ge 0$ per pixel, by minimising squared error plus $\lambda\sum_jz_j$.

1. One direction, one number: $a = z + \text{noise}$. Minimise $\tfrac12(a - z)^2 + \lambda z$ over $z \ge 0$. Is the result right on average when the true $z$ is large?
2. Someone doubles the length of every $\mathbf d_j$ and halves every $z_j$. What happens to the two terms of the objective? What will an optimiser do with this?
3. Replace the 128 learned directions by 128 random ones and choose the best few for each pixel. Will this explain more or less variance than the same number of principal components? What does the answer depend on?
4. One of the learned numbers $z_j$ is high on shaded pixels. List what else you would want to know before calling it "the shade feature".
5. Two features always occur together. Can any method that sees only $\mathbf x$ tell them apart?

Write your attempt at the top of `attempt.md`. Then read the notes.
