# Problem zero — Week 3.10

Thirty minutes, before you read the notes.

A block of pixels is either fully sunlit or half shaded; nobody recorded which. Given the measurement, its reflectance $r$ is $0.252 \pm 0.008$ with probability 0.55 and $0.432 \pm 0.014$ with probability 0.45.

1. You may report one number and one standard deviation. What do you report, and what would a reader conclude about $r = 0.33$?
2. You can draw $u \sim \mathcal N(0, 1)$ and want draws of $r$. Sketch a continuous increasing function $T$ with $r = T(u)$. Where is it steep, and how steep must it be if almost no draws may fall between 0.29 and 0.38?
3. $u$ has density $p_u$ and $x = T(u)$ with $T$ increasing. Write the density of $x$. Now let $T$ be a long sequence of tiny steps $x \leftarrow x + h\,v(x)$. What does each step do to the logarithm of the density?
4. You add noise $\sigma\varepsilon$ to data and train a network to predict $\varepsilon$ from the noisy value. Can its squared error reach zero with unlimited data? What function does the perfect network compute?
5. A neural posterior passes simulation-based calibration with 1000 replicates. Could one in a hundred of its draws still be physically impossible?

Write your attempt at the top of `attempt.md`. Then read the notes.
