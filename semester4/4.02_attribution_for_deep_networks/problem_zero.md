# Problem zero — Week 4.2

Thirty minutes, before you read the notes.

A network maps the two radiances of each pixel to fluorescence and reproduces the retrieval $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ well. The pixel in front of you has $L_\text{in} = 62.6$, $L_\text{out} = 154.3$, $d = 0.40$, and the network says $F = 1.5$.

1. Multiply each radiance by the network's derivative with respect to it. What are the two numbers, and what do they add up to? Would you put them in a figure with the title "importance of each band"?
2. "Attribution" needs a comparison: this output instead of which other output? Propose two reference inputs for the pixel, and say what question each one asks.
3. The response of a quantity to fluorescence saturates, $\psi = 1 - e^{-F}$. At $F = 3$ the derivative is 0.05. Is fluorescence unimportant for $\psi$ there? Write down an expression that gives fluorescence its full credit.
4. Your product is the mean of a plot. Someone asks which pixels were responsible for the value of one particular pixel of the map. Is that the same question as which pixels were responsible for the plot mean?
5. A vision transformer shows high attention on a bright patch. List what you would still need to know before writing "the model relies on the bright patch".

Write your attempt at the top of `attempt.md`. Then read the notes.
