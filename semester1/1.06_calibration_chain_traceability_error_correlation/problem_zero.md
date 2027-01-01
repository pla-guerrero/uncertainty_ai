# Problem zero — Week 1.6

Thirty minutes, before you read the notes.

Both cameras are calibrated by comparing their dark-corrected signal with the band radiance obtained from one spectrometer looking at the same target: $c_k = L_{\text{ref},k} / S_k$ for $k \in \{\text{in}, \text{out}\}$. The spectrometer's certificate states a radiance uncertainty of 2 %.

1. List every source of error you can think of in $c_\text{in}$ and $c_\text{out}$. For each, say whether it affects both coefficients by the same relative amount, by different amounts, or only one of them.
2. Week 1.1 showed that the uncertainty of $F$ lies between 0.5 % and 68 % for the same input uncertainties, depending on their correlation. Propose a way of writing the error of the two radiances that separates the part that is harmless for $F$ from the part that is harmful.
3. Suppose the harmful part is 0.2 %. Estimate the resulting uncertainty of $F = 1.5$ when both radiance terms of the retrieval are about 100 in size.
4. The spectrometer is itself noisy from one reading to the next. If you regress camera signal on spectrometer radiance over several target brightnesses, in which direction is the fitted slope biased?

Write your attempt at the top of `attempt.md`. Then read the notes.
