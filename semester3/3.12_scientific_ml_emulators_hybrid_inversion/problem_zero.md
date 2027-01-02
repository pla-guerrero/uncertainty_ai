# Problem zero — Week 3.12

Thirty minutes, before you read the notes.

A radiative-transfer code takes an hour per run. You replace it by an emulator fitted to 30 runs. The emulator returns eight band radiances and states an uncertainty for each. You invert the emulator to obtain fluorescence from measured radiances. The noise of a measurement and the error of the emulator are of about the same size.

1. Where in the retrieval does the emulator's uncertainty enter: in the measurement covariance, in the prior, or in the final budget? Does it change the estimate, or only its uncertainty?
2. The emulator is accurate near its runs and poor between them. An inversion that minimises the misfit divided by the total variance may choose the state. Towards which states is it tempted, and what would stop it?
3. You average the retrieved fluorescence over a plot of 1000 similar pixels. Which part of the uncertainty falls, and by how much?
4. A network is trained to satisfy a differential equation, and its residual is $10^{-3}$ at all 40 points where it was checked. What do you know about the error of its solution? List what you would need to know in addition.
5. A network trained on 20 000 simulations has perfect coverage on 1000 further simulations. In flight there is an effect that the simulator does not contain. Would you notice? Would an inversion by least squares notice?

Write your attempt at the top of `attempt.md`. Then read the notes.
