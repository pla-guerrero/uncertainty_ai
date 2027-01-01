# Problem zero — Week 1.1

Thirty minutes, before you read the notes. The aim is to find out what you are missing, not to finish.

Two cameras measure the radiance of a crop canopy in two narrow bands, and a reference measurement gives the solar irradiance in the same bands:

| Quantity | Value | Relative standard uncertainty |
|---|---|---|
| $L_\text{in}$ | 62.62 mW m⁻² nm⁻¹ sr⁻¹ | 0.5 % |
| $L_\text{out}$ | 154.29 mW m⁻² nm⁻¹ sr⁻¹ | 0.5 % |
| $E_\text{in}$ | 480 mW m⁻² nm⁻¹ | 0.5 % |
| $E_\text{out}$ | 1200 mW m⁻² nm⁻¹ | 0.5 % |

Fluorescence is retrieved as

$$F = \frac{E_\text{out} L_\text{in} - E_\text{in} L_\text{out}}{E_\text{out} - E_\text{in}} \approx 1.5 .$$

1. What is the standard uncertainty of $F$? Give a number and show how you got it.
2. What did you have to assume to get that number? List every assumption.
3. Name one thing about how the four inputs were measured that could change your answer by an order of magnitude, in either direction.

Write your attempt at the top of `attempt.md`. Then read the notes.
