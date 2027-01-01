# Written gate — sample paper

60 minutes, closed-book, 50 points. Write into `gate_attempt.md` and commit before opening `solutions/`.

Scene for Questions 1, 5 and 6: $E_\text{out} = 1000$, $d = 0.50$, $r = 0.30$, $F = 2.0$. Then $L_\text{in} = 49.75$ and $L_\text{out} = 97.49$.

---

**1. (8 points)** 
(a) Compute the sensitivities of $F$ to the two radiances and the two terms $A = c_{L_\text{in}}L_\text{in}$ and $B = -c_{L_\text{out}}L_\text{out}$. 
(b) Both radiances have a relative standard uncertainty of 0.4 %; the irradiances are exact. Compute $u(F)$ if the two errors are independent, fully correlated, and correlated with coefficient 0.98. 
(c) In one sentence: what decides which of the three applies?

**2. (8 points)** A method claims 95 % intervals. On 400 independent test cases with known truth, 368 intervals contain it. 
(a) Is the claim tenable? Give a test statistic and an approximate p-value. 
(b) The developer answers that 92 % "is close enough to 95 %". Give one consequence of the difference for a user. 
(c) State in one sentence what the 95 % refers to.

**3. (6 points)** A residual map of 2000 pixels is scanned for pixels more than three standard deviations above zero. The residuals are standard normal if the model is right. 
(a) How many pixels are flagged by chance? 
(b) Which threshold keeps the probability of any false flag below 5 %? 
(c) When would you prefer to control the false discovery rate instead?

**4. (8 points)** Pair differences of flat-field frames give a temporal variance of 816 DN² at a mean signal of 2000 DN above dark, and 4016 DN² at 10 000 DN. 
(a) Compute the gain and the read noise, in DN and in electrons. 
(b) The full well is 60 000 DN. Compute the best signal-to-noise ratio of a single pixel with shot noise only, and with a response non-uniformity of 0.8 % left uncorrected. 
(c) A colleague averages 500 frames of a static scene to beat the noise down. What remains?

**5. (10 points)** Both cameras are calibrated against one spectrometer. Effects, as relative standard uncertainties of each radiance: common 1.5 %; band-specific 0.10 % in each band, independent. 
(a) Compute the correlation between the two radiances. 
(b) Compute the common-mode and differential-mode uncertainties and the resulting $u(F)$, giving both parts. 
(c) What is the largest differential-mode uncertainty compatible with 10 % of $F$? 
(d) There is budget for one improvement: a spectrometer with half the absolute uncertainty, or a characterisation that halves the band-specific term. Choose, with a number.

**6. (10 points)** 
(a) Derive $\partial F/\partial d$ from $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ and evaluate the error of $F$ for a 1 % error of $d$. 
(b) The sensor flies 50 m above the canopy, where $1 - t_r = 0.004$ and $1 - t_F = 0.020$. Compute the error of $F$ if the path is ignored. 
(c) A grey panel on the ground is seen from the same height. What does the retrieval with its ratio return? 
(d) With that panel, what is the gain of a differential calibration error, and what was it without?
