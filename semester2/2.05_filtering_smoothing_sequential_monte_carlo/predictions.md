# Predictions — Week 2.5

Commit your numbers before opening the lab. Flight of 20 minutes; the depth drifts by about 0.09 % per minute and the rate wanders by 0.045 % per minute in five minutes (assumed); a look at the reference every five minutes, good to 0.05 %; requirement 0.147 %.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | A straight line through eleven looks, fitted recursively by a Kalman filter with $Q = 0$ and in one batch (Week 1.9): size of the difference; and the factor by which the slope's sd falls from 2 looks to 11 | | |
| 2 | Filter: sd of the depth just after a look and just before the next; for how many minutes a look stays within the requirement | | |
| 3 | The same filter with $Q = 0$: coverage of its 95 % interval over the flight, and the mean normalised innovation squared (1 if the model is right) | | |
| 4 | Smoother: largest sd of the depth inside the gaps; rms error in mid-gap for filter and smoother | | |
| 5 | Dark level, random walk of 0.2 DN$^2$ per minute, measured before and after the flight: sd in mid-flight, filtered and smoothed | | |
| 6 | Particle filter, 2000 particles, no resampling: effective sample size after the first look and after the fifth | | |
| 7 | Thirty particles against thirty ensemble-Kalman members: error of the final mean, in Kalman sd | | |
| 8 | One look in five spoiled (error 2 %): coverage of the Kalman filter that believes every look; and the rank of a 3-sd gate among four filters | | |
| 9 | Raw signals of both cameras, illumination known to 30 % only: error of the extended filter's depth after the first look, in its own sd; does the unscented filter do better | | |
| 10 | Own data or stand-in: the process noise your reference series supports, relative to the value assumed above; rms of the standardised errors at looks held out | | |
