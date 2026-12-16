# P3b | A late signal and a long comparison make different errors

A neural circuit can choose between two memory timescales using errors made by neighboring cells. When their world switches together, what makes the advice go bad? We independently varied **how far apart the compared events were**, **how long the result took to arrive** and **how far ahead the recipient was scored**.

**The main explanation failed.** In only two of eight replications did increasing the comparison interval alone reverse the routing advantage for both short and long forecasts. In all eight, however, a short comparison delivered late was more useful on average for the next observation than a long comparison made from the very same historical predictions. These results are from controlled synthetic switches. They do not establish a biological circuit, a competitive forecasting result or performance on recordings.

[Prespecified design and literature](AGE_STUDY.md) at 5739010 and e98cd2f · [P3a](POOL_REPORT.md) · [neural computation](../../neuron/streams/POOLING.md) · [timing identities in Lean](../../formal/Paula/Timing.lean) · [analysis tables](tables/age.py)

## The experiment

Each spiking channel estimates the event probability at two rates. A disjoint set of four other channels estimates a mixture fraction from its most recent four comparisons. Excitatory and inhibitory contacts compute which mixture would have done best there. The recipient uses this signal to read its **current** fast and slow memories. A competing circuit receives the corresponding advice from the independently changing field. Both have identical clocks, sensors, learning trajectories and selector activity. The only difference is where the signals go. Routing gain is the displaced circuit's mean squared probability error minus the intact circuit's error. Positive favors intact. This contrast can be large even if a simpler estimator beats both.

Let ℓ be the interval between an estimate and the observation used to assess it, δ the delay after assessment, and h the horizon used to score the recipient. At origin t the four newest donor predictions used for advice were made at t−δ−ℓ−j, for j from 0 to 3. Thus ℓ+δ fixes their dates. The observations used to assess them occurred at t−δ−j. The scoring horizon is never a neural input. All delay circuits contain all 19 relay stages. They differ in where they draw their advice.

The study ran all 15 circuit conditions in four worlds on eight seeds. Each life had 6,272 observations at ten neural ticks per observation with no between-observation reset. The first 512 observations measured acquisition. Each seed contributes 90,112 channel–origin pairs per world, identical across all horizons. There are 720,896 scored positions per world and horizon. Nearby times, channels, horizons and paired worlds are dependent. The eight replications have new events. The first four reuse the anatomical seeds from P3a. All directional gates required every seed.

## Same predictions, different outcomes

G uses realized events. C averages expected loss differences at each origin using the synthetic state available to the analyst. The neural circuit sees only emissions. This table shows shared switches at h=1, averaged equally across seeds. Brackets give the full range.

| ℓ | δ | Intact loss | Displaced loss | G [min, max] | C [min, max] |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | .113725 | .132732 | .019006 [.015467, .023651] | .018961 [.015870, .023269] |
| 1 | 19 | .126323 | .132633 | .006310 [.002869, .011217] | .006393 [.003119, .010880] |
| 4 | 16 | .128856 | .133352 | .004495 [.000901, .008442] | .004527 [.001094, .008129] |
| 20 | 0 | .137967 | .139131 | .001164 [−.003145, .004669] | .001239 [−.002823, .004171] |

Delaying the one-step comparison by 19 increased intact loss by .012598 on average. The displaced loss fell by only .000098, with both directions across seeds. Routing advantage dropped in every seed. For the last three rows the candidate dates, the quadratic candidate currents and the disagreement term were identical. Only the pairing with differently dated observations changed the donor error contrast. The short, delayed comparison beat the immediate long comparison by .005146 in G [.002438, .007731] and .005154 in C [.002638, .007338]. For intact alone its loss was lower by .011644, for displaced by .006498. The intermediate comparison occupied the middle position in all eight seeds for both G and C. This rejects an account based only on the dates of candidate predictions. The matched comparison still changes observation date and time in transit together.

## Why the overall reversal failed

In the shared world the original coupled comparison, (ℓ,δ,h)=(1,0,1) versus (20,0,20), changed from positive to negative in eight seeds for C but only five for G. The primary discriminator required a negative sign also at (20,0,1) and a positive sign at (1,0,20). Only seeds 44 and 77 passed both versions. The binary recipient passed the four sign checks in five seeds for C and three for G. No universal reversal is supported.

| Seed | Field switches | Early positions | G(1,0,1) | G(20,0,1) | G(1,0,20) | G(20,0,20) | C(20,0,1) | C(20,0,20) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 75 | 14664 | .023651 | .003485 | .016972 | −.000182 | .003542 | −.001606 |
| 23 | 94 | 18928 | .019715 | .000332 | .011836 | −.010842 | .001376 | −.002831 |
| 44 | 87 | 19160 | .016258 | −.001360 | .006245 | −.008489 | −.001264 | −.004350 |
| 77 | 97 | 21368 | .015467 | −.003145 | .009759 | −.005462 | −.002823 | −.005477 |
| 101 | 84 | 18456 | .019221 | .002359 | .011599 | .002148 | .001971 | −.002614 |
| 131 | 79 | 15912 | .021776 | .004669 | .014575 | .000347 | .004171 | −.001191 |
| 157 | 81 | 16896 | .016243 | .000431 | .008980 | .001720 | .000481 | −.002808 |
| 193 | 78 | 17448 | .019718 | .002538 | .013573 | −.002936 | .002454 | −.002534 |

Field switches count both fields over the complete life, once per field event. Early positions lie within 32 observations of the latest switch, including that observation. The prespecified split separates two large opposing effects. The table gives means of per-seed gains. Absolute losses refer to the intact circuit. Each early or late sign shown below held in all eight replications.

| ℓ, δ at h=1 | Early intact | Early G | Early C | Late intact | Late G | Late C |
|---|---:|---:|---:|---:|---:|---:|
| 1, 0 | .164594 | .051306 | .051308 | .101150 | .011233 | .011161 |
| 1, 19 | .231354 | −.016080 | −.015656 | .100533 | .011862 | .011852 |
| 4, 16 | .243819 | −.026430 | −.026651 | .100595 | .012161 | .012229 |
| 20, 0 | .289944 | −.056986 | −.057158 | .100543 | .015594 | .015724 |

An immediate long comparison cost .125350 more than the short one just after a switch. Its late advantage was only .000607. The two periods cover very different numbers of observations. At (20,0,1) with the observed early and late routing gains held fixed, their weighted mean changes sign at an early fraction between .193 and .253 for G, depending on the seed. Actual early occupancy ranged from .163 to .237. This last reweighting is descriptive. Changing the switch hazard could also change both conditional gains. The split cannot rescue the failed overall hypothesis.

## What changes when only the horizon moves?

If b and a are displaced and intact probabilities and s is the current hidden sign, write U for the average difference in their squared distances from ½ and Z for the average of (b−a)s. For this switching law the exact conditional contrast is

    C(h) = U − .8 (71/72)^h Z.

This is an identity on a fixed set of forecasts and origins. It separates a difference in extremity from a difference in signed alignment. U alone cannot identify calibration. A post hoc decomposition distinguishes the two losses of accuracy. When a finished comparison was delayed, (1,0) versus (1,19), the alignment term accounted for .012170 of the .012568 mean difference in C at h=1 (96.8%). Its contribution was positive in every seed. When the predictions were equally old, (1,19) versus (20,0), the extremity term accounted for .004790 of the .005154 difference (92.9%). Only four seeds had a positive contribution from alignment in that contrast. These fractions divide group means. They describe score components and cannot by themselves identify separate neural causes.

At (20,0), mean U was −.016610 and Z was −.022624. As h grows, less of the alignment advantage survives. A nonzero probability contrast can cross zero at most once. For binary decisions U vanishes exactly. If an informed observer contracts both forecasts toward ½ by the known attenuation factor, the corresponding contrast is proportional to its square. In both special cases changing h alone cannot reverse the conditional sign. Realized signs can still vary with sampling error. With the immediate short comparison, C for the probability forecast was positive in all eight seeds at h=64 and negative in all eight at h=128. The binary C remained positive. These identities have no general guarantee for a different event process.

| h | G(1,0) | C(1,0) | G(1,19) | C(1,19) | G(20,0) | C(20,0) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | .019006 | .018961 | .006310 | .006393 | .001164 | .001239 |
| 4 | .017789 | .017713 | .005550 | .005645 | .000125 | .000505 |
| 20 | .011692 | .011871 | .002184 | .002143 | −.002962 | −.002926 |
| 64 | .001451 | .001167 | −.003632 | −.004274 | −.009350 | −.009215 |
| 128 | −.005420 | −.006279 | −.007904 | −.008737 | −.012010 | −.013588 |

**A conditional implication beyond the five measured horizons.** For each seed compare the C curves of two routes of equal total age using the same recorded predictions. The difference is affine in attenuation a = (71/72)ʰ. For (1,19) minus (20,0), the smallest differences at a=0 and a=1 were .002593 and .002598. Both endpoints were positive in every seed. Thus the delayed short comparison has greater conditional routing gain for **every** positive horizon under this law, including when both gains are negative. The same argument works for (4,16) versus (20,0). It cannot extend the whole ordering. For (1,19) versus (4,16) the endpoint at zero was negative for six seeds. This is post hoc interpolation on fixed origins, with no additional realized outcomes or population inference.

## Specificity, use and competition

In shared switches the short versus long difference in routing gain at h=1 exceeded that for each other world in all eight seeds for both endpoints. Event counts below are channel events over the whole stream. In the first and fourth rows a single field event enters eight channel counts. The stationary case has no early stratum.

| World | Events | Early positions | G at ℓ=1, δ=0 | G at ℓ=20, δ=0 | Difference in G | Difference in C |
|---|---:|---:|---:|---:|---:|---:|
| Shared | 5,400 | 142,832 | .0190063 | .0011637 | .0178426 | .0177227 |
| Independent | 5,498 | 141,895 | −.0002975 | −.0002226 | −.0000749 | −.0000729 |
| Fixed | 0 | 0 | −.0000004 | .0000194 | −.0000197 | .0000128 |
| One-bin pulse | 5,400 | 142,832 | .0000243 | .0000295 | −.0000052 | .0000217 |

At (1,0,1) in the shared world, 93,104 recipient errors occurred with intact routing and 119,695 with displaced routing. An acute return cut changed the delivered spike count at 15,059 of 16,384 channel–origin pairs and altered 5,526 recipient responses over 128 origins starting at 2,048. The first count changed immediately in all seeds. The first recipient change occurred at origin 2,098 for 77 and 2,081 for 131, immediately otherwise. The disconnected graph matched the slow-only circuit. Across each world's 96 seed and timing combinations the cut always changed delivered counts. It changed no binary response in 88 fixed and 86 pulse cases. Both switch worlds changed responses in all 96 cases. Silence of a thresholded readout cannot establish absence of input.

The competitive criterion failed in **every seed**. Shared next-step realized losses were .113725 for intact, .113809 fast only, .114168 for pure competition, .132822 for the equal blend and .192943 for slow. Continuous fast alone (.113332), continuous donor least squares (.113524) and the focal observer using only the sign of donor advantage to distinguish two regressions (.112953) each beat intact in every seed. The hindsight blend (.113776) lost on average but won four seeds. The informed joint filter reached .094932. In acquisition, intact and displaced scored .118267 and .133301. The result motivates testing when to change a memory itself and whether a recipient can learn the relevance of its neighbors. Simply adding a longer interval has no general advantage.

## Reproduce and inspect

Recreate the records with implementation 56d0b9dbf59eea38abdd6344f5447f5b1b95bab0, the locked environment and compiled stream port as in [P3a](POOL_REPORT.md). Use a new local directory. For the last command, use the standalone table reader from the revision containing this report. The reader is separate from the frozen source inventory. The generated tables cover all 1,440 combinations of world, interval, delay, horizon, readout and stratum with means, ranges and each seed, including unavailable strata. They also list every acute cut and both exploratory calculations.

```sh
out=$(mktemp -d)
study=frontier_lab.event_prediction.age_study
score=frontier_lab.event_prediction.age_score
uv run python -m "$study" "$out/data" freeze > "$out/order"
while read -r seed condition
do
  uv run python -m "$study" "$out/data" record "$seed" "$condition" || exit 1
  uv run python -m "$study" "$out/data" verify "$seed" "$condition" || exit 1
done < "$out/order"
uv run python -m "$score" "$out/data"
uv run python -m "$score" "$out/data" --verify
uv run python frontier_lab/event_prediction/tables/age.py "$out/data" "$out/tables"
```

Every graph contained 13,331 cells and 117,717 contacts. The recording and replay jobs took about 41 process CPU minutes including program startup and about eleven wall minutes with four workers. Peak recorded RSS was 402,817,024 bytes per process. All 23,520 first-pass spike chunks passed reconstruction checks. No monitored near-boundary rate occurred. Integer or rational contrasts decide the neural directions. Continuous observer comparisons use the registered 10⁻¹² tie band. Independent score passes agreed byte for byte. Fresh runs retain their own environment and timings, so compare scientific fields separately from provenance.

* Manifest SHA-256 `145b1af5e313f7513492593e375babe3410d4945554a1aa8e2caf773b1deb15f`
* Report SHA-256 `294c7fa4baaffe66dbcec629237493011d97ea9d8dbe53ace207b3cf87edb774`
