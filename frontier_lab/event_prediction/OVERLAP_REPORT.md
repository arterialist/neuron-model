# When one cue teaches another

**P5a · 17 December 2026 · Controlled PAULA study of transfer and decisions**

A large effect in one direction and a weak effect in reverse can arise from unequal exposure at reciprocally shared synapses. In a synthetic spiking circuit we distinguished this explanation from a particular miswiring by measuring transfer around a cycle. We also found a limit to the probabilistic interpretation of the circuit. **Even when its transfer kernel is a positive semidefinite Gram matrix, its forecasts can violate necessary conditions for prediction from static latent rates.** In a second comparison the precision of the spike report twice reversed the ranking of two estimators. Only one of these reversals coincided with any change at the two decision neurons.

This is evidence about an explicitly constructed mechanism. The competing circuits, stimuli and outcome distributions are artificial. The study offers tests that a researcher can apply to other systems. It provides no performance comparison on natural recordings, no evidence of the particular wiring in animals and no result about a human participant.

See the [primary literature, equations and anatomical proposal](../../neuron/streams/OVERLAP.md), [dated registration with corrections](OVERLAP_STUDY.md), [Lean results and assumptions](../../formal/Paula/Overlap.lean) and [research protocol](../../RESEARCH_PROTOCOL.md).

## What the subject experienced

The brain saw three binary cues at a time, an outcome bit and one birth impulse. A cue number from 0 to 7 names the joint state, with first bit A least significant. The task was to predict an outcome h samples ahead. At h = 1, 4 or 20, a neural return path reactivated the cue's address synapses. The outcome arrived at separate ON and OFF contacts on the same comparator and changed its local modulation. No outcome preceded its scheduled time. A read at phase 5 of a 24-tick cycle passed through a bank of B = 16 or 64 report cells at phase 6. Two cells at phase 7 responded to more than half and at least three quarters of the bank firing. Report counts, reader spikes and the analyst's continuous forecast are distinct observables.

In geometry A each cue activates two contacts, one each for its AB and AC patterns. B and C rotate the common bit. The four-contact variant uses AB, AC, BC and A. The full-cue reference uses two copies of the entire triplet. These representations were specified at birth. Only the associations changed during experience. The shared geometries have equal sizes and wiring budgets. At h = 1 and B = 16, A uses 70 cells and 305 internal connections, four uses 82 and 439, and full uses 86 and 441. The full reference uses more resources. Increasing h to 20 adds 152 cells and 152 connections. A with 64 reporters uses 166 cells and 977 connections at h = 1.

For equal contact count r, write Kᵢⱼ for the fraction shared between i and j. At query j the continuous estimator is

    pⱼ = (½ + Σᵢ Kᵢⱼ yᵢ) / Dⱼ,          Dⱼ = 1 + Σᵢ Kᵢⱼ.

Here i runs over paid occurrences, with repeats. The observer computes this ratio. The network compares sums of synaptic weights with thresholds. Its report fraction is floor(Bpⱼ + ½)/B on the tested intact histories. This local construction reproduces a familiar weighted estimator. A separate update rule invented for each experiment would defeat the question. We used the same reference PAULA rule and its two local modulation channels throughout.

## 1. Test transfer in both directions

Starting from the same history, pay m successes on i or m failures on i. Subtract the two resulting probabilities at j. The signed experiment removes the unknown initial positive mass. For dᵢⱼ equal to this difference,

    dᵢⱼ = m Kᵢⱼ / (Dⱼ + m Kᵢⱼ),          Oᵢⱼ = dᵢⱼ / (1 − dᵢⱼ) = m Kᵢⱼ / Dⱼ.

Different D values can therefore produce different raw effects in a fully reciprocal system. The product of O around a closed cycle cancels those exposures when compared with the reverse. Use the odds of the **difference**. Subtracting the odds of two forecasts tests another quantity. Avoid division when a bound includes one. We compared crossed products of the differences and reverse complements, using an uncertainty of ±1/B per difference, clipped to the unit interval. These are deterministic quantization bounds.

For a background with three payments on cue 2 and one on cue 0, at m = 2 the two directions 0→2 and 2→0 were 2/11 and 2/9 before quantization. They produced 12/64 and 15/64 in both graphs. The result at h = 1 repeated at 4 and 20.

| Cycle | Raw forward and reverse products in count units | Continuous odds products |
|---|---:|---:|
| A, 0→2→6→4→0 | 85,500 and 85,500 over 64⁴ | 16/945 both ways |
| Four, 0→2→4→0 | 2,160 and 1,710 over 64³ | 8/567 both ways |

Anatomically reciprocal graphs, simultaneous relabelings and an extra early read gave **0 rejections in 288 comparisons**. Nine had a product lower bound at zero. The delayed-only rotation 0→2→4→0 gave **48/48** rejections in the triangle and **45/48** in the square. At m = 1 with the skewed background and 16 reporters the square intervals touched at 421,200/16⁸ at each delay. We cannot classify those three cases from this test. The empty rerouted triangle at m = 1 gave continuous odds products of 1 and 1/16. The rerouted square also has two one-way edges on the cycle, so here a simpler support check can help. Rejection excludes this reciprocal model under its assumptions. Several other mechanisms, including unequal code size, timing errors and saturation, can also fail it. Compatibility does not identify the graph.

### Distinguishing a synaptic update from an extra read

After one success at 0, 2 or 6, the intact forecast at 0 gave 12, 11 or 8 of 16 spikes. A failure gave 4, 5 or 8. After 100 failures at 2 and one success at 4, either order gave 0 of 16 or 1 of 64. The continuous estimate was 2/103. Averaging the two separately normalized predictions would give 6 of 16 or 24 of 64. Freezing plasticity, blocking the return or over-inhibiting plasticity held reports at half. Removing the evidence-to-report pathway preserved the evidence spikes and eliminated both decisions.

A neutral read can still change the next update through the cell's spike age. In four matched late-read cases the recent read fired two ticks before the negative instruction and the sampled contact **increased** by ηq. All 20 other comparisons had ages 20, 22 or 24 and negative changes. The intended address can thus be active while its local update has the wrong sign. The late variant also permitted instructor-weight drift, including before the first paired update at h > 1. Its behavior cannot be attributed solely to the eligibility of the contact under study.

Across six matched settings and 18 acute interventions, severing the evidence axons after phase 5 removed both decisions. The same cut after phase 6 preserved them. Cutting only the outgoing report axons after phase 6 removed both decisions while preserving the reports. These are causal tests of two neural consumers. They establish no benefit for a downstream task.

## 2. The transfer kernel and the forecasts obey different constraints

Consider a rival that assigns each cue a static, possibly correlated latent Bernoulli rate. Assume exogenous sampling, independent observations conditional on the rates and no direct causal effect of the elicitation or outcome on a later rate. Work at a common history. Let pᵢ be the source forecast before an additional observation. Even when i = j, use **two distinct draws**. The law of total covariance implies that the rate covariance between i and j must equal pᵢ(1−pᵢ)dᵢⱼ for a single additional draw. This matrix must be positive semidefinite.

On the empty square A, all pᵢ = ½. Probe its alternating mode (1,−1,1,−1). Each row contributes one quarter of the bracket “self plus opposite less both neighbors”. The ideal response row up to cyclic permutation is (½,⅓,0,⅓), giving −1/6. At 64 reporters the measured row is (32,22,0,22)/64. Its bracket is −3/16 and the largest value after allowing an independent error of 1/64 per term is **−1/8**. Every row at all three delays excludes zero. At 16 reporters the row is (8,6,0,6)/16 with bracket −1/4 and upper bound zero. The latter test is inconclusive. Independent full-cue and common-rate beta models give brackets ½ and 0. The overlap K is positive semidefinite in this example. The entrywise normalization in the responses loses that property.

A second test asks whether averaging the two possible updated forecasts at 0 over the predicted outcome at i recovers the original forecast at 0. Teach 2 a success and 4 a failure. Cue 0 is now at half. The neighboring rates are ¾ and ¼. Another observation on either neighbor would take cue 0 to 3/5 or 2/5 according to its sign. The expected changes are ±1/20. That violates the law of iterated expectation under the stated elicitation. Outcomes at the opposite cue leave 0 unchanged.

| Reporters | Measured positive change | Conservative interval | Negative change |
|---:|---:|---:|---:|
| 16 | 1/16 | [−1/128, 17/128] | −1/16 |
| 64 | 3/64 | [61/2048, 131/2048] | −3/64 |

The negative bounds are reflections. Both orders and both sign assignments agreed. The direct one-observation interpretation uses h = 1. Longer delays reproduce the same paid histories with controlled padding. The two diagnostics constrain an observable predictive account. Changing environments, action-dependent rates, approximate inference, more general dependencies and a distorted reporting scale need separate models.

**Exploratory refinement.** Compare the two reconstructed target priors to each other, since both must be the same number. At 16 reporters, allowing half a bin around each reported probability gives [51/128,61/128] and [67/128,77/128]. These are disjoint even though each registered change interval contains zero. This follow-up does not alter the registered result. A within-participant version could elicit source predictions and both signed transfers under counterbalanced identical information. It would require a validated probability scale, uncertainty estimates and a model of how elicitation itself affects memory. Multiplying between-person averages can create spurious violations.

## 3. A rank reversal can disappear at the next neuron

For half-aligned generalization, at cue 0 use the same success probability as at 4 and the opposite probability to 2. Average the two signs, ¾ versus ¼, at equal mass. At n payments per state, with X the success counts, the two ideal forecasts are (1 + 2X₀ + X₂ + X₄)/(2 + 4n) and (½ + X₀)/(1 + n). We used the measured reports in both payment orders on all (n+1)³ count triples for each n, weighted by independent binomial probabilities. Order invariance and the other cues' zero overlap justify this compression within the specified regime. The normalized probability mass is one throughout.

The loss is expected squared error relative to the true conditional probability. The signed difference is A minus full, so negative favors sharing. No sampled significance test is involved.

| n | Continuous | 16 reporters | 64 reporters |
|---:|---:|---:|---:|
| 1 | −1/288 | −15/4096 | −235/65536 |
| 2 | −13/3600 | **+5/131072** | −5835/2097152 |
| 3 | −9/6272 | −4767/16777216 | −207785/134217728 |
| 4 | +11/16200 | +4350081/2147483648 | **−232347/2147483648** |

The two predicted reversals were small and exact. At n = 2 the 16-cell rounding raised A's loss by 1469/3276800 and lowered full's by 59/18432. Neither reader changed its decision with report precision on any triple. At n = 4 the 64-cell grid lowered A's loss by 25242635/173946175488 and raised full's by 263/409600. An increase in precision need not improve a particular expected loss monotonically.

**Exploratory localization.** Of the two readers, only the high one ever differed across precisions. All nine differing A triples have n = 4 and 2X₀+X₂+X₄ = 12. Their estimate 13/18 becomes 12/16 or 46/64, straddling the inclusive threshold of ¾. The differing mass is 305135/4194304 averaged over signs, about 7.27%. This is a decision change on the same grid where the rank changes. It does not show the change caused the rank reversal. No downstream utility was specified. The tables include exact probability of firing by sign for each reader.

## 4. Which distinctions survive pooling?

Eight independent lifetimes (11, 23, 44, 77, 101, 131, 157, 193) each had 512 paid experiences, 64 per state in random order. The three digits of a mask select bits whose signs are multiplied. The planted conditional probability was ½ ± ⅜ on the resulting two classes, or ½ in the null. Signed amplitude is one eighth of the sum of the eight report fractions weighted by the corresponding signs. With balanced exposure, the fraction of pathways representing **all** the relevant bits determines how much of that component survives, apart from prior shrinkage and finite reporting. This is a designed test of the mechanism.

| Mask and contrast | Mean | Range, eight seeds |
|---|---:|---:|
| 1, A − B | 0.19043 | 0.17188 to 0.21094 |
| 1, A − C | 0.19141 | 0.17188 to 0.21094 |
| 2, B − A | 0.18262 | 0.16406 to 0.19531 |
| 2, B − C | 0.18555 | 0.17188 to 0.21094 |
| 6, B − A | 0.19141 | 0.17188 to 0.21094 |
| 6, C − A | 0.19238 | 0.17969 to 0.21094 |
| 1, A − rotated outcomes | 0.37500 | 0.32813 to 0.39844 |
| 7, full | 0.36426 | 0.33594 to 0.39063 |

All 15 registered directional checks held on every seed at all three delays (360 evaluations with shared conditions). The required positive contrast was ≥0.08. The full mask-7 minimum had to exceed 0.20. All three shared circuits lost the three-bit component, with absolute amplitude ≤1/128 against the 1/32 bound. Among 8,064 coefficients with the analytic reference, the largest absolute error was 101/4128. The numbers of queries, masks and lags do not increase the number of independent lifetimes.

| Seed | A at mask 1 | Rerouted A | Rotated outcomes |
|---:|---:|---:|---:|
| 11 | 0.390625 | 0.3828125 | 0.015625 |
| 23 | 0.359375 | 0.359375 | −0.0078125 |
| 44 | 0.40625 | 0.3984375 | 0.015625 |
| 77 | 0.359375 | 0.359375 | 0.03125 |
| 101 | 0.3828125 | 0.390625 | 0.0078125 |
| 131 | 0.3984375 | 0.3984375 | 0 |
| 157 | 0.359375 | 0.359375 | −0.03125 |
| 193 | 0.375 | 0.3671875 | 0 |

**A failed uniqueness claim.** The rotation of delayed pathways preserved the first bit. It tied A on four seeds and beat it on 101 at every delay. A simultaneous relabeling and the early read preserved all A endpoint reports. Freezing, full inhibitory modulation, a missing return and severed reports all gave zero first-bit amplitude. The first three had constant half reports, the last had silence. Replacing the instructor by the first input gave means −0.00293, −0.00391 and −0.01172. The late read gave 0.19922, 0.02246 and 0.02344 at h = 1, 4 and 20.

**Exploratory consumer check.** For mask 1 the lower reader agreed with the planted sign on all 64 endpoints at each h for A, B, C, full and rerouted A. The high reader agreed on 64, 38, 37, 64 and 64 respectively. For B and C it fired on only 6 and 5 of the 32 high-rate states and on none of the 32 low-rate states. In late A at h = 4 and 20 it fired on **all** 64, with almost no selective signal left in the report. Recording an active downstream cell alone would miss this failure.

## How far can these tests go?

An additional check after scoring found that at equal dose, every rerouted matrix also has a target for which an off-diagonal effect exceeds the self effect by more than two counts. No reciprocal matrix does. This simpler diagnostic catches even the three cases the cycle missed. The present design gives no evidence that a cycle is necessary against this particular alternative. Future controls should match self effects, degree and the distribution of pair effects, and test whether stronger interventions can distinguish circuits with exactly identical pairwise transfer. A correctly oriented transfer curve, or a good predictive score under one signal, is weak evidence of the identity of a synaptic substrate.

## Audit and reproduction

The design began at `314b981` with arithmetic and scope clarifications in `4cbdd98`. The [frozen study](https://github.com/arterialist/neuron-model/tree/d0cc62f03d315c1cdaad0276eab980536759d4cd) includes corrections to the observer following independent fault injection. Engineering preflight had exercised the one-positive A cue-0 B=16 probe and overlapping deterministic dose examples and prefixes including a long zero history. They are known wiring checks. No independent seed was used to select the circuit or gates. The amended design discloses the overlap and failed checks. The local audit retains the versions. Independent post-run calculations reconstructed the inputs, spikes, exposures, terminal reports and registered comparisons. The exploratory analyses above followed scoring.

There were 70 blocks, 10,752 records, 31,848 terminal responses, 1,316,472 periods, 31,595,328 ticks, 67,075,719 spikes and 265,920,485 internal deliveries. Totals count shared prefixes once and final continuations individually, excluding verification and cut overhead. There were 1,205,688 paid examples before fork duplication and 1,226,784 physical mature rows including the repeated final payments. The recorder kept packed spikes for every tick. Graded coverage is sampled, with eight ports × twelve fields per tick committed to digests and 62,840 full periods retained as excerpts. Recreating other waveforms requires deterministic replay. All 76 changed-suffix checks passed. The ledger includes 9,600 dose, 480 control, 24 matched timing, 240 tower, 5,376 exact-risk and 16,128 lifetime responses, with 18 additional acute interventions.

| Single process, one numerical thread | Wall s | CPU s | Peak RSS bytes |
|---|---:|---:|---:|
| Acquisition | 52.96 | 52.44 | 270,204,928 |
| Replay | 43.08 | 43.04 | 264,192,000 |
| Score 1 | 8.17 | 8.15 | 87,293,952 |
| Score 2 | 8.22 | 8.22 | 87,506,944 |

Use Python 3.13.12, NumPy 2.4.4 and the repository's locked Rust build. Run from the repository root containing [the table exporter](transfer_tables.py), added after scoring. An isolated archive keeps the evaluation code frozen. Use a fresh destination.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
tables="$PWD/frontier_lab/event_prediction/transfer_tables.py"
work=$(mktemp -d)
echo "$work"
git archive d0cc62f03d315c1cdaad0276eab980536759d4cd | tar -xf - -C "$work"
cd "$work"
uv sync --locked --python 3.13.12
export PYTHONPATH="$PWD"
py="$PWD/.venv/bin/python"
"$py" -m frontier_lab.event_prediction.overlap_study data
"$py" -m frontier_lab.event_prediction.overlap_study data --verify
cmp data/success.txt replay-*/success.txt
cmp data/order.jsonl replay-*/order.jsonl
"$py" -m frontier_lab.event_prediction.overlap_score data score1.json
"$py" -m frontier_lab.event_prediction.overlap_score data score2.json
cmp score1.json score2.json
"$py" "$tables" score1.json tables
```

The tables contain all directed contrasts, zero and interval flags, single histories, timing, covariance and tower tests, exact risk with firing rates by sign, the individual and grouped responses, full spectra, criteria and costs. In `groups.csv` each sign has 32 opportunities. In `individual.csv` each has four. Sign 1 denotes the originally planted high-rate class. Rotation breaks the pairing, and the shifted instructor follows another input rather than the supplied outcome. Null rows give the constant coefficient with no sign. For the severed graph zero is silence. The separately labeled reader-difference table is an analytic reconstruction. The score retains the original decision rates. The new CSV files are derivatives and never enter the study.

On the recorded macOS arm64 host the native library SHA-256 was `24d1f776211ca869a07c32730752fd81c41feeb3b7b5cbbc9830a7716eff4191`. The archive manifest was `30bf889afcd0563f1465d429d71f6a30aec378fbc32e9b0eb258f34656e2d189` and both scores were `abb9fd5b1de4b13e2e7f880ef400eaefcb4ff60403151be93c7eeef4302ce73e`. The manifest includes platform and build identity. Compare numerical records separately across builds.
