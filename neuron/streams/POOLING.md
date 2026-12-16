# Choosing between two rates with another population's spikes

## What would change our mind?

In [P1](README.md) repeated activation changed a forecast even when the learning signal vanished. In [P2](../../frontier_lab/event_prediction/COUNT_PROTOCOL.md) the local representation gained accuracy but lost to the same continuous estimator. In the [six-axis arm](https://github.com/arterialist/living-hardware/blob/3b5bae13cb11b272e5b6ead4dd9e93381988166d/CONTINGENCY_REPORT.md), a fixed update rate retained a motor map but took a median 108.5 turns to recover after a switch. A simple observer using 16 past measurements needed 48. The present conjecture concerns retrieval. If changes are shared, errors arriving from *other* cells can identify which memory to use at this cell before its own history suffices. If changes are separate, these same connections should help less or harm. They cannot reveal a new, independent, unobserved sign.

[Memory for reward in macaque cortex](https://www.nature.com/articles/nn.2752) and [V4 spike statistics](https://www.nature.com/articles/s41467-023-37613-7) support multiple timescales. [Reaching in humans](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.0040179) exhibits recovery of an older adaptive response. [Distinct circuits for re-evaluation in flies](https://pubmed.ncbi.nlm.nih.gov/28379939/) motivate separating expression and replacement. In mice, [layer 2/3 cells respond to disrupted visual feedback](https://pubmed.ncbi.nlm.nih.gov/22681686/), and [paired visual mismatch amplifies auditory mismatch responses](https://pubmed.ncbi.nlm.nih.gov/39928393/). These motivate a collateral projection from one group of sensory neurons to another. They do not show that a biological circuit computes the quadratic contrast proposed here. [Adaptive convex combinations](https://www.tsc.uc3m.es/~jarenas/papers/international_conferences/2005_SSP_tracking_analysis.pdf) are established engineering methods. The question is whether a purely local spiking implementation can transfer useful evidence between distinct afferents.

## Mechanism to test

Use a single PAULA Graph with one clock, shared weights across forecast horizons, fixed signed projections, no callbacks and existing reward_hebb cells. The receptive field of a candidate rate includes only its own afferent. An opponent population compares two candidates using short-lived volleys from other afferents. Inhibitory projections suppress expression of a memory without modifying its future learning. Contacts are signed. No anatomical claim of a particular transmitter or Dale compliance. All cells use unit membrane constant, c=1, r=b, unit release unless specified, zero passive weight decay and no retrograde efficacy. The first spike updates a traveling signal that arrives on the next tick. Delays d on individual dendrites add d ticks, with d from 0 through 63. Longer projections use chains of ordinary threshold relays. Every experimental cut retains allocated IDs.

### Two traces updated at a constant cadence

At each of B=16 ordered thresholds q=(j+½)/B, use the [doublet](README.md) rule for a fast trace with η=31/256, ρ=16/31 and a slow trace with η=511/65536, ρ=256/511. Both start at zero. The sampler itself provides a cue at every observation even if the signal is silent. For the same synapse the preceding neutral read and current instruction give the exact recurrence in real arithmetic

    w_t = (1−η) w_(t−1) + η y_t.

At birth the previous weight was zero, so the first instruction alone suffices. This is a chronological average of a binary source. It has no candidate-command context and no dormant address waiting for a delayed teacher. A separate decaying, conditional doublet can suffer an order error if reads and instructions for one cue overlap. Avoid that problem by delaying the expressed bits only. The fast and slow populations produce F and S spikes respectively, integers from zero to B. The corresponding forecasts are F/B and S/B. Several horizons can read these same memory events without extra presynaptic releases into plasticity.

### A comparison with no division

For a target cell i, a horizon h and an origin t, the other channels j in a fixed donor group have issued forecasts at origins u−h for each outcome u in t−3 through t. Entries before birth contribute zero. Write F,S for one donor's counts at u−h and Y for its binary input at u.

    D = sum [(S−BY)² − (F−BY)²]
    V = sum (F−S)²

D is a signed advantage of fast, V the disagreement energy. At a proposed mixing fraction a between 0 and 1, the donor loss in squared count units is

    L(a) = L(0) − a D − a(1−a) V.

Consequently the m-th increment of size 1/K improves the fit precisely if

    D + (1 − (2m+1)/K) V > 0,    m = 0,...,K−1.

For K=4, the four ordered comparison spikes select a fraction A in {0,¼,½,¾,1}. They select the smallest grid minimizer, including A=0 at complete indifference. Distinct positive advantages can give the same fraction. Identical positive advantages can give *different* fractions if V differs. For K=1 the simple competition uses only the sign of D. An exact donor fit does not imply a lower loss at the recipient.

No host evaluates those quantities in the network. A population count m satisfies m² = sum of the first m odd integers. Each delayed S bit enters an interneuron with strength 2j+1 and each F bit enters with the opposite sign. A separate threshold-1.5 neuron detects coincidence of each delayed bit and Y. Give these cells F and S projections of +2B and −2B respectively. A pair of threshold banks receives F minus S and the opposite. At thresholds j+½ the total number of active difference bits is |F−S|. These bits contribute the odd weights times the fraction-specific coefficient for V. The four contributions at successive delays land at the same comparison cell. Divide every signed contribution and the threshold 1/(2K) by 128 to bound the current. With M donors and W taps the magnitude is at most 2B²MW/128. The contact constraint 6BMW+1 < 4096 and B ≤ 32 keep this below 342. The threshold lies strictly between zero and the smallest positive sum. Even in the near-zero band, the two firing thresholds agree. The threshold test is intrinsic to the cell.

For each of K slots, a positive selector spike admits the fast bits and inhibits slow bits. A threshold-1.5 coincidence admits fast. Slow uses unit excitation, unit inhibition and threshold .5. Together their disjoint counts give A F/B + (1−A) S/B in the recipient's **current** forecast. A further neuron compares the delivered count against BK/2. Neither the observer nor a rounded confidence score can control that neuron.

### Clock in ticks

| Phase within 10 ticks | Event |
|---|---|
| 0 | Binary inputs and birth once |
| 1 | Recurrent sampler, active teaching afferent, credit relay, delayed forecast and current input coincidences |
| 2 | Credit arrives, and shared comparisons receive their complete signed currents |
| 3 | Same relay repeats to initiate reading. A sampler collateral vetoes leakage of instructive spikes |
| 4 | Neutral read using the newly updated efficacy |
| 5 | Thermometer forecasts appear once |
| 6 | Two opponent difference banks and complementary fast/slow transmission slots |
| 7 | Combined forecast reaches its downstream spike consumer |

The clock repeats every ten ticks, with no external reset or boundary. At credit the plastic contact receives information 1 and modulator 0 at amplitude 1. The target supplies only modulator 1 with amplitude Y and release 0. When Y=1 threshold drops from q+1/16 to 1/32. Even at zero weight, the constitutive 1/16 contact drives a spike and the reset makes the learning direction positive. At Y=0 the gain vanishes, independent of the firing window. The threshold always remains positive. At the neutral read the same contact carries unit information, the gain again vanishes and the receipt still incurs linear decay. Instructor and retrieval remain two ticks apart. A fixed −2 collateral vetoes a solitary +1 on the wrong phase. Candidate thresholds and projection delays are observable. Repeated transfers cannot induce plastic changes in the static selector.

## Failures to distinguish

A fast-versus-slow decision can track real switches yet lose to a static blend because averaging itself removes error. With a binary switch G and a retrospective duty fraction α, write normalized D and V for a single focal prediction. The difference in Brier loss between the static α blend and the switch is Cov(G,D) − α(1−α) mean(V). For graded A, the additional term mean[A(1−A)V] must be added. This is a diagnostic identity using the same factual output sequence. A fair predictive baseline must set its fraction without future outcomes. Compare competition, pooling, a constant mixture, individual traces and an external continuous estimate. Compare an unchanged copy and a return cut on identical histories. Displace the same gates to comparable recipients and check total activity. An active gate whose recipient never changes, an uninformed duty cycle that ties the circuit, or an advantage confined to a population-wide fluctuation cannot establish selective transfer of useful timing.

## Numerical boundary

The equalities for rates above hold over the reals. The target implementation stores binary64 values, using the reference order of reward_hebb on each receipt. After an instruction keep the actual value w. The retrieval predicate is computed as fl(w+1/16) ≥ q+1/16 **before** the neutral receipt changes the weight. Replacing these two updates by a single exponential formula, or dropping the addition from this comparison, can change a spike.

The independent audit has three checks. Match two receipts and the addition exactly at every emitted threshold. Independently compute the continuous estimate in one update. Resolve any near-threshold value using integers, iterating from the most recent input toward birth until both possible endpoints of the earlier history give the same predicate, or using initial weight zero. For base b=16 or 256 the exact suffix is (a w+d)/c. Start at (1,0,1). Prepending a bit y sends this triple to (a(b−1)², b²d+a(2b−1)y, b²c).

The 2×10⁻¹² detection band is for diagnostics only. Around weights in [0,1], each rounding error on inputs or results of magnitude at most two is at most 2⁻⁵² in absolute value. All coefficients have magnitude at most one, and clipping cannot amplify error. Even allowing eight such errors per receipt (including the rounded ρ), summing the geometric bound for two receipts gives 16×2⁻⁵² divided by 511/65536, below 5×10⁻¹³. The one-step formula has only three roundings per update. The retrieval addition costs another 2⁻⁵². There is no allowance for changed spikes against the two-receipt implementation.

For example, start at q=15/32. Repeat 360 times with η=31/256, emitting a bit for x>1/8 and replacing x with (x−η bit)/(1−η), starting at x=q. Reverse the bit order. The exact final fast rate falls just short of q but adding the constitutive contact rounds the binary64 current onto its threshold. With a companion silent except for 28 final ones, all gates admit fast and 32 transmitted spikes suffice to fire the recipient. Using 3/8 instead in the inverse construction keeps this recipient silent and the single-update observer incorrectly predicts a spike. See [regression cases](../../tests/test_pooling.py). These are constructed precision witnesses, not estimates of real-world frequency. Small tensor parity fixtures do not establish bit identity for every trajectory.
