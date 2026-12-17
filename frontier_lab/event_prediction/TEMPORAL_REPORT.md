# When a missing population response survives in the timing of one cell

P5c · Synthetic PAULA experiment · 17 December 2026 UTC

**Two interventions gave identical responses at the specified instant. Counting spikes within the current cycle distinguished them.** Removing delayed inputs and making every relay one tick late both silenced the upper recipients. In the late circuit, counting the lowest cell over each 24-tick cycle reproduced the original instantaneous population count on all 94,752 rows. Removing delayed inputs left 51,599 errors with the same observation. An observer with access to earlier cycles could still recover every count. The registered downstream computation was instantaneous. These longer observations are post hoc diagnostics.

[Registration](https://github.com/arterialist/neuron-model/blob/51c5fd08da89ffb9c5c7b0218a60bb0c40f43730/frontier_lab/event_prediction/TEMPORAL_STUDY.md) · [Circuit and biological motivation](../../neuron/streams/TEMPORAL_READOUT.md) · [Learning-law theorem](../../neuron/streams/BINARY_IDENTIFICATION.md) · [Prior evidence](INTERFERENCE_REPORT.md) · [Protocol](../../RESEARCH_PROTOCOL.md)

## What the circuit does

A synapse can remember a difference without a given recipient being able to act on it. In the preceding study, two threshold bits missed 528 of 720 nonzero order contrasts. We now ask whether controlled stimulation and a different recipient can reveal the evidence with only **one repeated binary comparator**. Reducing the number of comparators costs time, delayed axons, recipient cells and additional interventions. This experiment makes no efficiency claim.

Each uninterrupted life had a fixed graph, a birth pulse and four binary inputs per row. Three bits identify the current cue and the fourth supplies an outcome. An internal oscillator and delayed cue projections pair each outcome with the cue from h rows earlier. The same cell receives an instructing volley at phase 3 and a neutral read at phase 5. A coincidence cell reports the latter at phase 6. A chain of relays brings earlier reports to the same recipient population. At phase 7 a count appears across that population in one tick. We check all phases. There is no input wire for the count or for the experiment boundaries.

Let $b_t$ be the comparator report in cycle $t$ and $w$ the number of recipients. With negative indices silent, the normal count at phase 7 is

$$
C_t = \sum_{j=0}^{w-1} b_{t-j}.
$$

At unit release, recipient $k$ fires when the sum reaches or exceeds $k+1/2$, starting at $k=0$. A one-tick increment to **each** relay interval sends the same terms to phases $7,8,\ldots,6+w$. With $w\le4$ all are within one cycle. There is then at most one input at a time. Only the first recipient can fire, once per positive term. This predicts equality of its cycle sum to $C_t$ throughout the tape. With relay inputs removed, only $b_t$ survives. Thus phase 7 alone gives the same answer in both interventions. Agreement at one time cannot distinguish them. This explanation depends on single-tick integration, the tested refractory settings and nonoverlapping arrivals.

| Panel at h = 4 | Rows | Phase-7 errors with either intervention | Late spikes outside phase 7 | Errors counting the lowest cell over the cycle, dispersed | Same, inputs removed |
|---|---:|---:|---:|---:|---:|
| Wiring measurements | 56,864 | 22,197 | 36,832 | 0 | 22,197 |
| Order contrasts | 37,888 | 29,402 | 77,423 | 0 | 29,402 |

The [offline check](phase_diagnostic.py) examines actual recorded spikes. No cycle sum was returned to the graph. A receiving circuit that exploits the dispersed train remains to be demonstrated. Coincidence is necessary here to express values above one as a simultaneous population count.

**How much history suffices?** After removal, the lowest cell still transmits $b_t$. A causal observer summing this output over the last $w$ cycles including the current one gets $C_t$ exactly. In the worst case all $w$ are needed if the observer sees only this cell over consecutive complete cycles ending now, with no older memory or cue information. Read from oldest to newest, two-contact endpoints include both 00 and 10. Four-contact endpoints include both 0100 and 1100. Erasure endpoints include 0000 and 1000. Each pair shares its last $w-1$ bits yet has different counts. Dispersion places these bits in reverse order inside one cycle, with the oldest at phase $6+w$. The intact recipients yield the count at phase 7. These examples separate signal availability from the time at which a specific reader can use it.

## Can a single repeated comparator reveal the wiring?

The probes ask how many contacts of a selected pivot have none of the blocking cues on them. Four positive events saturate the pivot. Four negative events per blocker drive shared contacts to zero. An assigned sequence of further events creates a succession of binary tests. For two contacts the cutoffs are 1 then 2. For four they are 2, 1, 3 then 4. The final population count is the number that passed. Outside these measurements, the rolling count need not have that meaning.

The inverse problem is solved offline from the prescribed cue keys and final counts only. It identified all nonempty cue supports with multiplicity in **24/24** intact lives across 8 generated wirings and lags 1, 4 and 20. All 8,928 words and counts were correct. Each cell in the table gives occurrences of each count in ascending order in one life. Every count occurred on every wiring. The same table applied separately at all three lags.

| Seed | Two contacts, 232 tiles | Four contacts, 512 tiles |
|---:|---|---|
| 11 | 65, 120, 47 | 27, 162, 213, 84, 26 |
| 23 | 95, 103, 34 | 47, 86, 213, 134, 32 |
| 44 | 50, 135, 47 | 156, 176, 103, 46, 31 |
| 77 | 102, 110, 20 | 20, 207, 182, 85, 18 |

The intervention panel used eight lives and 2,976 tiles per variant at h = 4. A valid wrong table passes the incidence decoder for a different wiring. The decoder allows a broader family than the wiring generator. For example, frozen and absent-echo cases can imply 16 or 32 singleton columns with multiplicity, beyond the generator's respective maxima of 8 and 16.

| Variant | Wrong primitive words | Wrong final counts | Exact | Rejected | Valid wrong |
|---|---:|---:|---:|---:|---:|
| Intact, renamed or reversed input order, each | 0 | 0 | 8 | 0 | 0 |
| Frozen or absent echo, each | 2,716 | 2,716 | 0 | 4 | 4 |
| First cue bit instructs | 2,477 | 2,268 | 0 | 8 | 0 |
| Credit exchanged between cues 0 and 1 | 1,079 | 1,079 | 1 | 7 | 0 |
| Report disconnected | 2,414 | 2,414 | 0 | 8 | 0 |
| Delays dispersed or past inputs removed, each | 0 | 2,414 | 0 | 8 | 0 |
| Lowest comparator threshold | 2,409 | 2,409 | 0 | 8 | 0 |

**The universal disruption test failed.** Under the credit exchange, two-contact count errors by seed were 0, 67, 67, 58. Four-contact errors were 226, 259, 164, 238. At seed 11 with two contacts, the exchanged cues both project to columns 1 and 2, indexed from zero. Credit, weights and responses are unchanged. This is a physically inert perturbation of the address set. We keep the case in the denominator. Future specificity experiments can prespecify the fraction of interventions that must actually change delivered credit and report both assigned and effective perturbations.

## Which learning law can produce these reports?

The two hypotheses are **hard** changes of one quarter with clipping and **proportional** changes toward a bound with a fixed retention for each contact and sign. The theorem allows arbitrary initial strengths in the unit interval. This implementation starts on a sixteenth grid. The [proof and counterexamples](../../neuron/streams/BINARY_IDENTIFICATION.md) give the observation contract. The three-read proof allows heterogeneous retention pairs. With at least two contacts and at most three observations, 24 common signed payments are necessary and sufficient under its calibration. The separate four-read, 23-payment arm of this experiment is exploratory. No claim of optimality follows from its recorded performance.

Each entry below covers all four wirings in the respective dimension, eight choices of the single repeated cue and three horizons. Only the designated bits enter classification. Signed currents include ordinary address input. The instructor volley at phase 3 precedes the phase-5 read. We include those currents to make the timing independently checkable.

| Assay | Matched | Paid event numbers | Report | One row early | Read currents | Instructor volley currents |
|---|---:|---|---|---|---|---|
| Primary, two contacts | 96/96 | 8, 19, 24 | 010 | 111 | 0, .5, 0 | −1.5, −1, −1.5 |
| Primary, four contacts | 96/96 | 8, 19, 24 | 010 | 111 | 0, 1, 0 | −3, −2, −3 |
| Exploratory, two contacts | 96/96 | 10, 14, 18, 23 | 0110 | 1011 | 0, .5, .5, 0 | −1.5, 2, −1, −1.5 |

The primary tape delivered 7 positive and 17 negative signs per intact life, on rows h through h+23 inclusive. Of 4,608 such events, 3,387 actually changed at least one weight. They supplied 13,824 address deliveries. The exploratory sequence delivered 8 positive and 15 negative signs, with 1,863 changing rows and 4,416 deliveries over 2,208 events. A saturated update still costs a payment.

At h = 4, renaming reproduced 64/64 primary and 32/32 exploratory signatures. Freezing, removing the delayed address, using the first cue bit as instructor and disconnecting the report each produced zero matches in both assays. The primary words were 111 throughout with frozen or absent credit and 000 after disconnection. With the cue bit as instructor, 32 lives gave each constant word. This instruction sent 768 positives and 768 negatives over the primary control, constant within each life. Frozen primary controls received all 4,608 scheduled address deliveries without weight change. Without echoes the total was zero. The emitted bit after disconnection can be zero despite a suprathreshold read.

The gains were all one with a threshold of 1/8 here. Changing them to (1/9, 1) in the documented affine alternative can give drives .12320239, .12514354 and .12435036, also producing 010. A constant rival on the threshold can mimic 010 under arbitrarily small observation-specific disturbances. The positive margins we measured for the hard rule give no uniform noise guarantee against that rival.

## Which differences can reach another neuron?

We applied two orders of the same pair of blocks. In the opposite-sign condition one block raises and the other lowers weights. Both blocks are positive in the same-sign control. After conditioning the pivot we used complementary cue access to force selected other contacts to zero. The resulting depletion drives a sequence of reports. Only the number of coactive recipients at the final instant enters the difference. This is a destructive probe. The choice of complementary cues belongs to the experimenter.

* In all 12 intact erasure lives the 4,608 final counts and words agreed with the isolated-contact predictions. Both parity classes at each of h = 1, 4 and 20 gave 40 nonzero differences per three-axis life and 80 per four-axis life.
* All **720** nonzero contrasts survived with the correct sign and size. Sizes one through four occurred 144, 216, 144 and 216 times. There were 432 zero opposite-sign and 1,152 zero same-sign controls.
* In the four-axis family, all 480 positives had matching minima and maxima on the pivot before erasure. Those extrema cannot resolve the order under further matched pivot-only updates, assuming the same intervening payments. Complementary stimulation acts on other cues. The probe does not demonstrate four-way identification from three cues.
* In the dose-matched sham, the same 720 differences were present **before** erasers. All 2,304 final differences vanished, including all same-sign controls. A surviving contact can still produce a nonzero absolute count. Every absolute prediction agreed.

At h = 4 each variant supplies four erasure lives, 1,536 absolute measurements, 768 paired contrasts and 240 expected positives. The before column checks paired state differences immediately before the erasers. A wrong size excludes a complete miss. No opposite-signed recovery occurred.

| Variant | Before errors | Absolute errors | Correct positives | Missed | Wrong size | Spurious |
|---|---:|---:|---:|---:|---:|---:|
| Intact, renamed or reversed, each | 0 | 0 | 240 | 0 | 0 | 0 |
| Frozen or absent echo, each | 240 | 864 | 0 | 240 | 0 | 0 |
| First cue bit instructs | 432 | 856 | 0 | 240 | 0 | 0 |
| Credit exchanged | 289 | 344 | 72 | 20 | 148 | 42 |
| Report disconnected | 0 | 1,008 | 0 | 240 | 0 | 0 |
| Delays dispersed or past inputs removed, each | 0 | 1,008 | 24 | 96 | 120 | 0 |

In acute tests a fresh copy lost delayed inputs before the final query. This changed 468/588 sampled counts and 204/300 sampled erasures, reaching every intact life. Respectively 207 and 15 affected readings were originally one. A phase-7 loss can occur even when just **one** term is required, if it came from an earlier phase-6 report. Complete cuts silenced all recipients. Upstream responses and prior transmissions remained intact. Dense dispersion and removal both failed on all 1,315 count and 936 erasure endpoints requiring more than one spike. Neither variant fired any upper recipient at any time.

## Receipts and limits

| Family | Lives | Tiles | Rows | Mature cue opportunities | Rows with credit | Acute fork points |
|---|---:|---:|---:|---:|---:|---:|
| Counts | 104 | 38,688 | 777,920 | 777,400 | 720,568 | 2,548 |
| Law | 512 | 512 | 15,168 | 12,288 | 10,752 | 512 |
| Exploratory pair | 256 | 256 | 7,328 | 5,888 | 5,152 | 256 |
| Erase | 48 | 18,432 | 474,624 | 474,380 | 436,508 | 1,200 |
| Sham | 12 | 4,608 | 133,632 | 133,532 | 133,532 | 300 |
| Total | 932 | 62,496 | 1,408,672 | 1,403,488 | 1,306,512 | 4,816 |

There were 33–211 cells and 90–310 incoming neural contacts per graph, 33,808,128 primary ticks, 40,023,914 spikes, 4,260,336 address deliveries including frozen contacts, 2,183,709 lower and 186,134 upper overflows before clipping per pass. Only the first h rows lack a predecessor by construction. Negative outcomes at subsequent tile starts can update the preceding tile's pending cues. The last h cues stay unpaid. Repeat, alternate-future and branch checks added 9,136,992 ticks per pass. Acquisition and verification together used 85,890,240 executable ticks.

All 67,968 designated intact phase-6 reads had distance at least 1/8 from threshold in current units. Sixty-five intact lives touched threshold elsewhere. The tested endpoints avoid those ties. The outcomes depend on a restricted synthetic intervention family, precise timing and calibration. The multiple horizons and probes of a given anatomy are paired experiments. Neither the decoder nor the prepared input sequence is a capability of an autonomous agent. Nothing here estimates performance on a natural recording.

We verified all 932 prefixes with changed futures, unchanged replays and two cuts per fork point. An independent observer reconstructed every raster and 11,648 trace blocks from the stimulus and graph laws. Checks covered all 12 recorded fields at the instrumented ports, including every plastic contact. Compact records retain hashes and 4,924 sample windows for the graded traces. Independent multiset enumeration reconstructed the count tables from the observed numbers of recipient spikes. The independent score and both official score files agreed byte for byte. Before recording, a detached test caught a scorer that used the pre-eraser target after sham. [Regression tests](../../tests/test_temporal_study.py) now reject a retained sham contrast and enforce the exact early primary word. No enrolled observations informed that correction.

| Stage | Wall s | CPU s | Maximum resident bytes |
|---|---:|---:|---:|
| Record | 68.63 | 68.33 | 318,324,736 |
| Verify | 63.60 | 63.56 | 429,359,104 |
| Score 1 | 8.40 | 8.39 | 396,607,488 |
| Score 2 | 8.38 | 8.37 | 396,492,800 |

For reproduction use [revision 51c5fd0](https://github.com/arterialist/neuron-model/tree/51c5fd08da89ffb9c5c7b0218a60bb0c40f43730), Python 3.13.12, NumPy 2.4.4, the locked dependencies and compiled sparse extension. Run the [registered commands](TEMPORAL_STUDY.md#interventions-and-audit) from that package, with a separate empty parent for output and single-thread numerical libraries. Then use the later diagnostic, which only needs NumPy and the standard library.

```sh
python /path/to/phase_diagnostic.py /path/to/parent
```

Look for `data`, a single `verify-*`, `score1` and `score2` in that parent. The complete `score.json` contains one entry per life, including the seed or parity, dimension, lag, coverage, counts, cuts, law word, instructor audit or order errors as appropriate. The study manifest SHA-256 was `ce6c4da7304c055e140fbce6860630943293237d1b4ce632ba4b22ff71ac6c5b`. The score SHA-256 was `968d6aeec7e7b0bf3f40b2916f1587b539f1dc1aac373066ad7210226cae298a`. These digests bind source and environment as well as results. Raw files and execution receipts remain outside source control.
