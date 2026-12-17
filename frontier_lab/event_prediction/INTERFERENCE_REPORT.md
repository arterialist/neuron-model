# What pairwise learning experiments can miss

**P5b · Synthetic spiking circuits · 17 December 2026 UTC**

Two plastic circuits can transfer learning equally between **every pair** of cues and still disagree completely after a third cue is involved. In a second pair of circuits, report spikes agree for every history containing at most three distinct cues. A history using four cues separates them. These limits apply to the reports and fixed readouts of them, with symmetric starting conditions. Individual address spikes can reveal other information. The difference becomes visible because a synaptic update can run out of room. An independent question is whether another neuron uses that difference. In 528 of 720 order comparisons with distinct final spike counts, neither of two downstream neurons distinguished the two responses.

[Derivation, assumptions and background](../../neuron/streams/INTERFERENCE.md) · [Registration](INTERFERENCE_STUDY.md) · [Circuit](../../neuron/streams/interference.py) · [Offline inversion](incidence.py) · [Lean obligations](../../formal/Paula/Interference.lean) · [Protocol](../../RESEARCH_PROTOCOL.md)

### Reproduce a minimal example on paper

Use the four three-bit words of even parity as addresses in one circuit and the four odd words in another. A cue selects all words with one specified bit. Let k, i, j specify a zero on the first, second, third axis respectively. All three select two addresses each and every pair shares one. Only the even circuit contains 000. Write k high, then i and j low. Query k. An address that stayed high must be 011. Only the even circuit contains it. The expected report is one spike versus zero. Every history restricted to one or two distinct cue identities still gives the same report spikes after matching active addresses by permutation. This argument also covers repeated cue presentations, long histories and readouts selected from earlier common reports within that label budget.

The example changes *which contacts participate together*, keeping the single and pair counts fixed. Below, a different history writes i high then j low and adds a small positive j. Under its faster learning rule the common triple instead gives zero spikes. Which preparation is used matters.

## What the observer could learn

Let Sᵢ contain the r address contacts a comparator uses for cue i. The same pattern recurs on every comparator. A positive or negative payment means the arrival of a current sensory bit together with an earlier cue at the same neuron. In the count experiment four positive payments to an address suffice to put it at one, and four negatives put it at zero. Both its release and its update are local. The bank thresholds are ½, 1½,…,r−½. With anchor i high, then the labels in J low, a read of i has the integer spike count

    F(i,J) = |Sᵢ ∖ ⋃ⱼ∈J Sⱼ|.

The eight-label experiment used r = 2 or 4. It tested every anchor and subsets of the remaining labels through size two or three respectively. The number of **labels** per preparation is distinct from the number of **payments** or the number of **preparations**. The two schedules required 232 and 512 separate preparations per table. The higher order can matter even when the number of active contacts is small.

Consider two different multisets of nonempty cue supports with identical degree r per cue. The smallest number p of distinct labels at which their intersection counts differ is also the minimum number of labels in one distinguishing history for the specified count instrument. It obeys p ≤ min(N, ⌊log₂r⌋+2), where N is the number of cue labels. On fewer labels, inclusion-exclusion matches every nonempty projected membership pattern and hence the histories at the corresponding active contacts up to permutation. At p, the overwrite test leaves only the highest-order differing term. After choosing an anchor, the two multisets agree on every proper marginal of p−1 bits. A nonzero multiplicity difference changes sign on every one-bit flip. This forces at least 2ᵖ⁻² words on each side. The [full argument and prior mathematical work](../../neuron/streams/INTERFERENCE.md#probe-order-theorem) give the domain, sharpness examples and recursive reconstruction algorithm.

### Identification from anonymous spike tables

Each fresh interpreter received only r and a sequence of (anchor, blocked labels, terminal report count). It had no graph, seed, filenames, neural activity history or list of candidate codes. We used algorithmic blinding. The researchers knew the construction. Before comparison to anatomy, we sealed the input and reconstructed outputs of each pass. A subsequent observer checked the raw rasters against the exported measurements. The reconstruction must identify every **nonempty cue support**, including repetitions, up to permutation. It cannot identify silent contacts, synapse names or individual biological neurons.

The decoder recovered the exact multiset on **28/28 intact tables** and **4/4 renamed tables**. These include 16 seeded designs, two per seed, and 12 fixed intact tables at three delays. All 11,904 individual counts for intact and renamed graphs matched F. No decoding result went to a PAULA neuron. The seeded examples were random partitions with fixed degree, without rejection sampling. In the next table each cell lists total columns / distinct supports. The algorithm needed to recover the difference between these numbers.

| Seed | Delay h | r = 2 | r = 4 |
|---:|---:|---:|---:|
| 11 | 1 | 7 / 7 | 13 / 13 |
| 23 | 4 | 4 / 4 | 15 / 12 |
| 44 | 20 | 6 / 6 | 12 / 12 |
| 77 | 1 | 6 / 5 | 12 / 10 |
| 101 | 4 | 5 / 5 | 8 / 8 |
| 131 | 20 | 4 / 4 | 13 / 11 |
| 157 | 1 | 5 / 5 | 9 / 7 |
| 193 | 4 | 5 / 5 | 14 / 13 |

All six tables with repeated supports were recovered. The eight seed pairs were the independent randomized units. The parity replicas, placements of labels, delays and control conditions are structured comparisons. These finite counts have no population confidence interpretation.

| Fixed parity pair | One label | Two | Three | Four |
|---|---:|---:|---:|---:|
| r = 2, differing terminal counts | 0/8 | 0/56 | 48/168 | outside schedule |
| r = 4, differing terminal counts | 0/8 | 0/56 | 0/168 | 64/280 |

The result held separately at h=1,4,20 and under simultaneous renaming at h=4. Every difference in this table changed the neuron detecting any report. None changed the neuron requiring all reports. The low-order equality is supported by the derivation above. The finite measurements alone cannot establish equality for arbitrary future histories.

### What broke the readout?

For four fixed graphs per intervention at h=4, compare to the same graph given the same history with no intervention. The five disruptive conditions each gave four strict rejections. None returned an alternate valid code.

| Intervention | Changed counts | Unchanged counts | Tables recovered |
|---|---:|---:|---:|
| Reverse the address names on both pathways | 0 | 1,488 | 4/4 |
| Freeze the plastic contacts | 1,040 | 448 | 0/4 |
| Remove delayed excitation to addresses | 1,040 | 448 | 0/4 |
| Cut evidence transmission to reports | 976 | 512 | 0/4 |
| Exchange only delayed identities 0 and 1 | 344 | 1,144 | 0/4 |
| Supply the current first cue bit as instructor | 1,016 | 472 | 0/4 |

Freezing and removing the echo each left the output at r/2. Those interventions differ at the synapses. The latter had zero mature address receipts, versus 65,792 active addresses in frozen, summed over samples before fan-out to comparators. Severance gave zero reporting spikes and preserved all upstream spiking and the five sampled evidence port histories. Neither the delayed swap nor the instructor substitution is a random null. For instance, the swap leaves many labels untouched. Each nevertheless invalidated the positive overwrite for at least one anchor.

We separately changed one top-layer count in each intact table and separately removed the first d−1 entries where d=3 or 4. All 56 damaged copies failed strict measurement or reconstruction. A diagnostic based on disjoint paths around a coverage square restored 28/28 single-error tables and 28/28 erased tables with the exact changes identified. Nothing was repaired in the acquired data. For e scalar errors and u known erasures the guarantee needs 2e+u<d. The detached analytical example converted one valid table to another with 3 or 4 changed entries when the column budget could change. At matched column budgets of 9 and 15, respectively, 6 and 8 changed entries sufficed. Both alternatives passed consistency. A correlated disturbance can therefore be indistinguishable from a real different code.

## Change only the step size

The [earlier transfer study](OVERLAP_REPORT.md) concerned measurements before any address increment was truncated. With no address clipping, additive updates make the current a sum over pairwise overlaps. This imposes an exact limit on inference. Two circuits with the same pairwise counts can have identical reports even while the underlying synaptic histories differ.

Comparator j used q=(j+½)/B with B=16 or 64 to set the update asymmetry. For a step η=2⁻¹⁸ or ¼, address changes before clipping were η(1−q) and −ηq. A separate instructor dominates the write phase. At a neutral read the comparator fired when summed address input reached r/2+δ. Here δ was zero or, for the perturbed fast banks, ±1/(16B). Clipped counts have no calibrated probability interpretation. At zero perturbation, `linear` and `fast` share the same initial address weights ½+2⁻¹⁸(½−q). Only the step changes. The `fast_prior` check also changes the initial slope to ¼. The experimenter supplies four sensory bits and one birth spike. The 24-tick sampler, delays, teacher, multipoint writes, comparator bank, reports and both readers are in a single PAULA graph.

All 480 linear histories stayed free of address clipping. Across the 240 pairs with the same inputs and opposite parities, every report and both reader histories agreed, bit for bit. Each of 96 paired order reversals gave the same complete terminal report vector. Neither code could be identified from those reports given equal prior odds. This conclusion applies under the specified observation restriction. A different observer with access to individual active addresses could readily distinguish the graphs.

A full block was 8B payments of one sign to one label. In the three-axis order test we wrote i high, then j low, then added one positive j. We compared to the reversed full blocks with the same final positive. The one extra payment keeps the contrast off the comparator threshold. In each pair, k was the queried label on a third axis.

| Both fast variants, all perturbations | Pairs | Forward count | Reverse count | Difference |
|---|---:|---:|---:|---:|
| Single triple contact | 288 | 0 | B | B |
| Three separate pair contacts | 288 | B | B | 0 |

In a second experiment we first wrote k low and i high, wrote the intermediate cue low if there was one, then wrote the last cue high with one final negative payment to that cue. The decisive address must agree with k and i and disagree with all the other selected labels. The 576 three-axis and 1,152 four-axis preparations in the fast banks all agreed with the predicted all-or-none count, 864 each way. Both downstream cells distinguished the extreme responses. Across all 2,880 fast tests the minimum final margin was 1/512 at zero perturbation and 1/1,024 across either perturbation sign. We measured margins at the final neutral read. Internal reads need not be free of threshold equalities.

The increased step cannot uncover a missing dimension. In 792 additional cases the histories omitted an axis and used every label chosen on the remaining axes. **Each** preparation truncated some increments. All 396 parity pairs still produced identical spiking histories at the reporters and both readers. Large updates alone are insufficient. The set of cues that the experiment combines matters too.

## An order effect alone is ambiguous

We compared equal doses in two orders, i positive last against j negative last. Both arms receive n pulses on each cue. A third label k reads the result. Its starting address values x were set by four earlier payments, with all negative, alternating positive and negative, or all positive outcomes. The comparison used 4r reporters that together resolve quarters. Let v count addresses in all three cues. These are the entire observed dose curves, also obtained from the bounded-step derivation.

| Initial x | n = 1 | n = 2 | n = 3 | n = 4 |
|---|---:|---:|---:|---:|
| 0 | v | 2v | 3v | 4v |
| ½ | 0 | 0 | 2v | 4v |
| 1 | v | 2v | 3v | 4v |

A fixed-rate alternative can also give an order effect. Suppose positive and negative updates are w+α(1−w) and (1−β)w with both rates in [0,1]. For each shared contact the analog order effect is [1−(1−α)ⁿ][1−(1−β)ⁿ], independent of x. Rounding a fixed difference at quarter precision can change the observed order contrast by at most one spike between initial conditions. At n=2 there were 144 endpoint versus middle comparisons with v=1. **All 144 differed by two spikes.** The other 48 had v=0 and zero change. This rules out the specified affine rival under the fixed-contact and observation assumptions. Changing rates, metaplasticity, drift and an unknown readout remain open alternatives.

All 1,152 comparisons of two same-sign blocks had zero final contrast. For opposite signs the raw counts matched the predictions on 1,152/1,152 pairs. A cell requiring any report and a cell requiring every report could lose most of this signal.

| Axes | Opposite pairs | Counts differed | Any changed | All changed | Neither changed among unequal pairs |
|---:|---:|---:|---:|---:|---:|
| 3 | 576 | 240 | 96 | 96 | 48 |
| 4 | 576 | 480 | 0 | 0 | 480 |

In four axes this assay interrogates only the first three. The selected triple always has one shared contact, whichever parity is used. The contrast tests the update rule and contains no evidence of a four-way difference. Every unequal pair here had two intermediate counts. Definitions at the two extremes hid all 480 changes. Checking a learner's numerical prediction and checking whether a recipient can act on it are different experiments.

## Verification, cost and limitations

The [registration](INTERFERENCE_STUDY.md) was corrected before any study designs were drawn. The initial arithmetic counted the same intact h=4 parity conditions twice. The unique conditions remained the same. Prior algebra, parity projections, distance calculations and predictions were known. Electrical development used separate ring and common/private fixtures. Before enrollment a reviewer identified gaps in an early numerical summary reader, handling of malformed alternate reconstructions and comparison of equal counts with different vectors. The corrected code passed the modified-record tests. The [freeze](https://github.com/arterialist/neuron-model/tree/58b991e61fd60dcd0c8f92c68d66a04b2e100d8d) came after that work. No registered result was used to change the circuit, thresholds or stimuli.

| Family | Preparations | Nominal pairs | Ticks | Spikes | Internal receipts |
|---|---:|---:|---:|---:|---:|
| Inversion and controls | 19,344 | 246,272 | 8,642,496 | 10,124,438 | 26,947,005 |
| Reversal | 1,344 | 861,504 | 20,944,896 | 91,100,512 | 412,412,848 |
| Surviving address | 2,016 | 2,367,456 | 57,222,144 | 271,544,608 | 1,527,482,048 |
| Omitted axis | 792 | 108,504 | 2,762,496 | 5,539,752 | 19,579,824 |
| Equal doses | 4,608 | 41,472 | 1,916,928 | 3,202,992 | 11,486,688 |
| **Total** | **28,104** | **3,625,208** | **91,488,960** | **381,512,302** | **1,997,908,413** |

Delay 1 accounted for 6,640 preparations, delay 4 for 15,568 and delay 20 for 5,896. Nominal paired rows need not produce a plastic event. Across conditions there were 11,190,000 active credit addresses, 180,201,744 comparator reads and 257,439 equalities to threshold at those reads. Equality fires. There were 215,793,684 negative and 234,092,632 positive truncated address increments across all contacts and comparators. Repeated attempts at an already saturated weight count again. The early teacher can fire without an activated address. We counted internal axonal receipts at active and zero-weight synapses, excluding undelivered final releases. Graphs ranged from 34 to 318 cells and from 97 to 1,161 internal contacts.

Each trial saw m cues then h copies of the query label, with h initial zeros then the m outcomes. The first sample contained one birth impulse. A phase-3 update precedes a phase-5 read, phase-6 reports and phase-7 decisions. No terminal query received its own outcome. The [acquisition check](interference_certificate.py) compared every cell at every tick against independently synthesized spike rasters and a 2⁻²⁵ integer grid for weights. It checked all twelve graded fields on eight physical ports. We retained spike data, inputs, contacts, raw event excerpts, counts and hashes. Full graded trajectories require deterministic regeneration. [Readback](interference_record.py) used the actual active contacts and a second calculation based on runs of identical signed increments.

We verified unchanged replay, then repeated anonymous inversion and analysis twice. Both score files were byte-identical. There were zero failures across the 31 families of registered checks. An independent audit reconstructed every spike and all eight sampled ports' graded hashes and inverted the tables separately by assigning labeled slots subject to the observed constraints. These tests establish a controlled result under exact inputs, timing, local dynamics and calibrated readout. They do not establish the rule used in living tissue, a general forecasting improvement or the identification of individual synapses from behavior.

The system was macOS arm64 with Python 3.13.12 and NumPy 2.4.4. Single-thread acquisition used 180.16 s wall, 177.37 s CPU and peak RSS 448,118,784 bytes. Verification used 153.20 s wall, 152.59 s CPU and peak RSS 374,276,096 bytes. These process-level measurements include startup. The two complete scoring passes took 41.19 and 43.07 s wall. Other work shared this machine. The second acquisition checks reproducibility only.

## Reproduction

From the core repository, use a fresh directory for every verification pair. The locked implementation includes both the raw checks and score generation.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
echo "$work"
git archive 58b991e61fd60dcd0c8f92c68d66a04b2e100d8d | tar -xf - -C "$work"
cd "$work"
uv sync --locked --python 3.13.12
export PYTHONPATH="$PWD"
py="$PWD/.venv/bin/python"
"$py" -m frontier_lab.event_prediction.interference_study data
"$py" -m frontier_lab.event_prediction.interference_study data --verify
cmp data/manifest.json verify-*/manifest.json
cmp data/order.jsonl verify-*/order.jsonl
for i in 1 2
do
    "$py" -m frontier_lab.event_prediction.interference_export "anon$i" --export data verify-*/
    "$py" -m frontier_lab.event_prediction.interference_export "anon$i"
done
diff -rq anon1 anon2
for i in 1 2
do
    "$py" -m frontier_lab.event_prediction.interference_score data verify-*/ "anon$i" "score$i.json"
done
cmp score1.json score2.json
```

SHA-256 receipts, including the separately sealed export and inversion, follow. Rebuilt binaries and dependencies may give different provenance hashes. Compare observed arrays and outcomes separately across platforms.

```text
24d1f776211ca869a07c32730752fd81c41feeb3b7b5cbbc9830a7716eff4191  native extension
250d7b920ec951e13743ed574f917d8a42b750bf22289d3d19a8137003aa6618  plan.json
67dc443d387f32d53c4f7fb54f0a3ee337d990f5563a6fb900f0ffaf80e52322  manifest.json
8c9650864f24960460fbad0e0643dfd8a7b3621f8407e4425d7b8b3587aeaded  observed.json
e68d00d18e38035c1e6256a08d80fb991bff50623df66abadb4748ebaac3dda8  inferred.json
2ddaca36feb18dc43ea69980cb4646e20846db38cb3be019487615d58e2ae0b3  score1.json and score2.json
```
