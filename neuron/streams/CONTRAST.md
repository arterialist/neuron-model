# Which side of a synapse should remember the past?

P6 · Mechanism and proposed tests · 17 December 2026 UTC

[PAULA rules](../../RESEARCH_PROTOCOL.md) · [Earlier local comparators](OVERLAP.md) · [Recording contract](../../frontier_lab/event_prediction/STEINMETZ_SPLIT.md)

Imagine a cell that receives a signal and its delayed copy. It learns to predict the next spike. Does it matter whether the comparison with the past occurs on the cue or on the outcome? In the circuit below, both circuits predict future occupancy. Moving the comparison changes which evidence drives the forecast. With outcome subtraction at twice the forecast offset, the interior contrast measures temporal asymmetry. For a cell predicting itself, one delay cancels the entire interior of **every finite binary record** in the outcome contrast. Repeating the experiment with longer records cannot rescue the interior.

This is a prediction about a constructed PAULA circuit. Effects on sorted neural recordings require a separate frozen study. We make no biological identification or performance claim here.

## Motivation and alternatives

* [Sejnowski](https://pubmed.ncbi.nlm.nih.gov/925522/) studied covariance storage. [Song, Miller and Abbott](https://www.nature.com/articles/nn0900_919) modeled competition through spike timing. [Mishra et al.](https://pubmed.ncbi.nlm.nih.gov/27174042/) found a broad and approximately symmetric timing dependence at CA3 recurrent synapses. The signs and time order of induction deserve direct tests. A timing rule need not favor forward transitions.
* [Electrosensory work](https://pmc.ncbi.nlm.nih.gov/articles/PMC46570/) links a motor copy and subsequent sensory input through associative plasticity. [Dopamine physiology](https://www.nature.com/articles/nature14855) identifies a contribution of local inhibitory neurons to subtraction in the mouse ventral tegmental area. These observations motivate delayed and opposing projections. Our binary clock, duplicated contacts and exact four volleys are engineered. The physical neurons studied need not use this coding or schedule.
* [Truccolo et al.](https://pubmed.ncbi.nlm.nih.gov/19966837/) found ensemble history predictive of individual spiking in human and macaque sensorimotor areas. [Okun et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4449271/) found substantial heterogeneity of population coupling. Shared drive and latent states can explain apparent interactions ([Macke et al.](https://proceedings.neurips.cc/paper/2011/hash/7143d7fbadfa4693b9eec507d9d37443-Abstract.html)). [Steinmetz et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6913580/) found widespread action-related signals. Even the sign of a measured lag need not identify the direction of a synaptic connection.
* [Lagged asymmetry](https://pmc.ncbi.nlm.nih.gov/articles/PMC10008060/) and [local time irreversibility](https://pmc.ncbi.nlm.nih.gov/articles/PMC9751845/) have been studied with different observables. The question here is what an actual synaptic pair retains, how a balanced suppression arises and when that difference reaches a spiking recipient. Our signed statistic can miss higher order structure. It gives neither entropy production nor a sufficient test of reversibility.

The earlier PAULA address banks pooled histories with nonnegative overlap. Coarse readouts sometimes erased differences and data efficiency often trailed conventional predictors. Opposing contacts let earlier events subtract from a common memory. This intervention changes the temporal statistic and leaves feature dimensionality and comparator count fixed. It should sometimes hurt. More layers cannot recover the missing time order from the cancelled statistic alone.

## Two timescales

An observation at index $t$ is available only at its closure. One period is 48 PAULA ticks. A binary source $x$ and target $y$ may be the same afferent. Let $h>0$ be the offset to predict and $R>0$ the separation of the two measurements being compared. Negative indices are silent. Each observation pays a matured cue only if $t\ge h$. The number paid including the present is $n=\max(0,t-h+1)$. All sums below use $0\le s<n$ unless stated otherwise. A contact for a comparator at $0<q<1$ stores the tonic term

$$H_q = \tfrac12-q + \sum_s(y_{s+h}-q).$$

A second pair of contacts stores opposite signs of one of two quantities.

$$B_q = \sum_s(x_s-x_{s-R})(y_{s+h}-q),\qquad
D = \sum_s x_s (y_{s+h}-y_{s+h-R}).$$

The same query $z_t=x_t-x_{t-R}$ arrives in both cases. The spike at the read is exactly the inclusive comparison

$$H_q + u^2 z_t V_q \ \ge 0,\qquad V_q=B_q\text{ or }D.$$

Here $u$ is a fixed release strength in $(0,1]$. For cue subtraction the spike compares $q$ with the smoothed frequency whose observations have weights $1+u^2 z_t z_s$. Opposite changes can erase the weight of a specific observation, while matching changes can double it. All weights are nonnegative. Outcome subtraction instead adds $u^2 z_t D$ to the tonic numerator, leaving the exposure $1+n$ alone. Its continuous value may leave the unit interval. Keep this as a separate saturation diagnostic. In both cases the graph emits threshold spikes and passes them on without division, multiplication of stored records, host-side statistics or an additional trained decoder.

## What vanishes at twice the forecast offset

Write $D_{xy}$ for outcome subtraction with cue $x$ and target $y$. At $R=2h$, let $L=\max(0,n-h)$. Reindex the term $x_s y_{s-h}$ by $r=s-h$ and drop the negative prehistory.

$$D_{xy}=\sum_{s=0}^{L-1}(x_s y_{s+h}-y_s x_{s+h})+
\sum_{s=L}^{n-1} x_s y_{s+h}.$$

Three consequences apply to individual records, with no stationarity or independence assumptions.

1. $D_{xx}$ is the final sum alone and lies in $[0,\min(n,h)]$. Both endpoints are attained. The loss of interior evidence holds for periodic, predictable, random and drifting inputs alike.
2. $D_{xy}+D_{yx}$ consists only of the two final sums. The interior is antisymmetric under cue and target exchange. With a nonzero initial history there is also a left boundary to subtract.
3. For self input the raw change from the tonic forecast is at most $u^2\min(n,h)/(n+1)$. This bounds the **analog** step. An arbitrarily small step can cross a comparator whose margin is small enough. A change in the signed weight alone need not change behavior.

Cue subtraction keeps different terms. For example, let $h=1$, $R=2$ and repeat 000111. After startup at the six residues, $x_t-x_{t-2}$ equals $-1,-1,0,1,1,0$. After startup the following outcomes at these residues are $0,0,1,1,1,0$. Hence $B_q$ increases by two per six observations for every threshold. The two mechanisms can have the same number of synapses, instruction events and similar sensory release counts on long records, yet their interior evidence differs by an amount proportional to duration.

## Why a change of sign is possible

Under joint stationarity let $C(k)=\mathrm{Cov}(x_s,y_{s+k})$. With genuine history, expected contrast per example is $b=C(h)-C(h+R)$ on the cue and $d=C(h)-C(h-R)$ on the outcome. For a query the relevant moment is $E[z_t y_{t+h}]=b$. Extend the algebra of the unclamped statistic beyond the finite implementation horizon. If the empirical moments converge to the specified population moments, for instance under joint ergodicity, the unrounded, unclipped forecast is $\mu+gz_t v$, where $\mu=E[y]$, $g=u^2$ and $v=b$ or $d$. Its expected squared loss improvement over the mean equals

$$2g v b-g^2v^2 E[z_t^2].$$

For cue subtraction this is at least $g b^2$ for $0<g\le1$. For outcome subtraction the sign can be wrong. A stationary binary Markov chain with covariance $C(k)=\sigma^2 r^{|k|}$, $0<r<1$, has $b>0$ when both states occur. Here $d<0$ for $0<R<2h$, $d=0$ for $R=2h$ and $d>0$ for $R>2h$. A delayed copy with cross-covariance peaked at $h$ need not have this reversal. Test all three regimes, the delayed copy and the independent null. None of this guarantees that a finite or quantized estimate improves on a strong history model.

## Neural implementation

The graph is fixed at birth. The input supplies one bit per physical channel at phase 0 and a birth pulse once. A recurrent sampler spikes at phase 1. Chains of delayed axons reproduce the unmodified inputs at ages up to $h+R$ with one axonal tick and 47 dendritic ticks per step. A delayed sampler confirms that a tonic cue exists. A missing sample cannot be replaced by treating a zero event as a missing observation.

Write $x=x_s$, $y=y_{s+h}$. In a mature period the older pair $(x',y')$ is $(x_{s-R},y)$ for cue subtraction and $(x,y_{s+h-R})$ for outcome subtraction. For exposure to an instructor with sign $a$ and bit $b$, the local change per unit release is $\eta a(b-q)$. The last line is the only undriven read.

| Receipt phase | Tonic contact | Positive contact | Negative contact | Instructor |
|---:|---:|---:|---:|---|
| 4 | 1 | $x$ | 0 | $+y$ |
| 14 | 0 | 0 | $x$ | $-y$ |
| 24 | 0 | $x'$ | 0 | $-y'$ |
| 34 | 0 | 0 | $x'$ | $+y'$ |
| 38 | 1 | $x_t$ | $x_{t-R}$ | none |

Each entry in the contact columns indicates an axonal spike. The two data contacts each have release $u$, initial weight $1/2$ and fixed offset $-1/2$. The tonic contact releases one and starts at $1/2+\eta(1/2-q)$. A modulator with zero information and unit channel 0 is delivered on all five rows. With instantaneous modulation, unit gain and zero decay a read leaves all weights unchanged. For a positive instructor, ON supplies current +2 and channel 1 equal to $1-q$. OFF supplies current −2 and channel 1 equal to $q$. The opposing instructor reverses the sign of the current while preserving that bit's channel 1. The positive-current contacts start at one with fixed offset one. The negative contacts start at zero with fixed offset −2. Clipping keeps them there.

Use $\eta=2^{-18}$, PAULA `reward_hebb`, unit cooling and integration time, unit propagation, no threshold modulation or retrograde learning. All eight actual incoming ports on a comparator count toward $t_{\rm ref}$ even when silent. The maximum window is eight ticks, below the 10 or 14 ticks to the next possible instruction from the preceding possible discharge. The teacher therefore determines the sign, even before maturity when all three address contacts are silent. Charging a plastic port precedes changing its conductance. On intact schedules at most 36,000 observations move even a signed contact by less than .138 from center at any complete period, with at most one extra increment in between. All teacher currents dominate. The net conductance deviations at read are $\eta H_q,\eta u V_q,-\eta u V_q$. The second factor of $u$ comes from release on reading. The threshold is 1/2.

A coincidence cell at phase 39 transmits only the comparison from phase 38. Equal excitatory projections into two recipients at phase 40 signal at least one eighth and at least half of the bank. A bank uses 8, 16 or 64 uniform midpoint comparators. For $u$ equal to one or one half, computed potentials are on a $2^{-27}$ grid or coarser. With this fan-in and unit integration all partial sums lie in exact binary64 range. Test the delivered currents, startup, signs, margins, ties, disrupted controls, and native and original PAULA trajectories before relying on these identities. A spike originating on the wrong phase, wrong credit, non-neutral query, unsupported horizon, silent bank masquerading as a good forecast, hidden source label or mismatch of a single intact result with its integer audit invalidates the corresponding interpretation.

## Electrical verification contract

The mechanism is [here](contrast.py). [Sixteen Lean checks](../../formal/Paula/Contrast.lean) cover the finite lag reindexing, self and exchange bounds, exposure telescoping, conditional receipt arithmetic, overlap and inequalities for the stated population risk expression. They use exact rational and integer arithmetic. They do not prove schedule delivery or prediction performance. Conditional clamp and teacher endpoint results also appear in [Overlap](../../formal/Paula/Overlap.lean).

Before running the constructed collision below we exercised a short single-channel 000111 tape repeated three times at $h=1$, $R=2$, eight levels and outcome subtraction to inspect port timing. We also compared both reference engines on excluded seed 9371 and profiled on excluded seed 965835. These are implementation checks. No scientific comparisons use those tapes.

Here is an exact unit test of the distinction, derived before executing the paired stimuli. Write each digit for **two forecast offsets** ($2h$ repeated bins). The first $h$ target bits are zero. Present the following three words four times. In each comparison use the same target and one source.

| Input | Repeated word |
|---|---|
| Mature targets $y_{s+h}$ | 0110 |
| First source $x_s$ | 0010 |
| Second source $x_s$ | 1000 |

Append $h$ unpaid source bits, all zero except the last, which is one. Evaluate every prefix and the last immediate decision at $h=1,4,20$ with $R=2h$. There are $n=32h$ mature origins. Whenever a paid source is active the two target bits at separation $R$ agree. Both $D$ values are zero at every completed payment. The tonic terms coincide. Every read margin and every phase-39 report must agree across histories. This applies for the entire observation history, including startup, even when $z$ differs. A recipient with only these reports, identical initial conditions and no side channel lacks the information to distinguish the tapes, no matter how long it remembers them.

At the end $z=1$. For cue subtraction the two signed sums are $+n/4$ and $-n/4$ independently of $q$. The tonic estimate is one half. Predictions are $1/2\pm n/(4(n+1))$ at unit release. Require 48 and 16 simultaneous report spikes out of 64, against 32 and 32 for outcome subtraction. A physical half-bank reader must distinguish the first pair alone. Reversing only the query must exchange the two decisions. Halving release should give 36 and 28. Identical cue ages in the two payments, identical query ages, missing contrast payments and frozen learning must lose the distinction. A cut on the exit to report must silence both recipients without changing the stored states. Silencing one required positive report contact immediately before a 32-spike decision must flip the half-bank reader while a matched cut of an inactive rank must leave it unchanged. Use a fresh copy with all queued events and compare intact branch replay first.

These are deterministic falsifiers on prescribed currents. They have no new random birth parameter, no tunable performance measure and no future target paired to the final query. Identical reports cannot establish identical intracellular histories. Additional component tests use independent binary engineering inputs at seeds 11, 23, 44 and 77, extreme rates, every self word of lengths five and six at offsets one and two respectively and changed suffixes. No engineering example enters the later scoring studies.

### Implementation evidence and limits

The constructed pair produced the required reports and downstream responses at all three offsets. Each electrical control above gave the specified result. For the acute cut at $h=4$ the outgoing currents on the intact, replay, active cut and inactive cut branches were 32, 32, 31 and 32, respectively. The half-bank recipient's threshold was 31.5. The measured contact and full-raster assertions are in [the tests](../../tests/test_contrast.py). The two histories deliberately differ in source inputs and can differ in conductances within a payment. The impossibility result concerns recipients of the reports alone.

The timing defect in `late` is a deliberate failure case outside the bounded calculation. A second, neutral tonic read arrives at phase 2 from the second period onward. Use $q=13/16$, $h=1$, $R=2$, $x=1111$, $y=0110$ and cue subtraction. At the last observation this extra read elicits a spike. The depressive instructor at phase 4 still suppresses firing. Because the last spike is only two ticks old, its own contact potentiates by $13\eta/16$. The same port returns to zero at phase 34. The positive data contact retains a change of $26\eta/16$ while its negative twin retains zero. We measured the transient within the period. End-of-period measurements of the instructor alone would miss it.

Likewise, exponential weighting changes the cancellation result. Give payment $s$ weight $w_s=d^{n-1-s}$ with $0<d<1$. Each matched interior product $x_s x_{s+h}$ at double lag now has coefficient $w_s-w_{s+h}<0$. The terminal sum remains positive or zero. With ones through index $n-1$ followed by $h$ zeros and $n>h$, the net self contrast is negative. This derivation concerns an age-weighted observer. The intact implementation uses equal payments.

Run the following commands from the package with the [stream dependencies](README.md). The differential verifier compares every wired contact and all cells on the specified fixtures to both the Python and native PAULA references. There were 26 comparisons with zero measured discrepancy. The per-fixture checks do not certify new implementations.

```sh
(cd formal && lake build && lake env lean Paula/AuditAxioms.lean)
uv run python formal/verify_contrast.py --controls
uv run python -m pytest tests/test_contrast.py
```
