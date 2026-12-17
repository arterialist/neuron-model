# How many saturated contacts can one threshold cell count?

**Theory and electrical fixture · 17 December 2026 UTC.** This note concerns one threshold on plastic afferents, a fixed stimulation sequence and a downstream neural reader. No enrolled measurement or living preparation is reported. The [protocol](../../RESEARCH_PROTOCOL.md), [overlap mechanism](OVERLAP.md) and [interference study](INTERFERENCE.md) give the background.

## Why a temporal reader?

The [earlier measurements](../../frontier_lab/event_prediction/INTERFERENCE_REPORT.md) used several homologous plastic comparators. Each saw the same contacts with a different threshold. At a single instant a threshold cell can tell whether any of its inputs have been learned, yet fail to distinguish one strong contact from four. Can the memory itself be changed to reveal more, with one fixed threshold and no access to the weights?

There are precedents for the ingredients in different animals. Changes in identified excitatory sensory-to-motor transmission contributed to [habituation in Aplysia](https://pubmed.ncbi.nlm.nih.gov/5416543/). [Anuran auditory midbrain neurons](https://pubmed.ncbi.nlm.nih.gov/12219094/) can be selective for a sequence of particular intervals. Timing and coincident inputs matter in [owl nucleus laminaris](https://pubmed.ncbi.nlm.nih.gov/2213141/). These motivate testing a common afferent intervention followed by delayed excitatory convergence. The equal steps, sharp bounds, perfect synchrony, specific delays and intervention schedule below are engineered. The interval-sensitive cells in frogs have richer response dynamics. We make no claim that any of these organisms implements this assay.

The hypothesis concerns a trade between spatial replication of plastic contacts and time. It predicts both an exact loss of identifiability above a particular load and a causal loss of count information in downstream recipients when successive reports cannot coincide. A static detector, an uncalibrated threshold, a different input on the write than on the read, or an accidental change in the initial supports can all confound that interpretation.

## Capacity theorem

Initially $F$ of $r$ equally weighted contacts are at level $Q$ and the others at zero. Both $r$ and $Q$ are positive integers. The only allowed updates move **all** contacts by a common $+1$ or $-1$, clipped to $[0,Q]$. A neutral observation compares their sum to one fixed positive threshold. Use the inclusive convention. Integer sums let us take the ceiling of the threshold for exact observations. Acquisition begins at the saturated state. The experimenter has no other information about $F$.

**There exists a threshold and a single preset history identifying every $F=0,\ldots,r$ if and only if $r\le Q$. Exactly $r$ observations are necessary and sufficient for a preset history in this range.** The impossibility for $r>Q$ also holds with adaptive choices or repeated copies under the same threshold and allowed updates. A different threshold, selective afferent access, nonidentical gains or jointly restricting admissible values of $F$ changes the question.

### Obstruction from the two extreme distinctions

After any prefix the originally high and low groups occupy integer levels $H\ge L$. The drive in level units is

$$
S_F=rL+(H-L)F.
$$

Each nonconstant observation therefore says $F\ge k$ for exactly one $k\in\{1,\ldots,r\}$. A fixed history needs every such cut to separate adjacent values. Even in an adaptive decision tree each adjacent pair must first differ at some common prefix.

Distinguishing zero from one requires a pair $(H_0,L_0)$ with $rL_0<T\le(r-1)L_0+H_0$. Distinguishing $r-1$ from $r$ requires $(H_1,L_1)$ with $(r-1)H_1+L_1<T\le rH_1$. They need not be reached on the same path. Thus $H_1\ge L_0+1$ and

$$
r-1\le(r-1)(H_1-L_0)<H_0-L_1\le Q .
$$

Hence $r\le Q$. If all readings must remain correct under independent additive drive errors of magnitude at most $\varepsilon$, the same extreme cuts require $2\varepsilon<Q-r+1$. For an adversarial-error decision tree, follow a common possible response of each adjacent pair until their admissible response sets separate. This gives the same necessary condition. When $Q=r$, measuring at half steps achieves every tolerance strictly below half a level.

### Construction

For $r=1$ sample once. For $r=2$ take $T=Q$ and sample before and after one D. The cutoffs are one and two.

For larger $r$ let $s=\lfloor r/2\rfloor$, $m=\lfloor(r-1)/2\rfloor$ and $T=r(m+1)-m$. Write $d=H-L$ for the spread. At $L=m-j$ the cutoff is

$$
k=\left\lceil\frac{rj+r-m}{d}\right\rceil .
$$

* If $r=2s+1$, use $d=s+1$ and $j=0,\ldots,s$. These give all odd cutoffs $2j+1$. Use $d=s$ and $j=0,\ldots,s-1$ for the even cutoffs $2j+2$.
* If $r=2s$, the spread $s$ gives all even cutoffs $2j+2$ for $j=0,\ldots,s-1$. At spread $s+1$ we get $2j+1$ when $2j<s+1$. For any remaining odd cutoff $2i+1$ with $2i\ge s+1$ and $i\le s-1$, use spread $s-1$ and $j=i-1$. The ratio is $2j+1+2i/(s-1)$ with the last term in $(1,2]$. Its ceiling is $2i+1$.

These positions can be visited **in one life**. Reach $(H,L)=(r,m)$, at spread $s+1$. For $Q=r$ apply $m$ U events. For $Q>r$ first apply $Q-s-1$ D events while the low group is clipped at zero, then $m$ U events. A false start in the design calculation tried to lower the high group to $r$ and use that as the clipping boundary. This fails, for instance, at $r=4,Q=9$. Clipping always occurs at the true physical boundary $Q$.

Apply $m$ depressions to scan to low level zero, then one more D to reduce spread to $s$. Increase the low level through $m$. For even $r$ one further spread is needed. When $Q=r$ continue up to $H=Q$ then give one more U and scan back to $L=0$. When $Q>r$ return to $L=0$, give one more D and scan upward through $L=m-1$. The last pass covers all remaining odd cutoffs, which have $j\ge1$. Retain one occurrence of each required cutoff in the prescribed word and stop after the last retained occurrence. Earlier or later visits affect neither the definition of the observations nor their number. Their sum is $F$.

The [integer construction](../../frontier_lab/event_prediction/saturated.py) uses at most $Q+2r$ updates. It minimizes preset observations. In the two implemented cases it also minimizes updates because distinct cutoffs require at least one update between them. A closed-loop decision tree could change the observation cost. No adaptive stimulus controller is used in this experiment.

## What changes if the observations can depend on earlier answers?

At fixed spread $d>0$, the low level can move to any integer between zero and $Q-d$ by simultaneous translations of both levels. Clipping at either endpoint then reduces $d$ by one. Once reduced, spread never increases. A fixed sweep of the diagonals in descending order visits every possible pair. This observation has two useful consequences.

**Measurement can destroy a later comparison.** In a decision tree, a branch has a remaining interval of counts $[i,j]$ and maximum available spread $d$. To split at $k$ choose the largest $d'\le d$ for which some $L$ has $rL+(k-1)d'<T\le rL+kd'$. Taking the largest such spread dominates any smaller choice because it preserves access to every position of smaller spread. The minimum worst-case height is one plus the minimum over feasible splits of the larger child height on $[i,k-1]$ and $[k,j]$ with spread $d'$. A singleton costs zero. An impossible branch has infinite cost.

At $r=Q=7$ the only feasible integer cut thresholds among 1 through 49 are 13, 19, 25, 31 and 37. The respective minimum depths are 5, 4, 4, 4 and 5 by [this finite recurrence](../../frontier_lab/event_prediction/saturated.py). Although three bits can name eight counts, four probes are necessary. For example at $T=25$ the split between 6 and 7 needs $H=4,L=0$. The split between 5 and 6 is possible only at spread at most three. Making the second comparison first destroys the first. Observing the hidden levels, changing the detector or using another preparation would alter this cost.

**The noise limit has an exact finite test.** For each $1\le k\le r$, let $(a,b)=(S_{k-1},S_k)$ range over the pairs at all $H>L$. For every last rejected integer $A\in\{0,\ldots,rQ-1\}$, define $B_k(A)=\max\{b:a\le A\}$, taking zero for an empty set. The robust width is

$$
D=\max\{0,\max_A(\min_k B_k(A)-A)\}.
$$

Guaranteed recovery under arbitrary independent read errors of magnitude at most $\varepsilon$ is possible exactly when $2\varepsilon<D$. For necessity use $A=\lceil T-\varepsilon\rceil-1$. Each adjacent pair must have at least one common prefix whose two possible readings remain disjoint under errors. For sufficiency choose the maximizing $A$, a midpoint between $A$ and the worst accepted integer, and one maximizing position per cutoff on the same sweep. This also handles adaptive tests because the lower bound applies on a shared possible branch and the upper bound is preset. For $r=8,Q=10$, the true width is 2 although the extremes alone give an upper bound of 3. Thus calibrating just the endpoints can overstate tolerance. All rates and updates here are exact. Noise in the **stored weights** propagates differently.

## A PAULA implementation of the two smallest study geometries

The [circuit](temporal_readout.py) uses ordinary PAULA cells throughout. As in [P5b](INTERFERENCE.md), the four binary afferents encode a three-bit cue and an outcome observed now. The horizon $h\in\{1,4,20\}$ specifies which past label is taught by this observation. An initial pulse starts a 24-tick neural oscillator. Every newly activated cue projects to $r=2$ or 4 of at most 18 addresses. All cells use firing cooldown $c=1$, time constant one, fixed thresholds, no retrograde effect or ongoing weight decay. Signed fixed projections and real binary spikes carry the signals.

There is **one** plastic comparator with one address port per contact and two instructor ports. Initial values are declared sixteenths in $[0,1]$, default one half. The rule is `reward_hebb`, $\eta=1/2$. At phase 3 the repeated delayed addresses contribute $M_0=1$ in total. The opponent teacher contributes $M_1=1/2$ with current $+r$ for U or $-r$ for D. With one-tick integration the positive drive is at least $r$ and the negative drive at most zero. Every threshold used lies strictly in between. The previous read is 22 ticks old, beyond $t_{\rm ref}\le20$. An active address takes a clipped step of $+1/4$ or $-1/4$ according to the resulting local spike and learning window. Teacher weights remain at their original bounds. Before any label matures $M_0=0$ on this volley. At phase 5 the new cue reads with $M_1=0$, so no learning occurs. A phase-6 coincidence with a delayed oscillator spike excludes the phase-3 instructor response. This report is the one observable bit.

Take $Q=4$ and a physical comparator threshold of $(T-1/2)/4$. Each row below is a separate anatomy with a fixed threshold. The count assay first saturates the target contacts using the ordinary learning inputs. The initial read follows the last such payment.

| Contacts | $T$ | Further payments | $(H,L)$ at each read | Cutoffs in time order |
|---:|---:|---|---|---|
| 2 | 4 | D | (4,0), (3,0) | 1, 2 |
| 4 | 7 | U D D | (4,0), (4,1), (3,0), (2,0) | 2, 1, 3, 4 |

A cascade of $w-1$ excitatory relays at threshold one half delays the phase-6 report by successive intervals of 24 ticks, each from one axonal tick plus 23 dendritic ticks. The direct report and all relays converge at unit strength on $w$ ordinary threshold cells with thresholds $j+1/2$ for $0\le j<w$. At phase 7 exactly as many recipient cells spike as there were reports over the last $w$ periods, counting pre-birth silence. Use width $w=r$ for the table. The circuit is always active. It receives no count, answer, trial boundary or stage bit. Selecting the final row for measurement is an observer operation. Outside the specified intervention the recipients emit a sliding spike count with no general interpretation as a contact count.

The price includes the relays, recipients, their connections, more stimulation, latency and lost contrast in the memory. The single learnt comparator reduces replicated plastic address ports from $r$ copies to one versus the original count bank. A smaller total graph or a faster measurement does not follow. For arbitrary **unsaturated** states the same thresholds need not recover the sum. A passed count experiment would establish a response to planned stimulation. It would not show that PAULA has discovered or initiates this experiment, inferred its own wiring, or learned the delay line.

### Contrast with the lowest comparator

The same graph with $T=1$ supplies the neutral report at threshold $1/8$ in the [learning-law test](BINARY_IDENTIFICATION.md). It supports a different measurement on a single surviving quarter-grid contact. When all other addressed strengths have been driven to zero, the initial read and the reads after D, DD and DDD give a run of exactly $u$ initial spikes for a surviving level $u$. Four downstream recipients convert the run length into an instantaneous population count. An absent contact and one at level zero give the same signature. Several survivors measure the maximum instead of the sum. This is destructive interrogation.

For an example with selective access, take the parity codes and opposite-order acquisitions in part III of [P5b](../../frontier_lab/event_prediction/INTERFERENCE_STUDY.md). After the two conditioning blocks on $i,j$, depress the opposite rail of $i$ four times and the opposite rail of $j$ four times. Among the addresses of $k$, only those shared by all three cues escape erasure. There is at most one such address on three or four axes. A low-threshold depletion measurement therefore gives exactly its level. Subtracting recipient counts across matched orders should recover the original **difference** in quarter counts. The original nonshared background is lost.

Without those complementary cues, the lowest and highest P5b reports at quarter precision see only whether the maximum exceeds zero or the minimum equals four. Under further $k$-only updates these extrema evolve autonomously, even when a common grant or loss saturates. At four axes there is one $k$ contact in each of the four membership classes relative to $i,j$. The two exclusive contacts bracket the shared one for either sign order, so the extrema agree for both histories. A longer $k$-only continuation cannot reveal this hidden difference through those same two bits. This statement assumes no unmatched pending payments. The opposite-rail intervention depends on explicit complementary geometry and uses extra labels.

## Checks and falsifiers

Frozen learning, removed credit, disrupted timing or identity, and a silenced report are acquisition or transmission controls. Removing all delayed input to the recipients leaves at most one spike there. Extending every relay delay by one tick preserves the upstream reports and separates convergence into phases 7 through $7+w-1$. All $w-1$ higher recipients should then remain silent **throughout**, even when the lowest spikes outside phase 7. Reversing port order at the recipients and renaming addresses with their priors should be inert. A changed upstream trace under a downstream-only intervention would invalidate interpretation. Include short pulses, sustained input, actual margins, dormant contacts, intervening rows, full delay-line content and acute cuts from executable copies in any study.

[Formal checks](../../formal/Paula/TemporalReadout.lean) cover the capacity obstruction and error bound conditional on the extreme comparisons, the two concrete count identities, depletion, and timing. The general sweep, decision-tree and robust-width proofs are above. The [finite tests](../../tests/test_temporal_readout.py) include the failed design case, exhaustive small capacity checks, a changed future, delayed branches and electrical controls. [Differential verification](../../formal/verify_temporal.py) compares the sparse implementation to both Python and NetworkCore across every cell and allocated port on cyclic fixtures outside the experimental codes. The [shared checker](../../formal/verify_persistence.py) requires identical spikes and weights, exact received information, potentials and currents, and state error at most $10^{-11}$. No new primitive, host feedback, plasticity override or change to the reference neuron is used.

```sh
uv run --frozen --extra dev python -m pytest -q tests/test_temporal_readout.py
uv run --frozen python formal/verify_temporal.py --controls
cd formal
lake build
lake env lean Paula/AuditAxioms.lean
```
