# When should a downstream synapse learn from a changing code?

D1 · Mechanism · 17 December 2026 UTC

[Shared constraints](../../RESEARCH_PROTOCOL.md) · [Wiring](hierarchy.py) · [Neuron equations](../neuron.py)

A cortex teaching its own lower areas creates a timing problem. Suppose local plasticity changes the pattern an upstream population produces for an event. The next population could learn from the pattern it originally received, or from a second discharge after the change. Both populations can receive exactly the same distal signal and use the same number of axons, updates and clock ticks. **Does updating on the new pattern help a later decision?**

The question cuts across conditioning, prediction, transfer and continual learning. It distinguishes three claims that require different tests.

1. **Assignment of credit.** Does event-specific feedback about a later observation reach an earlier site, alter its synapses and improve future performance through those synapses? Neural sensitivity alone only establishes modulation.
2. **Accessibility.** Does the pattern still drive the neurons that learned it? Measuring drift as an average distance, a linear probe or a participation ratio ignores which particular contacts read the changes.
3. **Depth.** Does another plastic processing stage improve generalization after accounting for parameter count, time, memory, activity and shallower alternatives? A deep network might beat every lesion of itself and still lose to a shallower one.

The motivating [PAULA work](https://github.com/arterialist/neuron-model/tree/f609621/frontier_lab) spans temporal perception, interference and compositional memory. The older depth screens changed anatomical widths, feature access and type of supervision. Some used recording-wide normalization and learned readouts outside the spike graph. Treat those results as questions for a new experiment. The mechanism below makes no claim of a benchmark improvement.

## Biological evidence and nearby models

* [Larkum and colleagues](https://pubmed.ncbi.nlm.nih.gov/15115747/) found interactions of distal input and spikes in rat layer 5 pyramidal neurons. [A longitudinal mouse study](https://pubmed.ncbi.nlm.nih.gov/39727300/) found changes in tuft selectivity with tactile learning. [Payeur and colleagues](https://pubmed.ncbi.nlm.nih.gov/33986551/) modeled hierarchical coordination by bursts. Here separate PAULA interneurons represent two polarities of a distal event. An earlier discharge lowers the additional excitation needed for **either** polarity. This is a functional hypothesis about coincidence. No anatomical model of calcium or dendritic segments is implied.
* [Ulanovsky and colleagues](https://www.nature.com/articles/nn1032) found stimulus-specific adaptation in cat auditory cortex. [Olsen and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC2866644/) studied lateral inhibition in fly olfaction. [Hige and colleagues](https://pubmed.ncbi.nlm.nih.gov/26637800/) linked overlap of sparse representations with generalization and specificity of reinforcement in the fly mushroom body. These studies motivate testing local suppression, shared inputs and selective reinforcement. Exact one-sample suppression, balanced opponent contacts and random distal signs are engineered assumptions.
* [Yagishita and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC4225776/) showed timing sensitivity of dopamine action on spines. [Visual reactivation in humans](https://pmc.ncbi.nlm.nih.gov/articles/PMC4946592/) motivates asking whether a later response contributes to learning. Our timings specify a PAULA clock. They carry no conversion to biological milliseconds. We use an additional within-event presentation via fixed delays. We count it as computation.
* [Rule and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC7392606/) quantified the implications of drift for fixed and adapting readouts. [Rule and O'Leary](https://pmc.ncbi.nlm.nih.gov/articles/PMC8851551/) modeled compensation for changing inputs. [Song and colleagues](https://www.nature.com/articles/s41593-023-01514-1) studied changing activity before plasticity. Here **upstream plasticity has already occurred** at the new discharge. We vary which of two emissions reaches one downstream synapse during induction. A second message can improve immediate recognition for purely algebraic reasons, even when it contains no useful information about the world.
* [Random feedback alignment](https://www.nature.com/articles/ncomms13276), [direct projected targets](https://pmc.ncbi.nlm.nih.gov/articles/PMC7902857/), [contrastive Hebbian learning with random feedback](https://www.sciencedirect.com/science/article/pii/S089360801930019X) and [input modulation](https://proceedings.mlr.press/v162/dellaferrera22a.html) give additional alternatives. A random fixed return tract can relay the identity of an observed stimulus. Any benefit needs comparison to direct projections, including an assessment of how much the local activity gate actually changes.

## What reaches a synapse

One broadcast at birth starts a neural oscillator. All subsequent emissions, delayed signals, activations and plasticity occur in one PAULA graph. The punctual stimulus schedule has period 56. Time 0 is the sample spike one tick after birth. A prompt appears at 0. A second observation arrives at 16, even at the largest depth strictly after the possible behavioral report at 15. Relative to this origin, a paired sample can be followed by a different sample at 56. No code path resets the state.

An outcome can consist of observed bits. For a supervised association experiment it can instead be a token activating a random fixed assembly. A zero token bank marks the absence of a paired stimulus. A distinct always-observed configuration treats a silent sensory frame as observed silence. The latter gets its validity spike from the clock. Neither mode supplies externally computed errors. Evaluate supervision, pairing and sensing separately. The optional behavioral recipient listens only to predictions. Equal-weight axons convey matches to each innate token assembly. An all-pairs [neural competition](competition.py) emits one winning spike, with ties favoring the larger anatomical index. No learned weight is copied into those contacts.

Let $Y_t$ be a cell's actual observed bit on trial $t$. A pair of sensory neurons responds to its onset or offset relative to the preceding observation, using one delayed collateral. With two valid observations their signed discharge is $d=Y_t-Y_{t-1}$. If either observation is missing the two cells are silent. The first trial has no prior observation. The raw conditioning control uses $2Y_t-1$ on the same valid pairs. **Neither input comes from the terminal prediction.** A correctly anticipated transition can drive induction and an incorrect prediction of a repetition need not drive any induction.

This distinction matters for strict local learning. We rejected an earlier design before running it. Its update on the old input was exactly a box-constrained perceptron step with a mistake trigger. The present mechanism uses no loss, derivatives, error transport, optimizer or mistake signal. It is activity-dependent association with a sensory transition. For stationary unmodified inputs the mean unclipped terminal old-pattern update is proportional to $E[x_t Y_t]-E[x_t Y_{t-1}]$. Independent pairs reduce this to a covariance. In a correlated stream it can vanish or change sign. The expression need not describe the evolving hidden layers.

Other areas receive signed releases from the **adjacent** higher area. Each cell samples $k_b$ of those cells with independent innate signs, unrelated to any learned forward weight. Their summed signed input $B$ reaches one distal relay and $-B$ reaches another. The principal cell’s early discharge $O$ adds one unit to **both**. For integer quorum $q\ge2$,

$$d=\mathbf{1}[B+O\ge q]-\mathbf{1}[-B+O\ge q].$$

An informative pulse must traverse one such physical link per area. The two events are exclusive. The earlier spike can only affect a return when $|B|=q-1$. Count such opportunities and examine the loss from severing that collateral. If none occur, a distributed target projection suffices to explain the transmission. Distal polarity alone need not point in a direction useful to a receiving cell. No weight transport, learned feedback symmetry or correct decomposition of causes is assumed.

## Induction

| Event in area $l$ starting at zero | Relative tick |
|---|---:|
| Query from early discharges | $3+3l$ |
| ON or OFF announcement to recipients | Query plus one |
| Distal event, where $L$ counts all plastic areas | $18+L-1-l$ |
| First write $W$ | $24+8l$ |
| Opposite write | $W+4$ |
| Re-elicited response to the same prompt | $W+5$ |
| Second ON or OFF announcement | $W+6$ |

The last area is a plastic prediction population. Thus one to three preceding hidden areas mean $L=2$ to $4$. A single-area circuit tests direct association. Distal discharges settle before any writes. Receipt timing and movement of the lower cells follow the same schedule for both choices of input age. Fixed conduction delays select the older or re-elicited announcement. The first area receives the same prompt in both cases. Each recipient still reads the early and re-elicited pattern on their respective queries. Axonal relays supply a full input once at each read and one polarity at a time during writes. They carry no externally stored example.

One neuron receives $k$ input pairs. Positive and negative rails have conductances $1/2+a_i$ and $1/2-a_i$, with constitutive component $-1/2$ each. A single active rail gives current $a_i x_i$ with $x_i\in\{-1,1\}$. The separate fixed components allow the net contact to change sign. Do not infer Dale compliance. The cooldown, membrane and release constants are one. The two thresholds equal $1/1024$ at rest. During reads $(M_0,M_1)=(0,-1)$. Immediate neuromodulation, zero linear decay and unit sensitivity make the Hebbian factor zero. Basal current uses the pre-update conductance. It is bounded by $k/2\le512$. Each announcement uses a phase-specific coincidence relay so that forced discharges cannot reach the next query by that route.

At writes the tonic modulator $M_0=1$ raises both thresholds by $k/2+1$. With $2k+8$ anatomical inputs, setting the existing $w_{\rm tref,0}=-(2k+8)$ reduces the learning window to its lower limit of two ticks. This changes no firing cooldown. Without a distal event the gain remains zero. With an event, both receipts get $M_1=1$. A positive instruction additionally drives a unit release through an upper-bound conductance of one with fixed component $k+1$. Even the most inhibitory basal current leaves a suprathreshold drive. At large $k$ voltage can clamp to 1,000 before firing, which preserves the sign. A negative instruction has zero information release. It leaves the unit silent. Four ticks exceed the shortened window. Thus the direction is positive on the forced spike and negative on silence. The preceding query is also outside that window. The instructor contact stays pinned. A second receipt on the complementary port uses the opposite instruction.

For fixed gain $0<\eta\le1/2$, after both payments the conductances are again complementary. With $P$ clipping to $[-1/2,1/2]$ and $u$ the pattern received at the first write,

$$a_i^{\rm next}=P(a_i+\eta\,d\,u_i).$$

This is a conditional consequence of the original local neuronal rule. The implementation never calculates a vector update. The long-window intervention disables the shortening and can break complementarity. Test actual conductances there. The one-sample-shift intervention delays incoming activity without delaying local excitability. It can continue writing after paired stimuli stop for up to one observation per feedback edge. Honor that washout when evaluating. A separate physical cut omits the signed feedback axons. Reversing every random sign produces another possible anatomy and tests sensitivity to a particular draw.

## What an immediate improvement can and cannot establish

Consider **one** common receiving neuron with identical starting conductances, nonzero fixed $d$, identical surrounding activity and a common subsequent query $r$. Let $x$ denote the original pattern and $v$ the one emitted after upstream plasticity. Compare training on $v$ with training on $x$ at this neuron. Each changed pair has available swing

$$c_i=P(a_i+\eta)-P(a_i-\eta),\qquad \eta\le c_i\le 2\eta.$$

The exact difference in signed query current is

$$d\,[I_{\rm new}(r)-I_{\rm old}(r)] = \sum_{i:x_i\ne v_i} c_i v_i r_i.$$

The right side is positive on $r=v$ whenever any addressed bit changed. It is negative on $r=x$. On a different example its sign depends on whether more than half of the changed **swing** agrees with the revised pattern. Without clipping, on $r=v$ the original write alone changes signed drive by $\eta(k-2m)$, where $m$ contacts changed. The revised write changes it by $\eta k$. At more than half turnover even the direction of the older write is wrong for the immediate revisit. This holds with meaningless sensory assignments as well. To affect behavior, a margin still has to cross a threshold in a cell that drives a behavioral recipient.

Changing multiple projections can change the patterns on which we compare responses. In that case these are separate effects. For branch weights $a^A,a^B$ and subsequent input patterns $r^A,r^B$,

$$a^B\cdot r^B-a^A\cdot r^A=(a^B-a^A)\cdot r^A+a^B\cdot(r^B-r^A).$$

Exchange the reference branch as a sensitivity check. The second term can change the conclusion. A teaching effect, a changed response, a correctly predicted sensory event and a gain in generalization each require their own evidence.

## A silent dependency in an active feedback tract

A cell's own earlier response can affect a distal event **if and only if** $|B|=q-1$. It must actually have fired for removing its collateral to matter. Strong feedback and frequent induction can thus coexist with no causal role for the earlier activity. This is a discrete threshold effect. See [Rohlf and Bornholdt](https://www.itp.uni-bremen.de/complex/pdf/physa10245.pdf) on propagation of perturbations in random threshold networks. Differentiated-input association also has [prior work](https://pubmed.ncbi.nlm.nih.gov/16764508/).

Suppose successive token assemblies have the same number of active cells. The number of changed positions is twice their common size minus twice the intersection. With **all** terminal return sources connected, every nonzero contribution is ±1, so $B$ is even for every setting of the innate signs. At quorum two, the earlier spike cannot influence this local induction. This obstruction persists for arbitrary valid stimulus histories and across missing pairs. It requires equal-size inputs, unit magnitudes, a unit susceptibility and that particular quorum. Other layers need not receive an even count of active returns.

With $m$ changing positions among $N$ sources and $k_b$ contacts sampled uniformly without replacement, the number of addressed changes $J$ is hypergeometric. Under independent fair anatomical signs at the top return tract, conditional on $J=j$,

$$P(|B|=q-1 \mid J=j)=2^{1-j}{j\choose(j+q-1)/2}.$$

A nonintegral or inaccessible index gives zero. In the special case $q=2$ with two changing positions, **exactly one** must be addressed. The probability is $2k_b(N-k_b)/(N(N-1))$. It peaks around half coverage. More innervation can eliminate a dependence entirely. These probabilities describe draws of anatomy. A single animal or model reuses its anatomy. Do not treat its outcomes as independent draws, or multiply by an independent firing rate without checking that assumption.

The [electrical witness](../../tests/test_hierarchy.py) uses one afferent pair in a hidden population and two terminal cells with identity sensory coding. Its prompts and token order deliberately exercise specified states. Across seeds 11, 23, 44 and 77, deleting the basal collateral with the full return tract changes no spike on that history. Cutting one of the two **source bundles** (four signed connections) leaves $B=-1$ in the constructed event. The basal spike now admits depression. Revisit current becomes $-1/8$ compared to $+1/8$ with the additional basal cut. The following token-free presentation recalls the first token when its recipient learned on the original pattern. Learning on the re-elicited pattern restores recall of the second. Removing basal gating also restores it. This result gives no evidence that a local gate improves a task.

## Tracking the effect over time

When only the final projection switches input age, the terminal prediction has no axonal path back to the earlier areas in this feedforward experiment. All earlier requests, both versions of the inputs and the terminal induction signals therefore remain common throughout a fixed external history. This stops being true if an action changes subsequent input, or if the final prediction itself generates feedback.

Let the two pre-write conductances be $a,b$ for old and new timing. The difference after one pair is $P(b+\eta d v)-P(a+\eta d x)$. Insert $P(a+\eta d v)$ between the terms. The second difference is the single-payment effect at the common old weight. The first is the old discrepancy multiplied by a factor between zero and one, since clipping is monotone and nonexpansive. To identify a causal effect, replace the timing of one payment on a copied history and hold future signs and presynaptic events fixed. The effect survives exactly until those contact trajectories coalesce. A factor calculated on two independently evolving histories cannot identify the lifetime of one memory without the matched substitution. Check actual decisions and response margins separately.

For a scalar previous-bit cue $x=2Y_{t-1}-1$, the incoming change always pays $d x=-1$ on switches and zero on repetitions. Starting at zero centered weight it pushes the weight negative even if repetitions dominate. Thus persistence is an essential control. Signed sensory induction does not automatically learn to forecast occupancy.
