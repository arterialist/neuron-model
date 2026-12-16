# A PAULA synapse can forecast and learn from its next activation

## Scientific question

If evoking a prediction changes its synapse, what does repeated recall do to the probability encoded there? One test changes the number of intervening reads while holding the number and order of outcomes fixed. With ordinary activity-dependent decay the prediction should shrink. With the compensation below the trajectory after each outcome should be independent of that number. A response before an outcome and a correct update after it are separate tests.

Electric fish use temporally structured corollary discharges for sensory prediction. The timing of paired presynaptic and postsynaptic activity matters for plasticity in the electrosensory lobe ([Kennedy et al.](https://www.nature.com/articles/nn.3650), [Bell et al.](https://www.nature.com/articles/387278a0)). This motivates a relay with two delays. In PAULA the second release substitutes for a biochemical [eligibility trace](https://pmc.ncbi.nlm.nih.gov/articles/PMC6079224/). PAULA uses an excitatory association here. The fish study describes anti-Hebbian learning.

Repeated presynaptic activation can depress [Aplysia sensorimotor synapses](https://pmc.ncbi.nlm.nih.gov/articles/PMC6793516/). That finding motivates separating evoked changes from elapsed time. It does not imply this decay law or its postsynaptic locus in animals. The model predicts that samples probing a memory with zero Hebbian drive can bias the estimate of its retention. This is a hypothesis about a class of model rules. Biological depression, extinction and memory reconsolidation need distinct experiments.

## Local derivation

A cue cell activates a relay via a short and a long dendritic path. Both spikes from the relay reach **one** plastic contact with unit information and unit channel-0 modulator. The other contact carries only the binary outcome y in channel 1. With gamma zero, kappa one and no other input, M = (1,0) on a read and (1,y) on the later activation. The local Hebbian gain is max(0,1 + M1 − M0).

Let w be the pre-read weight, 0 < η ≤ 1 and 0 ≤ a = 1 − ηρ ≤ 1. There is no passive decay. For weights in [0,1] a read maps w to aw regardless of the postsynaptic direction. For r reads, followed by one echo, the new weight is

    w' = clip(a^(r+1) w + η y, 0, 1).

If a positive outcome coincides with a spike, the direction is positive. A fixed conductance of 1/16 makes this possible even at w = 0. At read time bank j has threshold 1/16 + (j+1/2)/B. At outcome 1 the threshold becomes 1/32. Unit membrane time constant, unit cooling time and no delay at the plastic port ensure that postsynaptic firing occurs on receipt. If y = 0 the Hebbian factor vanishes regardless of the spike. Efficacy changes on receipt, after the old conductance has entered the dendrite.

Choose ρ = [1 − (1 − η)^(1/(r+1))] / η. Then w' = (1 − η) w + ηy and the clamp is inactive. The default η = 31/256 and r = 1 give a = 15/16 and ρ = 16/31. The [Lean proof](../../formal/Paula/Doublet.lean) is over rational numbers given exact compensation. Floating point roots for other r are approximations. A forecast is a bank of B threshold crossings, so its spike fraction is a rounded conditional moving average. An analytic estimator with identical exposure history and rounding should tie it. The synapses in the bank are redundant copies. No general advantage in statistical efficiency or learning of the encoding is implied.

## Timing and assumptions

The temporal example uses a birth spike once and raw binary events every eight ticks by default. Its signed immediate and delayed receptor inputs distinguish onset, offset and the two sustained states. This is a hardwired two-sample context inspired by [transient and sustained retinal responses](https://pmc.ncbi.nlm.nih.gov/articles/PMC6772807/) and [adaptation to correlations](https://www.nature.com/articles/nature03689). It does not model retinal biophysics. The recurrent sampler supplies a bias. The first context uses zero prehistory. No feedback from scores or labels enters the network.

| Relative tick | Neural event |
|---|---|
| 0 | Receptor sample |
| 1 | Recurrent sampler and teaching relay for the preceding pair |
| 2 | One temporal context per channel, preceding echo paired with current sample |
| 3 | Early presynaptic relay spike |
| 4 | Plastic port receives a read |
| 5 | Forecast reaches the output neurons |
| 8 | Next receptor sample |
| 9 | Late relay and new outcome axon fire |
| 10 | The same plastic port receives the echo with the outcome |
| 11 | Delayed inhibition blocks the echo at the output |

Extra reads add short-delay collaterals and matched output inhibition. One fixed sensory pulse per sample is essential. Use `TemporalStream.run(binary_samples)` to enforce spacing and one birth. The low-level Graph interface permits experimental interventions. Re-stimulating at +2 can turn an untrained read into an all-positive response. Two coincident contexts on one channel add their fixed conductances and corrupt the gain. Moving the teaching signal by one tick can eliminate learning. Mixing different targets on one bank or feeding its late response to a consumer invalidates the interpretation. In a circuit using this primitive, verify exclusivity, impulse timing, gain, cooldown and causal effect on its downstream consumer independently.

## Numerical and implementation contract

`Graph.reference()` builds an ordinary Python NeuronNetwork. `reference(native=True)` selects the original NetworkCore. `compile()` uses StreamKernel for the restricted graph. It accepts two modulator channels, identical r and b, dt = p = delta = 1, beta = 7/8, positive baseline threshold, unit axonal delay and integer dendritic delays 0 through 63. Each contact has exactly one source. M uses unit input sensitivity. No passive decay or retrograde learning. The learning window spans 2c to max(2,fan-in)c, and the firing cooldown is c. A zero-information axon can carry modulation. Omitted ports are zero and the clock never resets. Unused reference dendrites are padded to two. Only nonnegative finite receptor currents are accepted.

All ports quantize incoming information and modulation to float32. The graph initializes Python dendritic conductances explicitly as float64 to avoid NumPy scalar promotion to float32. StreamKernel uses float64 states and sums simultaneous potentials in Python heap order unless all subset sums are exact under the restriction below. NetworkCore can disagree by one spike with that order at a rounding boundary, for example weights 0.1, 0.5, 0.3 and threshold 0.9. The vanilla tensor port uses float32. Use exactly representable counts, inspect threshold margins and verify each instantiated circuit. A passed fixture is finite evidence.

For general cells the sparse engine defers firing-rate updates only while a cell has zero charge, zero modulation, no arrival on that tick and positive resting threshold. It replays skipped multiplications in sequence. A second specialization applies to cells with fixed synapses, zero incoming modulation, unit cooldown and unit membrane time constant. The effective amplitude at every port must be an exact multiple of 2⁻¹⁶ of absolute value at most 2²⁰, checked after the release and conductance product. With under 4,096 contacts the absolute numerator of every partial sum is at most 4,095 × 2³⁶. Even adding the prior voltage bounded by 1,000 leaves the numerator below 2⁴⁸. All these integers are representable in binary64. Thus summing in arrival order and replacing S + (−S + I) with I before clipping are exact. The old potential vanishes on the very next tick. Firing rate affects neither threshold nor weight for these cells. The specialization can defer its recurrence even on non-firing arrivals and replays it at the next spike. `formal/Paula/Direct.lean` proves the conditional bounds, equal sums, voltage reduction, positive threshold simplification and rate prefix identity. It does not verify the machine arithmetic or Rust implementation.

A trace maintains its own rate recurrence for the duration of a call, initialized from the same causal prefix. It never writes a rate into the connectome. For the specialized contacts the last receipt time and potential are only required by port probes on that tick. Unsampled receipts still generate every delayed electrical event. The diagnostic branch copies the event wheels, active sets, axons, weights and time. Trace columns in `graph.TRACE` hold post-tick state, post-update weight, delivered information, pre-update potential at that port and aggregate arriving current. A zero potential is recorded for no incoming event. The original native engine has different snapshot semantics. Use deterministic reruns for its comparisons.

Run from the repository root after `uv sync --frozen --extra dev`.

```sh
(cd formal && lake build && lake env lean Paula/AuditAxioms.lean)
uv run python formal/verify_streams.py
uv run python -m pytest tests/test_streams.py
```

## Action, prediction and recall

`competition.py` models a simultaneous choice among alternative spike populations. There is evidence for [concurrent movement representations in premotor cortex](https://pubmed.ncbi.nlm.nih.gov/15748854/) and for [competing striatal pathways](https://pmc.ncbi.nlm.nih.gov/articles/PMC6451675/). The particular vote circuit is engineered. Given synchronized integer-valued synaptic drives X, cell (i,j) for i < j receives Xᵢ − Xⱼ. Its threshold is 1/2. Each target i receives i units of pulse bias, excitation for every victory over a higher index and inhibition for every loss to a lower index. At threshold N − 1.5 only an undefeated target spikes. Larger indices win ties. Off-clock votes, asynchronous input or excess current violate the assumptions. This costs quadratically many comparisons and presupposes separately represented alternatives. The laws specify projection weights only. No sorted scores or choice computation occur outside the graph.

The optional irregular drive uses birth-initiated pacemakers and phase-selective coincidence, motivated by [spontaneous motor rhythms](https://pubmed.ncbi.nlm.nih.gov/36066829/). Each pacemaker fires at intervals p. Sampling branches have distinct delays in [0,p), so at most one subthreshold signal arrives at a time. A separate common pulse supplies the other half of the input. Geometric weights give drive variation over a known integer range. This is innate deterministic exploration with correlations and startup transients. It is neither learned behavior nor an independent noise source.

`reafference.py` supplies one prediction bank per possible action and sensory channel. It presumes an exclusive action, hence only one bank per sense can read on a sampling cycle. The chosen action predicts the next sensory volley. Positive prediction errors and omissions arise through opposing signed synapses. In a second pathway a recurrent neuron retains each output spike until a later prediction for that action replaces it. Given old spike R, action A and forecast Q, the input to this cell is R − A + 2Q. For A = 0, Q must be zero and the cell retains R. For A = 1, the response is Q. These stored responses are the most recent pre-outcome predictions. They lag a newly updated weight until the action recurs. They are not fresh hypothetical rollouts. Blocking this projection can test whether a choice circuit uses the memory.

This separation of reafference, mismatch and retention is inspired by [cerebellar responses to altered self-motion](https://www.nature.com/articles/nn.4077) and [recurrent maintenance in frontal and thalamic circuits](https://www.nature.com/articles/nature22324). The design does not assume that an animal uses binary registers or mutually exclusive movements. The circuit estimates an association. A randomized intervention is required to infer control over a sensory consequence. An acute cut in `Stream.cut_branch` blocks future axonal deliveries only on an isolated copy. Already delivered dendritic potentials remain. Use uncut branches to check replay first.
