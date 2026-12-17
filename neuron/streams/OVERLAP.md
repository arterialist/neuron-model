# Can asymmetric transfer arise from reciprocal evidence?

P5 is a proposal for a synthetic mechanism assay. No animal or human performance, validation or benchmark conclusion follows. The [research protocol](../../RESEARCH_PROTOCOL.md) applies.

## Scientific motivation

A training pulse can transfer more from cue A to cue B than from B to A. What does that tell us about the underlying circuit? In human reaching experiments [Donchin and colleagues](https://pubmed.ncbi.nlm.nih.gov/14534237/) related generalization to basis functions. [A later force-field study](https://pubmed.ncbi.nlm.nih.gov/31743347/) illustrates why the answer can depend on impedance and baseline trajectories. Even the measurement of transfer can introduce asymmetry. A different possibility arises within the learning system itself. Two cues can recruit shared contacts, yet one set of contacts has seen more competing evidence. We can distinguish some of these explanations by intervening on *both* signs of an outcome and comparing directed cycles of at least three cues.

There are extensive precedents. [Shepard](https://pubmed.ncbi.nlm.nih.gov/3629243/) linked generalization to psychological distance. [Tversky](https://cogsci.ucsd.edu/~coulson/203/tversky-features.pdf) discussed asymmetries in judged similarity. [Exemplar models](https://cseweb.ucsd.edu/~gary/PAPER-SUGGESTIONS/nosofsky-JEP-Gen-1986.pdf) and [normalized kernel regression](https://papers.neurips.cc/paper/1991/file/7fe1f8abaad094e0b5cb1b01d712f708-Paper.pdf) predate this proposal. The continuous predictor also agrees with the mean of the [kernel-weighted beta estimator for grasping](https://robotcub.org/misc/papers/09_Montesano_Lopes.pdf) at matching weights and prior. A [related mapping method](https://doi.org/10.1109/ICRA.2017.7989356) uses generalized kernel inference. This resemblance does not guarantee a coherent joint predictive distribution under static latent rates. A sum of shared binary partitions is close to a [random partition kernel](https://arxiv.org/abs/1402.4293), here with fixed wiring. Pooling counts and averaging separately normalized estimates differ, a distinction also relevant to [kernel treatments of random forests](https://arxiv.org/abs/1502.03836). [Linear attention](https://proceedings.mlr.press/v119/katharopoulos20a.html) also accumulates sufficient sums. The reversal-of-cycle idea comes from detailed balance, used for example in [analysis of gait transitions](https://pmc.ncbi.nlm.nih.gov/articles/PMC9474717/). We test its implications for a **measured difference of two probability forecasts** implemented with the original PAULA rule. These forecasts are not transition probabilities between cues.

In flies, [Kenyon cells receive different combinations of glomerular input](https://pubmed.ncbi.nlm.nih.gov/23615618/). [Feedback inhibition affecting their sparse responses](https://www.nature.com/articles/nn.3660) influences discrimination of similar odors. [Relative timing of dopamine and odor](https://pubmed.ncbi.nlm.nih.gov/31230716/) can affect the sign of plasticity in this circuit. Electric fish offer a different example of [temporal expansion of predictive signals](https://www.nature.com/articles/nn.3650). [Modeling of cerebellar representations](https://elifesciences.org/articles/82914) and [work on spectral alignment](https://www.nature.com/articles/s41467-021-23103-1) motivate testing the same representation on multiple functions. These observations motivate overlapping populations, delayed eligibility, signed instruction and selective interventions. They do not imply that biological cells count exactly two spikes, learn the weights below or implement a fixed comparator bank. The time units and inhibitory and excitatory signs are engineering choices.

## What changes in PAULA

The [earlier evidence circuit](../../frontier_lab/event_prediction/COUNT_PROTOCOL.md) stored each distinct cue on a single address. It could never transfer an outcome between two addresses. In [P4](../../frontier_lab/event_prediction/PERSISTENCE_REPORT.md) a different population instead set the dose of a local write. That could improve adaptation while severely distorting base rates. Here the exposure is one write per active address. We can vary the sharing geometry without changing the number of afferent events. The alternative explanation is averaging the forecasts of several independently learned detectors. A test with different detector occupancies separates the alternatives.

Use a single PAULA connectome with three binary stimulus afferents A, B, C, an observed outcome afferent Y and a one-time birth pulse. The output predicts Y at a direct future offset h. The organism is never told which relation generates Y. These are self-supervised forecasts with innate sensory conjunctions. Each experiment uses one of h = 1, 4 or 20. A separate neural delay line conveys pending presynaptic activity. It holds no outcomes and cannot recall a completed example. There is no external estimate of the conditional probability.

On an intact clock with period 24 the following events are relative to the current input at phase 0. A connection incurs one axonal tick in addition to any dendritic delay. Consecutive input frames share all neural state.

| Phase | Delivered function |
|---|---|
| 1 | Afferent copies and a birth-initiated recurrent sampler. Matured cue activity at address cells when available |
| 2 | Eight triplet detectors, two opponent instructor cells and the matured release relay |
| 3 | One credit to the matured addresses. Current cue at the address cells |
| 4 | Current address relay. Report remains subthreshold without sampler during instructional output |
| 5 | Neutral reading of all currently active contacts, including credit just received |
| 6 | Population report |
| 7 | Two binary downstream readers with different thresholds |

The triplet cells use three signed inputs and the sampler. Each required absence contributes one unit of tonic current and an active mismatch removes it. A full match supplies three units against threshold 2.5. With A the shared sign, two address cells report the matching AB and AC patterns, one of four each. Changing the shared sign preserves both fan-in and fan-out. A four-address test uses AB, AC, BC and A. A full-cue reference duplicates each of the eight triplet identities. The highest fan-in of an evidence cell is 18. The axon carrying a triplet can pass through h−1 relay stages of 24 ticks, then a 23-tick path to the original address cell at phase 1. The same address relay delivers credit and read to **the same local contact**. A different connection for the delayed evidence at the plastic cell would change the model.

## What a spike means

A stimulus i recruits a binary vector zᵢ with r ones, r equal to 2 or 4. Silence of the three stimulus bits is an ordinary cue. The sampler still evokes exactly one triplet and therefore r addresses. With B = 16 or 64, comparator j has threshold r/2 and probability cut q = (j + ½)/B, for j from 0 to B−1. All contacts below have unit information release and zero dendritic delay. An address starts at w = ½ + η(½ − q), with η = 2⁻¹⁸, no decay, unit modulation sensitivity, c = τ = 1, γ = 0, disabled retrograde effects and no threshold adaptation. The two other ports are plastic under the same rule, initialized at clamped endpoints.

| Active neuron | Weight | Fixed contribution | M₀ | M₁ |
|---|---:|---:|---:|---:|
| Each address relay | w | 0 | 1/r | 0 |
| Instructor ON | 1 | r−1 | 0 | 1−q |
| Instructor OFF | 0 | −r | 0 | q |

The two inhibitory signs have different functions. OFF drives the comparator below threshold, while M₀ subtracts from the plasticity gain. A neutral read contributes M₀ = 1, M₁ = 0, leaving gain max(0, 1 + M₁ − M₀) = 0. A matured return also contributes M₀ = 1. An ON instructor at that moment adds r to the current, so the cell must spike and the local sign is positive. The OFF instructor subtracts r and the last possible spike is at least 22 ticks old. The learning window lies between 2 and the number of ports, at most 18. OFF therefore gives a negative sign. A payment changes each active address by η(y − q). The teacher weights stay on their endpoints, even during the first h unpaired instructions when gain is larger. With B ≤ 64, every weight is on a binary grid of spacing 2⁻²⁵ or coarser, and the driver sums are exactly representable in binary64. After at most 65,536 observations an address weight remains strictly between 0.2 and 0.8. There is no claim of unbounded accumulation or stability to arbitrary analog noise.

At prediction origin t, the paid set Iₜ includes each i ≥ 0 with i+h ≤ t. The circuit has already received yₜ. Define overlap Kᵢₜ = zᵢ·zₜ/r. Then

    wₐq = ½ + η[½ − q + Σᵢ∈Iₜ zᵢₐ(yᵢ₊ₕ − q)]
    Σₐ zₜₐ wₐq ≥ r/2   iff   q ≤ pₜ
    pₜ = (½ + Σᵢ∈Iₜ Kᵢₜ yᵢ₊ₕ) / (1 + Σᵢ∈Iₜ Kᵢₜ)

The observable forecast is the bank of B report spikes. Its fraction Q(p) = floor(Bp+½)/B is the measured probability. The circuit performs the left-hand comparison. The right-hand ratio is for analysis only. A second sampler input is required to pass any spike through the report cells, so instructional spikes cannot reach the decision neurons. The operational tests are count > B/2 and count ≥ 3B/4. They use actual spikes. Neither is allowed to steer the input tape. There is no trained decoder, replay buffer or forecast lookup. Pending activity is memory with a physical cost of 8(h−1) relay cells beyond the triplet stage, plus dendritic delays and synaptic storage.

The [formal module](../../formal/Paula/Overlap.lean) checks the timing arithmetic, teacher signs and endpoints under correct arrivals, gain, interior bounds, sum over active evidence ports, readout inequality, midpoint error, transfer identities, binary triangle and a risk polynomial. It relies on the earlier [single-contact proof](../../formal/Paula/Evidence.lean). The algebra assumes appropriate arrivals. It does not by itself certify graph wiring, floating-point execution, a probabilistic model or behavior. Compare all spikes, delay currents, port values, dynamic thresholds and learning trajectories against Python and NetworkCore with `python formal/verify_overlap.py --controls`. The verifier reuses the full-port comparison procedure of P4 on excluded electrode tapes. The test suite also exercises the graph against independent integer counts.

### Experimental failure modes

* A simultaneous reversal of address numbering on both pathways is an exact relabeling. A cyclic reroute 0 → 2 → 4 → 0 of delayed triplets only preserves every cell's incoming and outgoing degree but can break reciprocity.
* A single M₀ = 1 per active port instead of 1/r cancels every paired update, even with a perfect instructor. Setting η = 0 or silencing the delayed connection also removes learning. With the teacher driven from A instead of Y, credit follows A. Severing evidence input to report cells leaves subthreshold sampler activity.
* A further neutral read at phase 7 leaves the minimum gap at 20 ticks. Placing that read at phase 1 of the next period gives a gap of only two ticks. Even when the read itself does no learning, a read spike puts the next OFF event in the positive learning window. Under that intervention the OFF instructor weight can leave its bound. The ideal equation then has no guarantee. At h > 1 the OFF weight can move before any paired credit. OFF still cannot cause a spike here, since 0.8r + 1 − r < r/2. The read from t−1 controls the sign while credit goes to t−h.
* Training on a cue sharing one address 100 times with zeros and a different cue sharing just the other address once with a one gives 2/103 on the untrained query. Averaging two normalized contact forecasts gives (0.5/101 + 1.5/2)/2. At 16 cells they give 0 and 6 spikes. Here exposures in the less common field contribute much less to the population forecast.

## A diagnostic for directed transfer

Fix a matched background history with target-specific positive mass aⱼ and exposure Dⱼ, including the prior. Issue m additional examples of source i with either all positive or all negative outcomes. At an independent query j, compare the two arms. Hold pending activity fixed. In particular, the final query occurs at zero-based time N + m + h − 1 for N background payments. For a reciprocal read and credit anatomy,

    dᵢⱼ = (aⱼ + mKᵢⱼ)/(Dⱼ + mKᵢⱼ) − aⱼ/(Dⱼ + mKᵢⱼ)
         = mKᵢⱼ/(Dⱼ + mKᵢⱼ)
    Oᵢⱼ = dᵢⱼ/(1−dᵢⱼ) = mKᵢⱼ/Dⱼ
    Oᵢⱼ/Oⱼⱼ = Kᵢⱼ
    O(a,b) O(b,c) O(c,a) = O(b,a) O(c,b) O(a,c)

Here d is a **difference of probabilities**, and O is the odds of that difference. Taking the difference of two odds yields a different statistic. Nonzero pair asymmetry is compatible with reciprocal anatomy. Odds are linear in dose. With the same positive dose for all sources and nonzero diagonal responses, diagonal calibration removes target exposure. The recovered matrix must be symmetric, positive semidefinite and, for equal-size binary codes, satisfy Kᵢⱼ + Kⱼₖ ≤ 1 + Kᵢₖ by inclusion–exclusion. For A, B and C there are no triangles with all edges positive. A four-cue cycle such as 0, 2, 6, 4 in A and the triangle 0, 2, 4 with four addresses both avoid this degeneracy. Cycle equality alone is weak. It is vacuous for some zero products and cannot distinguish every directed alternative. Source-specific dose multipliers cancel in the cycle but break the simple self-calibration. A failure can arise from variable code sizes, asymmetric plasticity, forgetting, response noise, saturation or mistimed credit. Passing these tests cannot establish a particular biological implementation.

Use the actual spiking forecast in this test. The measured difference d̂ has error at most 1/B relative to the ideal d. Intersect [d̂−1/B, d̂+1/B] with [0,1]. If empty, the prediction is rejected. Compare the intervals of the forward and reverse products after moving all denominators across the equals sign. For one side, multiply all ℓ forward differences by all ℓ reverse complements for a cycle of length ℓ, and conversely for the opposite side. Use lower and upper bounds with reversed endpoints for complements. Disjoint intervals reject compatibility even with rounding uncertainty. Overlap is inconclusive. No division by an observed zero, infinite odds or pseudocounts are necessary. These are deterministic bounds for discrete readout. A noisy human study would need independent sampling uncertainty, matched groups or a validated washout, and an explicit link between behavior and the forecast.

## Which signals can be lost?

For the A geometry, normalize the rows of K across eight equally frequent states. The resulting averaging operator is the mean of conditioning on AB and conditioning on AC. In the basis of products of independent equiprobable signs it has eigenvalues 1 on the constant and A, ½ on B, C, AB and AC, and 0 on BC and ABC. Two distinct stimuli always activate different address pairs. Despite this injective stimulus code, pooling at the evidence cell destroys some distinctions. Altering which sign is common exchanges these roles without changing the number of contacts, releases or projections.

Under n independent presentations of each state, a signed signal with mean ½ + δs and averaging eigenvalue λ gives expected excess squared forecast loss over the true probability

    R = δ² [1 − 2nλ/(1+2n)]² + (3n/2)(¼ − δ²)/(1+2n)²
    Rfull = [δ² + n(¼ − δ²)]/(1+n)².

The total exposure from observations is 2n. The sum of their squared overlaps is n(1² + ½² + ½²) = 3n/2. This gives the variance term, and the expected estimate gives the squared bias. The full cue uses one effective observation per exact occurrence. At δ = ¼ and λ = ½ the difference R − Rfull has sign equal to 2n³−7n²−2n+3 for positive n, predicting an advantage at one to three observations that reverses at four. These formulae describe the underlying comparison point, before spike rounding. Enumerate finite binomial sums and check the real neural readers separately. A tiny reversal in the rounded ranking is an arithmetic and circuit question, not a reasonable test of power on a handful of random lifetimes.

The exact categorical reference with two releases allocates 16 addresses instead of eight. It matches observation and release counts per cue, not storage. The A, B and C comparisons isolate the wiring under matched anatomical budgets. Precision comparisons require more neural resources. No biological conclusion follows from the statistic alone.
