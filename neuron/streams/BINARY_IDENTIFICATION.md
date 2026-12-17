# Distinguishing bounded learning rules through a single threshold

**Theory · PAULA core project · 17 December 2026 UTC.** The result concerns an ideal intervention and a calibrated observation. There are no recording or simulation results in this note. It follows the [interference study](../../frontier_lab/event_prediction/INTERFERENCE_REPORT.md) and the [research protocol](../../RESEARCH_PROTOCOL.md).

## The experimental question

Can a spike alone distinguish fixed increments clipped at saturation from updates proportional to the available space? We can choose the signs of the learning events. We cannot inspect, set or reset the initial strengths, fit individual synapses, or read the drive. The same binary detector can be sampled a few times.

This matters because a difference between two latent trajectories can be invisible to a recipient. [Rubin, Lee and Sompolinsky (2001)](https://pubmed.ncbi.nlm.nih.gov/11177832/) studied how synaptic bounds affect equilibrium, and [Fusi and Abbott (2007)](https://pubmed.ncbi.nlm.nih.gov/17351638/) studied their effect on memory lifetimes. [Linderman et al. (2014)](https://proceedings.neurips.cc/paper_files/paper/2014/hash/b909dedbbccc4dd2260fdf854d7879eb-Abstract.html) and [Mehta et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/571082ea18d30060177dfcaf662ff0e5-Abstract-Conference.html) develop models for inferring plasticity from data. We ask what a deliberately chosen input can guarantee, even in the least favorable preparation. The distinction between preset and adaptive distinguishing experiments is familiar from [finite-state identification](https://doi.org/10.1109/12.272431). Both models allow continuous initial strengths. A finite five-level walk suffices for a particular adversarial start in the lower bound.

## Observation contract

At each paid event the **same** set of $n$ contacts receives one common sign. Each contact has weight $w_i\in[0,1]$ and fixed positive read gain $g_i$. Put $G=\sum_i g_i$. An observation returns just $\mathbf 1\{\sum_i g_iw_i\ge\theta\}$ after the event has settled. The read itself and any idle time leave the weights unchanged. Nothing else is observed. There is one preparation, with no parallel copies or restarts. The two alternatives are

| Family | U, potentiation | D, depression |
|---|---|---|
| H, hard bounds | $\min(1,w_i+1/4)$ | $\max(0,w_i-1/4)$ |
| A, proportional to boundary distance | $a_iw_i+1-a_i$ | $b_iw_i$ |

Each $a_i,b_i\in[0,1]$ is fixed during the experiment. They can differ across contacts and signs. Initial strengths are arbitrary and may differ both within and **between** the hypotheses. Identification requires disjoint sets of possible transcripts. There is no prior distribution over hidden parameters. A reading before any updates, repeated reads and intervals with no updates are allowed.

**Theorem.** Let $n\ge2$ and $0<\theta\le\min(G/4,\min_i g_i/3)$. Guaranteed zero-error discrimination requires at least three binary observations, however many events are available. With at most three observations, exactly **24 events** are necessary and sufficient in the worst case. Even adaptive choice of signs, sample times and stopping based on the permitted bits cannot improve these bounds. Sufficiency also holds for one contact under the stated threshold bound. The event lower bound uses two contacts.

The threshold condition is sufficient. The exact gains and threshold need not be known within it. The guarantee at three reads says nothing about the optimal event cost at four or more reads.

## A witness that works for every initial state

Give the following 24 paid events. Sample only at each vertical bar. Use H if and only if the three bits equal **010**, conditional on the two specified families exhausting the alternatives.

```text
D D D D  U D U D  |  D D D D D D  U U U  D D  |  D  U D U D  |
                 8                           19              24
```

All four initial depressions count. They empty every H contact. The pairs UD keep it empty. Three U and two D in the next block leave it at one quarter. The last block returns it to zero. Thus the three drives are $0,G/4,0$. Reading one event early throughout would give $G/4,G/2,G/4$ and the uninformative pattern 111.

For an A contact, omit its index. With initial $x_0$, denote the three strengths by $X,W,T$. Composition gives

$$
L=(1-a)b(1+ab),\qquad X=L+a^2b^6x_0,
\quad W=a^3b^8X+b^2(1-a^3),
\quad T=a^2b^3W+L .
$$

**Separating inequality.** For $(t,c)=(1/3,1/16)$ or $(1/4,1/4)$, throughout $0\le a,b\le1$ and $L\le X<t$,

$$
3X+8T-11W \ \ge\ (1-b)^2 X+c(1-a)b . \tag{1}
$$

A silent first sample implies $X_i<\theta/g_i\le1/3$ for every contact. Apply (1) separately and sum with the positive gains. Two silent outer samples then force $11\sum g_iW_i<11\theta$. This excludes the middle spike. The separation occurs at the population level even if different contacts dominate at different times.

### Reproducible certificate for (1)

Subtract the right side of (1) from the left. With $A=11-8a^2b^3$ the result is affine in $X$,

$$
F(X)=SX+8L-Ab^2(1-a^3)-c(1-a)b,\qquad S=3-Aa^3b^8-(1-b)^2.
$$

The first endpoint factors exactly as $F(L)=(1-a)bP$ where $P=(S+8)(1+ab)-Ab(1+a+a^2)-c$. This polynomial identity handles $a=1$ and $b=0$ without division. It suffices to prove each of the following disjunctions across the unit square.

* $P\ge0$ or $L-t\ge0$.
* $S\ge0$ or $F(t)\ge0$ or $L-t\ge0$.

A box with $L\ge t$ has no eligible $X$. Else the first test proves the lower endpoint. The second proves either nonnegative slope or the upper endpoint.

[Exact code](../../frontier_lab/event_prediction/binary_identification.py) writes each polynomial in the tensor Bernstein basis. For degree $(m,n)$, replace $a^k b^\ell$ at coefficient $(i,j)$ by $\binom{i}{k}\binom{j}{\ell}/[\binom{m}{k}\binom{n}{\ell}]$ with absent terms zero. This identity follows by expanding each binomial and summing. The basis functions are nonnegative and sum to one. Accept a box if at least one polynomial in the disjunction has only nonnegative coefficients there. Otherwise split at the midpoint of both axes by repeated adjacent averaging, the de Casteljau subdivision identity. Recurse on **all four** children with exact fractions. An unresolved leaf raises an error. This certifies the continuum, including edges.

| $t$ | $c$ | First test, boxes / maximum depth | Second test |
|---:|---:|---:|---:|
| 1/4 | 1/4 | 28 / 6 | 16 / 5 |
| 1/3 | 1/16 | 115 / 10 | 22 / 7 |

## Why cheaper experiments can fail

Follow the transcript starting every H contact full. The common hard level in quarter units is a walk on $\{0,1,2,3,4\}$, with clipping at the endpoints. The observed bit is one exactly at positive levels. For each proposed experiment it suffices to construct **some** rival A producing its bits. The rival can depend on the proposed word. The proof does not require a universal A matching every word.

### First-order rivals

At sample $j$ write $u_j,d_j$ for the cumulative counts of U and D. Choose $\eta,\mu\ge0$ and a real $C$. Give the first A contact

$$
w_1(0)=(\theta+\epsilon C)/g_1,\qquad
a_1=1-\epsilon\eta/(g_1-\theta),\qquad b_1=1-\epsilon\mu/\theta.
$$

For sufficiently small positive $\epsilon$ these are admissible because $0<\theta<g_1$. Its contribution is $\theta+\epsilon(C+\eta u_j-\mu d_j)+O(\epsilon^2)$ by induction on the word. This is a finite polynomial expansion for any fixed experiment. Strict first-order signs therefore give the actual signs for sufficiently small $\epsilon>0$. Extra contacts can remain at zero.

Constant bits are immediate. For a rising step set $\mu=0,\eta=1$ and put $-C$ strictly between the positive counts across the step. A rising gap necessarily contains U. For a falling step use depression and put $C$ between the negative counts. This covers any one or two reads and all monotone triples. Repeated reads do not help.

For **101**, $d_2>d_1$ and $u_3>u_2$. Choose $\eta=1,\mu=0,C=-u_2-1/2$. Give a second contact no potentiation, retention on D $0<b<1$ and initial $\epsilon M/g_2$, where $M=(u_2-u_1+1)b^{-d_1}$. Pick $b$ small enough to have $Mb^{d_2}<1/2$, then pick $\epsilon$ small enough for all constraints. The extra first-order term $Mb^{d_j}$ gives strict signs $+,-,+$.

For **010**, begin the second contact empty, with $a_2=1-\epsilon/g_2$ and $b_2=b$. Its first-order drive coefficient at time $j$ is the exposure

$$
R_j=\sum_{\text{U through sample }j} b^{\text{number of later D through }j}.
$$

Each U adds one at first order, and each D multiplies the running sum by $b$. Put $x=R_1,y=R_2,z=R_3$. Let $(p,d)$ and $(q,e)$ be U,D counts in the first and second gaps. We have $p,e>0$. To create a peak above both shoulders before choosing $C$, we need

$$
y-x+\eta p>\mu d,\qquad y-z+\mu e>\eta q.
$$

If $pe>dq$, choose positive slopes with $p\eta>d\mu$ and $e\mu>q\eta$ and scale both until the peak is strict. This includes $d=0$ or $q=0$. Otherwise $d,q>0$. It suffices that

$$
K=e(y-x)+d(y-z)>0,\qquad J=q(y-x)+p(y-z)>0 . \tag{2}
$$

Indeed choose $\eta$ just above $\max(0,(x-y)/p)$. The admissible upper bound $(y-x+\eta p)/d$ for $\mu$ is then positive. Its difference from $(z-y+\eta q)/e$, multiplied by $de$, tends to $K$ at the zero endpoint or $dJ/p$ at the other endpoint. Hence a positive $\mu$ exists strictly between the bounds. Move the intercept $C$ to place zero between the first-order peak and both shoulders. All constructions have strict margins for some sufficiently small $\epsilon$. For any single finite experiment, continuity permits perturbing unused contacts and boundary rates into the interior as well.

### A finite proof for every placement through 23 events

Let $m=23-p-d-q-e$. The prefix must use at least four and at most $m$ events to end at hard level zero. The last gap starts above zero and must have $e\ge\min(q+1,4)$. Without losing any U at the top, removing the initial level and all $q$ rises requires at least $q+1$ falls. After any overflow, at least four falls are needed after the last such event.

Write $y=b^dx+P_1$ and $z=b^ey+P_2$, with $P_1,P_2$ the new exposure contributed by each gap. Both $K,J$ increase in $P_1$ and decrease in $P_2$. The coefficient of $x$ in $K$ is

$$
-e(1-b^d)+db^d(1-b^e)\le0 .
$$

Compare the average of $1,b,\ldots,b^{d-1}$ with the average of the next $e$ powers. The coefficient in $J$ differs from $p/d$ times this coefficient by $(q-ep/d)(b^d-1)\le0$. Thus an **upper** bound for $x$, **lower** bound for $P_1$ and **upper** bound for $P_2$ suffice simultaneously. They need not come from a single word.

For the two upper bounds compute $E(s,u,v)$, the maximum new exposure over words with $u$ positive and $v$ negative events from level $s$ to zero. Start with $E(0,0,0)=0$ and all other empty words infeasible. Take the maximum over feasible first signs,

$$
E(s,u,v)=\max\{b^v+E(\min(4,s+1),u-1,v),\ E(\max(0,s-1),u,v-1)\}.
$$

Omit terms with a negative count or unreachable suffix. This is exact by conditioning on the first event. Bound $x$ by the largest $E(4,u,v)$ with $4\le u+v\le m$ and $v\ge4$. Bound $P_2$ by $E(1,q,e)$ since monotonicity makes every gap returning a larger starting level to zero feasible from one.

To lower-bound $P_1$, count the U events after the **last zero** in the first gap, including the starting zero as a possible last visit. If this count is $v$, then $1\le v\le p$ and at most $v-1$ depressions follow that zero. No depression is wasted at zero in this suffix. Thus $P_1\ge v b^{v-1}$. For $v=1,2$ choose $b=1/2$, yielding at least one. For $v\ge3$ choose $b=3/4$, yielding at least $p(3/4)^{p-1}$ since the sequence is nonincreasing from three onward.

These rules cover every remaining class. The [finite calculation](../../frontier_lab/event_prediction/binary_identification.py) enumerates all positive $p,d,q,e$ passing the filters $m\ge4$, $pe\le dq$ and $e\ge\min(q+1,4)$. It checks the short suffix for all 665 classes and the long suffix for all 135 with $p\ge3$. The smallest certified $K$ and $J$ are respectively $20085/16777216$ and $2095047/8388608$, both strictly positive. This proves the cheaper-word obstruction.

### Adaptation

Fix a deterministic strategy and feed it the answers of the full-start H trajectory. The preceding construction supplies a single A producing the same answers for that chosen word and timing. By induction the strategy takes exactly the same decisions, including when to stop. With randomized choices and a finite bound there is at least one discrete H transcript of positive probability, including its word, sample positions and decision. The matching A follows it for those same random choices. Thus zero error uniformly over preparations is still impossible. This argument does not address bounded-error testing. Adaptive experiments enter only the mathematical lower bound. The PAULA test uses the fixed word without feedback.

## What would invalidate a measurement?

**Gain calibration.** At $\theta=1/8$, let the gains be $(1/9,1)$, priors $(0,7/375)$, and retentions $(a,b)=(1/5,1),(1,49/50)$. With cumulative counts $u,d$ the A drive is $(1-5^{-u})/9+(7/375)(49/50)^d$. The three drives round to $0.12320239,0.12514354,0.12435036$. This A gives **010**, as does H with the same gains. Unknown potentiation asymptotes can have the same effect as altered gains. The result also cannot be applied to an OR of independently drifting comparators. Use one low comparator, or prove equivalence of that bit to the OR.

**Read error.** A constant unknown threshold in range is harmless. If additive drive errors can vary across samples, a constant A drive exactly at threshold can produce 010 with arbitrarily small errors. Interior retentions sufficiently close to one can approach that example. There is no positive uniform tolerance over unrestricted A. The H trace alone tolerates absolute error smaller than $\min(\theta,G/4-\theta)$. A per-event perturbation of at most $\delta$ to each contact adds at most $24G\delta$ to the drive uncertainty by nonexpansiveness.

A conditional guarantee can be useful in calibrated synthetic systems. Suppose $|\mathrm{error}|\le\varepsilon$, $\theta+\varepsilon\le t\min_i g_i$ and a positive lower bound $\rho$ is independently known for every $(1-b_i)^2+c(1-a_i)$. Since the first sample follows D, $X_i\le b_i$. Using (1) gives $11W_\Sigma\le(3-\rho)X_\Sigma+8T_\Sigma$, where $\Sigma$ denotes a gain-weighted sum. A false 010 requires $11(\theta-\varepsilon)\le(11-\rho)(\theta+\varepsilon)$. Hence $\varepsilon<\rho\theta/(22-\rho)$ excludes it. Take the smaller of this and the H tolerance. The unrestricted event lower bound need not remain sharp with this rate restriction.

Independent symmetric **post-threshold** bit flips with probability $f<1/2$ give a different prediction. The probability of accepting H under H is $(1-f)^3$. The worst false-positive probability under A is $f(1-f)^2$, since the closest possible A string differs by one bit, attained by 000. This is a one-trial statement. A second application to the same preparation begins at the preceding final state.

**Biological limits.** Count each application of the local update, even if clipping or zero learning leaves a strength unchanged. In the [PAULA circuit](INTERFERENCE.md) the cue, delayed instruction and neutral read are separate events. Check the delivered signs, depression and potentiation size, inactive contacts, absence of read-induced plasticity and the exact post-update sample times in a disjoint calibration. In a living preparation one would additionally need evidence for stable release and threshold, independent contacts, identical recruitment, timing invariance and a repeatable mapping from delivered stimulation to learning events. [Froemke and Dan (2002)](https://pubmed.ncbi.nlm.nih.gov/11919633/) found history effects on the contributions of spike pairs in visual cortical slices. Such effects can violate the fixed-rate assumption directly. A positive 010 rejects the stated A under the contract. Other nonlinear mechanisms could produce it. Neither identification of a biological learning rule nor spontaneous use by an animal follows from this assay.

## Reproduction and scope of verification

From the `neuron-model` root with the locked development environment and Lean toolchain installed,

```sh
uv run --frozen python -m frontier_lab.event_prediction.binary_identification
uv run --frozen --extra dev python -m pytest -q tests/test_binary_identification.py
cd formal
lake build
lake env lean Paula/AuditAxioms.lean
```

The [Lean checks](../../formal/Paula/BinaryIdentification.lean) verify rational composition, the hard trace and timing control, factorization, the endpoint implication conditional on the certificate signs, aggregation, margin implications, the gain counterexample, and algebra used in the lower bound. The [tests](../../tests/test_binary_identification.py) compare the exposure recurrence to brute force on short strings and include deliberately inconclusive certificates. Exact integer and rational Python calculations check the polynomial signs and event classes. The real-variable and transcript arguments above are mathematical proofs in prose. The entire theorem is not formalized in Lean. No parameter fitting, numerical optimization or simulation is required for this result.
