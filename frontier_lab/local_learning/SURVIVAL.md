# Does an earlier change in a neural code still matter?

[D1 mechanisms](../../neuron/streams/HIERARCHY.md) · [D1a design](TRANSFER_DESIGN.md) · [D1b intervention](EXCHANGE_DESIGN.md) · [Formal statements](../../formal/Paula/Survival.lean)

A deep network can change what an event looks like while the event is still present. Would its downstream cells benefit from learning the revised pattern? A new pattern necessarily gains a local advantage on its **own** immediate reactivation. Even random feedback can do that. Generalization needs another condition. The afferents that changed must predict something about a **later** observation.

We can follow one induction all the way to a later decision in a restricted class of local learners. The key experiment is to vary when a downstream synapse samples an input, without changing the code learned by the earlier layers. Their entire spike history, token schedule, induction signs, synaptic gains, external prompts and future test inputs must stay the same. The two observations used in learning can differ. The recipient can subsequently alter its output. This experiment is available at the last projection in D1. It cannot be assumed at earlier projections, or when a decision changes what the brain sees next.

## The survival of one induction

Consider a contact with state $a$ in $[-B,B]$. Each paired induction adds $p_t$ then clips both ways. In PAULA the state is half the difference between complementary conductances. The local update emerges from paired forced spikes and silences on opposite rails. See the [electrical derivation](../../neuron/streams/HIERARCHY.md). Here levels are in steps $\eta$, so $B=1/(2\eta)$ and $p_t\in\{-1,0,1\}$. The argument holds for arbitrary additive increments, provided the two paths receive **the same sequence of future increments**. Repeated reads must have zero gain. A weight-dependent drift or plastic retrograde signal would generally invalidate it.

Branch at induction $t$. Let $x\le y$ be the resulting two clipped levels. Denote the common suffix sums by $S_0=0,S_1,\ldots,S_n$, and let $m$ and $M$ be their minimum and maximum. After these later updates the distance between levels is exactly

$$W=\left[\min(y,B-M)-\max(x,-B-m)\right]_+.$$

**Why?** Slice the initial interval into tiny adjacent steps. A step retains its length if its unbounded translated path remains in the box at every time. Clipping can collapse steps, and a common continuation cannot separate two states that have met. The surviving starting positions are the intersection of $[x,y]$ with $[-B-m,B-M]$. This argument can be made on the integer grid with unit intervals. The [Lean proof](../../formal/Paula/Survival.lean) instead composes the clipped maps directly on rationals, in physical units with $B=1/2$. It proves the interval formula, complete erasure criterion, substitution and telescoping. These proofs concern contact dynamics, without certifying a whole graph or dataset.

Three implications follow.

* The whole starting box is forgotten precisely at $M-m\ge 2B$. An individual intervention can be erased sooner. Saturation at the final instant need not reveal earlier coalescence.
* Order matters even for **equal signed sums**. At $B=2$ start with the two states −1 and +1. Three positive steps followed by three negative ones erase the difference. Alternating the same steps preserves both levels at the end. As few as three outward steps can erase this effect, yet arbitrary time can pass without erasing it.
* A constant active presynaptic polarity during all nonzero changes in one fully observed binary target makes those payments alternate. The range then never exceeds one step. With $r$ runs of one afferent polarity among paid transitions, any contiguous sum has magnitude at most $r$ by splitting it into constant runs. Full erasure therefore requires at least $2B-1$ afferent changes on this subsequence. A gap in valid observations can break this argument.

The literature already treats forgetting at [bounded synapses](https://doi.org/10.1038/nn1859), [synchronization under common random increments](https://arxiv.org/abs/cond-mat/0405369) and [cover times of persistent walks](https://arxiv.org/abs/1406.1687). We use a pathwise calculation to ask which changes of **input age** matter in an observed deep learner. A random-walk analogy alone cannot answer this, because afferent events and their induction signs can both depend on experience.

## More than one change

Let $p_t=d_t X_t$ and $q_t=d_t V_t$ be the old and revised increments, using the same local sign $d_t$. Compare the whole sequences by first replacing the earliest event, then the next and so on. At each exchange use the revised prefix and old suffix. Alternatively start with the latest event, using the old prefix and revised suffix. For either order the total endpoint difference obeys

$$\Delta = \sum_{t:p_t\ne q_t} d_t V_t W_t.$$

The reason is telescoping and preservation of the sign by the common suffix. Compute prefix states once forward. Compute each suffix range by a backward pass over the cumulative sums. This costs linear time per contact. No neural participant computes the attribution. We test the predicted effects on physical intervention copies.

The **total** is invariant to order. Individual terms need not be. Start at the upper bound, with $B\ge 2$, two old decrements and two revised increments. Earliest first assigns one step each. Latest first assigns both to the second. A ratio obtained from the two uninterrupted trajectories cannot identify a unique lifetime for one intervention.

## From changed contacts to new examples

On a held-back prompt let $U_i$ be an incoming signed spike and $Z_j$ a desired terminal bit (signed) supplied only to the observer. In a continuous forecast, later induction can change the contact again. Use the actual prefix for each such endpoint. For a common **fixed** endpoint such as the end of association, take $C_{ji}=\operatorname{cov}(Z_j,U_i)$ over the future probes, with divisor equal to their count. This is equivalent to subtracting the expected signed result under a permutation of the target rows. Only use actually wired contacts. With $J$ receiving cells the centered mean change in signed current is

$$G=\frac{\eta}{J}\sum_{ji}\Delta_{ji} C_{ji}.$$

Here is a way to locate loss. Let $P$ be the number of nonzero, changed contact updates. Let $w=y-x$ just after each exchange, $L=\sum|\Delta_{ji}|$ and $T=\sum|\Delta_{ji} C_{ji}|$. For nonzero denominators,

$$\frac{JG}{2\eta P} =
 \frac{\sum w}{2P}
 \frac{\sum W}{\sum w}
 \frac{L}{\sum W}
 \frac{T}{L}
 \frac{\sum \Delta_{ji} C_{ji}}{T}.$$

In order, the factors describe initial clipping, later survival, cancellation between signed increments, the magnitude of available feature covariance on retained changes and agreement of their directions. The first four lie in $[0,1]$. The last lies in $[-1,1]$. Keep the sign, report zero masses, and never impute a ratio when its denominator vanishes.

This factorization is **accounting**. A lower uncancelled fraction can simply mean that the same contacts changed more frequently. For $m$ unit contributions with independent fair signs and equal surviving widths, the expected absolute net divided by their total is $\binom{2a}{a}/4^a$ with $a=\lfloor m/2\rfloor$, by summing the binomial distribution. A low fraction can arise in a memory with no task signal whatsoever. A depth contrast also changes the penultimate width and the fraction seen by each reader. Compare counts, geometry and actual effects before inferring a limit on local learning.

Even this full decomposition stops before the first threshold. A small change near threshold can determine an entire decision. A large change of current between two already suprathreshold responses can be invisible. An even function of signed inputs may have zero feature covariance and still be partially predictable by thresholding. For independent fair bits $u,v$ with target $uv$, saying yes only on $u=v=+1$ succeeds three times in four. Both single-input covariances vanish. Only the **actual recipient** determines which changes matter.

## One-period control

At depth three in D1 the terminal samples all 64 inputs. Place an extra [selector on isolated copies](exchange.py). The terminal induction is at $W=48$ relative to the oscillator. This $W$ is a time. It is unrelated to the surviving interval above.

* At 45, a relay receives two positive and one negative clock terminals through 44 ticks of dendritic delay. With firing threshold ½ its uncut output is one. Sever one positive terminal for zero. Sever the negative terminal too to restore one. A cut acts on an experimental branch before that period's clock pulse is sent. It leaves pulses already delivered to a dendrite in place.
* At 46, the old ON and OFF relays both take their early rail minus the selector at threshold ½. The new ON relay takes the penultimate principal's second spike plus the selector at threshold 1½. New OFF takes the selector minus the same spike at threshold ½. Exactly one gate fires per address. The nominal late announcement would reach these extra relays a tick too late.
* At 47 the selected pair reaches the usual bus. Its polarity reverses at 51. Plastic ports receive these signals at 48 and 52. No earlier prediction time, later read, instructor or plastic port changes. Always-on and always-off control runs must reproduce every spike on the original populations, including initial and delayed effects.

A branch can switch before induction $t$ or $t+1$. Two such branches differ at **one period**, potentially on many contacts. Always subtract old-at-$t$ from revised-at-$t$. Check the first changed original spikes at 47, sampled terminal conductances after the complementary payment and the final read, subsequent binary predictions and consumer spikes. The terminal-only circuit has no behavioral feedback. A chosen induction cannot affect the choice already made on that period. The [study](EXCHANGE_DESIGN.md) predetermines the selection criterion without looking at outcomes.

Without clipping the difference due to this exchange is a rank-one matrix $2d_j V_i$ in steps on the changed sources. Thus every active recipient sees the same sign-adjusted change $2A$ on a common query, with $A=\sum_{i:X_i\ne V_i}V_iU_i$. With clipping, the deviation in steps for an active row is bounded by the sum of its lost widths $\sum_{i:X_i\ne V_i}(2-W_{ji})$. We check this bound on all subsequent responses. Neither its sign nor the number of changed outputs implies a positive change in task performance.
