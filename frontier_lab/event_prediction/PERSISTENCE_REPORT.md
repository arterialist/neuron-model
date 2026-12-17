# How confirmation of a past error controls later synaptic writes

**P4a, synthetic evidence.** A spiking population stored a clipped history of how often unexpected activity persisted. An innate rule used that memory to accelerate plasticity in a different group. All eight seeds passed the primary test on lasting versus transient changes. **None passed the competitive test.** Predicting a new regime, estimating its duration and predicting the next bit are distinct problems.

[Registered tests and definitions](PERSISTENCE_STUDY.md) · [Mechanism, motivation and prior work](../../neuron/streams/PERSISTENCE.md) · [Proofs](../../formal/Paula/Persistence.lean) · [Runner](persistence_study.py) · [Scoring](persistence_score.py) · [Table export](persistence_tables.py)

## A change in storage

Four donors each predict their own next bit. At least three simultaneous discrepancies constitute a group signal. A local contact in the group records whether a majority of the mistaken channels repeated the unexpected bit on the following observation. It starts at 3/8, moves up or down by 1/8 after a signal and saturates at 0 or 1. At a new signal a pre-credit weight of at least 1/2 permits fifteen additional pairs of synaptic activations in four recipients. Each recipient always receives one pair. Only its own observation drives the content of its update. The donors convey permission to repeat. Their grouping within a field is innate.

Take w at the last instructive activation, before neutral read decay. For current bit x the next credit and read pair gives w′ = w + L(x − w), with L = 63/1024. Sixteen give the same form with H = 1 − (1 − L)¹⁶ ≈ .63794. One burst can thus replace more than half of the old estimate. The repeated inputs carry no new evidence. Quantization uses sixteen threshold cells. A further cell emits a spike when nine or more of them fire. All estimates, instructor spikes, eligibility, permission and responses in an intact life belong to one neural graph. The [scalar alternatives](persistence_observers.py) read completed records and have no return path.

The order experiment separates **when information is stored** from **which estimate is read**. Fixed donor histories with identical input counts induced pre-credit weights 1/2 and 1/4 at the critical event. With high confidence, putting the burst on the first rather than the second observation of a pair x,y changed the final continuous estimate by

    Δ = (H − L)(x − y).

At phase 37 of the second observation, before the final neutral read, the 10 and 01 differences were +.57642127 and −.57642127. For 00 and 11 they vanished to numerical precision. Both orders delivered 34 positive teaching events to the group over the two observations. Individual contacts could receive different numbers and firing histories could differ even at equal final weight. Low confidence abolished the effect. The unconditional mismatch gate produced the effect on both histories. Rotating identities, counting ON inputs or removing counter credit abolished it on both.

All 120 paired checks across five circuit variants agreed with their assigned predictions. Maximum order discrepancy was below 2.23 × 10⁻¹⁶. A cut before phase 5 prevented the strong update and a cut before phase 6 left it intact. After removal of the permission path, further obligatory writes reduced the difference by the predicted factor (1 − L) at each observation, within 3.34 × 10⁻¹⁶ over 24 observations. Each of four tested recipient paths lost 660 permissions across the intact tail comparisons. For a high-confidence 10 after eleven zeros, the two downstream spikes first agreed at tail observation 9 when the tail began with zero and at 14 when it began with one. They later disagreed again. After all ones the two mixed pairs never converged in spike output during this tail. A single read can hide retained information.

### When does the strong write help?

Take the measured strong and weak forecasts qH and qL on the same prefix. Their expected Brier improvement is (qH − qL)(2μ − qH − qL) for a future bit of mean μ. In the intervention assay a deviation persists with probability θ. The next bit repeats the deviation with probability .1 + .8θ. The table gives conditional gains from strong writing and the persistence at which the two choices have equal risk. The pulse below is the current recipient bit. These threshold values belong to this preparation.

| Prior recipient input | Pulse | qH | qL | Crossing θ | Gain at 0 | Gain at 1 |
|---|---:|---:|---:|---:|---:|---:|
| Zeros | 0 | 0 | 0 | All tie | 0 | 0 |
| Zeros | 1 | .625 | .0625 | .30469 | −.27422 | .62578 |
| Ones | 0 | .1875 | .5000 | .69531 | −.34766 | .15234 |
| Ones | 1 | .8125 | .5625 | .73438 | −.29375 | .10625 |
| Alternating | 0 | .0625 | .1875 | .96875 | −.19375 | .00625 |
| Alternating | 1 | .7500 | .2500 | .50000 | −.40000 | .40000 |

In each of eight sets of 4,096 next-bit draws, the alternating prefix showed the two required signs for both pulse types. For pulse 0 the observed gains at θ = 1 ranged from .00507 to .00842. The corresponding pulse 1 range was .39526 to .40869. The same draw was reused across paired signs, shifts, prefixes and θ values. These draws arrived only in the risk computation. **Even a perfect estimate of the donors’ persistence could give the wrong write decision for a particular recipient.** At θ = .75 the two alternating-prefix recipients above favor opposite choices. That is a prediction of the measured forecasts, independent of any estimate the donors made.

## Online forecasts

Each of 1,200 lives had 8,212 successive observations of 16 channels, 48 neural ticks per observation, 735 cells and 2,673 allocated input ports. Each seed had paired inputs across the 15 interventions. In the shared conditions, a common event inverted the high and low rates .9 and .1 across a field of eight. The same change could disappear immediately or persist. Channels had independent emission noise given these rates. No event, polarity, time-of-change or fate label reached the graph.

We scored origins 512–8191 inclusive, 122,880 channel–origins per seed and world, without resets. G is observed mean squared probability error on the bit at the indicated offset. C averages the conditional risk using true generator probabilities at issuance, including the fate of the current change. Both use the same forecasts. C is available to the evaluator alone. A positive gain means the comparator had higher loss. A strict decision required every seed to clear the registered margin. No individual time-bin significance tests.

| Seed | Lasting G | Gain over one pair | Over displaced | Over unconditional | Over ridge | Transient G | Over unconditional in transient | Lasting event duty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | .105258 | .020831 | .023352 | −.000291 | −.002041 | .099291 | .018944 | .886179 |
| 23 | .104504 | .021188 | .022189 | −.000340 | −.001412 | .097446 | .017827 | .921053 |
| 44 | .104138 | .025197 | .027503 | −.000058 | −.001674 | .098830 | .019374 | .902344 |
| 77 | .101436 | .020020 | .022250 | −.000438 | −.001199 | .096778 | .016008 | .907767 |
| 101 | .103733 | .021942 | .024344 | −.000167 | −.001299 | .098023 | .017011 | .923423 |
| 131 | .103493 | .021163 | .022137 | −.000300 | −.001444 | .098340 | .017182 | .909483 |
| 157 | .104364 | .024823 | .026234 | −.000067 | −.000815 | .098308 | .017863 | .960526 |
| 193 | .102426 | .020843 | .022877 | −.000037 | −.001309 | .097766 | .016892 | .957944 |

At offset 1, the primary gains in C were .022169 [.020162, .025340] over one pair and .024020 [.022057, .027531] over displaced in lasting, and .017718 [.016118, .019625] over unconditional in transient. Brackets give ranges over seeds. Both G and C tied the one-pair estimator in every transient run. No high rate occurred during the scored transient origins, including all 7,328 channel positions with events. Sixty recipient positions had rapid writes outside the scored origins over those eight lives. Lasting mean event duty was .92109. All primary margins and the history, timing and endpoint checks passed.

### What the interventions isolate

Moving the exact same number of rapid writes at each observation to a different field removed their benefit. The excess gain of correct placement in lasting over individual was .023861 [.022147, .027503] for G and .024023 [.022036, .027531] for C. Displacement matched repetition count while changing how often a repetition coincided with a positive instructor. Across the eight lasting lives there were 11,135,872 positive instructor arrivals in intact versus 11,152,672 in displaced. The balanced order assay above removes this aggregate difference in the two probe observations.

| Comparator, lasting at offset 1 | G | Mean gain G | Minimum | Maximum | Mean gain C |
|---|---:|---:|---:|---:|---:|
| Delayed one observation | .107014 | .003345 | .002646 | .003948 | .003374 |
| Current count alone | .135828 | .032159 | .030199 | .034718 | .032020 |
| Rotated predicted identity | .134583 | .030914 | .023484 | .035404 | .030919 |
| Extra activations without extra teacher | .125212 | .021543 | .018679 | .024594 | .021696 |
| Two consecutive group signals | .108493 | .004824 | .003907 | .006391 | .004876 |
| Always repeat | .138175 | .034506 | .033830 | .035267 | .034419 |
| Select separately stored rates | .118600 | .014931 | .013739 | .017329 | .015125 |
| Previous P3 selector | .115408 | .011739 | .010670 | .013924 | .011835 |
| Expert mixture with fixed share | .112946 | .009277 | .008263 | .010671 | .009312 |
| Unconditional response to group signal | .103456 | −.000213 | −.000438 | −.000037 | −.000208 |
| Recursive ridge | .102270 | −.001399 | −.002041 | −.000815 | −.001367 |

The extra history also beat consecutive signals in transient by .000262 [.000089, .000618] in G and .000236 [.000055, .000564] in C. The binary receiving cell made .114892 versus .160562 errors per position for intact versus displaced in lasting. The corresponding transient comparison with unconditional gave .105908 versus .141101. Expected error pairs were .114200 versus .160177 and .105556 versus .140760. Making eight spikes sufficient instead of nine changed 2,850 binary responses on scored lasting origins while leaving the forecasts intact. Intact had no ties on scored transient origins. The unconditional rule had 15,339.

Count and rotated gave no permission on the focal projection in the balanced assay. The reverse projection was active on 16 of 48 tapes for each. Count and rotated sent rapid writes on 250,564 and 267,120 recipient positions respectively in scored lasting streams, compared with 22,328 for intact. They perturb both selectivity and exposure. In lasting, intact made 1,401,656 pairs over all samples, 695,992 on ones and 705,664 on zeros. It used 44,852,992 cue receipts, 40,872,323 spikes and 129,048,351 axonal deliveries. Mandatory used 1,051,136 pairs and 33,998,847 spikes. A successful timing manipulation has a measurable cost.

## Where the benefit ends

| Condition | G₁ | C₁ | G₄ | C₄ | G₂₀ | C₂₀ | Best eligible mean G₁ | Its G₁ |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Lasting | .103669 | .103056 | .117140 | .115651 | .179198 | .174585 | Ridge | .102270 |
| Transient | .098098 | .097740 | .098071 | .097740 | .098053 | .097740 | Jeffreys | .094726 |
| ¼ lasting | .106274 | .105792 | .109085 | .108857 | .123995 | .124673 | Ridge | .098498 |
| ½ lasting | .110488 | .110066 | .116613 | .116025 | .147347 | .145788 | Ridge | .100323 |
| ¾ lasting | .107061 | .106373 | .117002 | .115586 | .164457 | .160121 | Ridge | .101657 |
| Alternating | .103487 | .103114 | .109659 | .108917 | .139048 | .136008 | Ridge | .099824 |
| Individual | .124509 | .124137 | .135253 | .134812 | .185523 | .184765 | Fixed share | .112365 |
| Fixed | .093207 | .093189 | .093173 | .093189 | .093165 | .093189 | Jeffreys | .089964 |
| Synchronous | .115819 | .114770 | .115677 | .114770 | .115594 | .114770 | Jeffreys | .110327 |
| Independent | .113621 | .113209 | .113569 | .113209 | .113553 | .113209 | Jeffreys | .109856 |

The same forecast goes to all three horizons. A single origin at offset 20 concerns just the twentieth future observation. Best eligible excludes privileged generative models, hindsight and arithmetic versions of the candidate. All entries are equal-seed averages.

**The competitive criterion failed in all eight seeds.** Of 41 eligible comparisons on lasting G₁ and C₁, intact beat all except the unconditional gate and recursive ridge. Both of those won every seed. Ridge used 21 causal descriptors, including the current permission and mismatch count. The comparison matched observations and allowed an external fit only as an observer. Computation and anatomy differ. A post-study check solving the regularized normal equations directly reproduced the primary ridge losses. Even rounding ridge to sixteenths left mean advantages .001308 in G and .001270 in C in that check. In the registered scores, full-precision ridge beat intact on both risks in all 240 combinations of seed, world and horizon. These combinations are dependent. The arithmetic implementation of the same writes tied the emitted forecasts on the same grid. Removing quantization gave .103282 for lasting G₁. A privileged filter with access to the true generative law and four other channels reached .095553.

### Timing and channel identity

On the event row in lasting, mean G₁ dropped from .566453 with one pair to .241304 with learning from the other group. At lags 1–3 it fell from .466018 to .152317. By lag 32 and later, including origins with no prior change, G₁ was slightly higher in intact, .099281 versus .098522. In transient the unconditional gate scored .395351 on the event row and .324672 at lags 1–3 against .101342 and .098239 for intact.

Remove each four-channel group's mean residual before measuring squared error. The lasting gain over one pair was still .019213. Then project away the centered vector of **initial high versus low polarity** in each group. The gain became **−.001863** [−.002242, −.001429], and the gain over displaced was .000024 [−.000405, .000226]. These projections use privileged information only after recording. A single latent reversal can move two channels in opposite directions. Subtracting the group mean alone would miss that common cause. The gain concerns coordinated reversals. It does not establish prediction of independent noise.

### Persistence is an environment property here

There were 916 common perturbations over the scored lasting origins and the same number on paired transient tapes. Each perturbation reached two donor groups. In lasting the group signals covered 2,192 recipient positions with three errors and 4,636 with four on event rows. The counter admitted 6,744 of these 6,828. On other rows 15,584 of 15,804 received rapid writes. The corresponding transient counts were 0 of 6,944 and 0 of 3,824. A row without a new shock can still carry the consequence of a recent shock.

Partition each donor history at physical perturbations, ending before the next one or the end of scoring. Of 1,832 such group segments in lasting, 1,750 contained multiple payments, compared with 613 in transient. A segment can also contain unrelated noise. A confirmation needs no new error. In a post-study check of credits from scored lasting origins, 39 of 1,221 actual counter increases came with zero errors in the group at payment. In seed 11, channels 8, 9, 10 and 13 emitted 1101 at both 815 and 816. Their error count fell from four to zero. The counter rose from 3/8 at the pre-credit read at 816 to 4/8 at 817. In the full lives 3,314 of 6,012 lasting payments and 2,567 of 2,876 transient payments left an already saturated counter unchanged. This memory cannot be read as a posterior probability of independent events.

When the chance of lasting was ¼, ½ and ¾, mean event duty was .1610, .5607 and .8583. The simpler two-consecutive-signal alternative scored .100698, .103430 and .105858 in G₁. It beat intact in 8, 8 and 7 seeds respectively. Pooling confirmation across past shocks can disadvantage the learner when the current shock might have either fate.

### Changing regime without a reset

The four blocks alternate lasting and transient in that order. Each first half has 1,024 origins except the initial half, which has 512 scored origins after acquisition. The final two rows combine late windows of each type. Duty is the fraction of recipient positions receiving rapid writes on event rows, averaged over seeds.

| Block and half | G₁ | One pair | Unconditional | Consecutive | Duty |
|---|---:|---:|---:|---:|---:|
| 1, early | .103313 | .122016 | .102358 | .106102 | .866667 |
| 1, late | .104460 | .126885 | .103835 | .108424 | .872183 |
| 2, early | .106849 | .099334 | .115434 | .099300 | .463419 |
| 2, late | .098649 | .098649 | .116540 | .098889 | .000000 |
| 3, early | .109357 | .126456 | .102728 | .106668 | .638359 |
| 3, late | .103275 | .127306 | .103032 | .108567 | .907801 |
| 4, early | .105044 | .098343 | .117232 | .098499 | .346274 |
| 4, late | .096861 | .096861 | .113977 | .096943 | .000000 |
| Lasting late | .103868 | .127095 | .103434 | .108496 | .891749 |
| Transient late | .097755 | .097755 | .115259 | .097916 | .000000 |

The late transfer criteria passed all eight seeds on both risks. The median first post-credit observation on the appropriate side of threshold, in zero-based offsets within the four blocks, was 51, 445.5, 175.5 and 387 respectively over 32 counters per block. One was already on the correct side when the first transient block started. First crossing did not guarantee continued agreement. The final state was on the appropriate side for 31, 32, 32 and 32 counters. Over **all** scored origins the consecutive rule beat intact in seven seeds. A late-window test misses much of the cost of adapting.

### Bias from selective repetition

Two further worlds had rare-bit probability 1/8 and no temporal predictability given the initial polarity. Innovations either coincided throughout a field or were independent. With synchronous events the unconditional rule repeated on 129,912 of 983,040 scored recipient positions. The learned counter reduced this to 816. The corresponding independent counts were 7,928 and 24.

| Condition | Rule | Mean probability assigned to rare sign | Mean squared deviation from 1/8 | G₁ |
|---|---|---:|---:|---:|
| Synchronous | One pair | .126201 | .003845 | .114163 |
| Synchronous | Unconditional | .572497 | .248023 | .357365 |
| Synchronous | Intact | .130081 | .005395 | .115819 |
| Independent | One pair | .125569 | .003821 | .113610 |
| Independent | Unconditional | .125023 | .006458 | .116233 |
| Independent | Intact | .125580 | .003834 | .113621 |

The larger bias and excess risk, the interaction with synchrony and suppression by the counter passed in every seed. The single-pair estimate still had the lowest error of these three for both conditions. For effective rate A, bit X, and continuous memory before and after updating W and W′, the finite-sample identity

    mean(W′ − W) = mean(A) [mean(X) − mean(W)] + Cov(A,X) − Cov(A,W)

held channel by channel for intact and unconditional to within 4 × 10⁻¹⁷ in the registered arithmetic. Sending the gate through other cells cannot guarantee independence of A and X. Selective repetition can even make the rare sign look more frequent than the common one. This is a falsifiable failure mode for adaptive writing in correlated populations.

## Reproduction and limits

The [protocol](PERSISTENCE_STUDY.md) was locked at `9b3c396`. Use `bc254ad8e3c7194c86843bd34ef8a31f1a871847` for **all** measurement and scoring operations. Program-source identity includes other Python files in this directory, so keep the later optional table exporter in a separate checkout or use it after both scores. Build the native extension with the pinned project environment. Here we used Python 3.13.12, NumPy 2.4.4 and macOS arm64. Prepare both repository roots with `uv sync --frozen` and Rust available. Start from the study revision with its environment active. Set REPORT_ROOT to the absolute path of the separate report checkout with the same native extension. Use new directories and keep all 121 jobs per pass, including the separate intervention job.

```sh
set -eu
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
run=$(mktemp -d)
driver=frontier_lab.event_prediction.persistence_study
python -m "$driver" "$run/data" freeze > "$run/order"
python -m "$driver" "$run/data" prepare
for op in record verify
do
    xargs -n1 -P4 python -m "$driver" "$run/data" "$op" < "$run/order"
done
python -m frontier_lab.event_prediction.persistence_score "$run/data" "$run/score1"
python -m frontier_lab.event_prediction.persistence_score "$run/data" "$run/score2"
diff -qr "$run/score1" "$run/score2"
cd "$REPORT_ROOT"
export PYTHONPATH="$PWD"
"$PWD/.venv/bin/python" -m frontier_lab.event_prediction.persistence_tables "$run/score1" "$run/score2" "$run/tables"
```

Both complete simulations matched, including spike and analog witnesses, and both score directories agreed byte for byte. The 240 short interventions accompanied the 1,200 lives. The 38,258 marked near-boundary comparisons occurred only with always, rotated and count. Each agreed with its rational predicate. The smallest observed margin there was about 1.78 × 10⁻¹⁵. These checks provide no guarantee on other trajectories. Independent reconstructions covered the streams, timing comparisons, neural losses, decision gates and several native replays. The matching environment, versions and raw evidence matter.

| Pass | Elapsed s | CPU s | Reported peak bytes |
|---|---:|---:|---:|
| Record | 334.53 | 1329.57 | 495,304,704 |
| Verify | 332.04 | 1320.45 | 495,206,400 |
| Score 1 | 221.38 | 221.26 | 459,735,040 |
| Score 2 | 220.88 | 220.76 | 485,801,984 |

The first two rows use four single-thread workers. Their peak is the largest process, without summing concurrent memory. Costs include recording or checking. The post-study CSV export contains 400,861 data rows across sixteen tables, including per-seed values, ranges, gains, all losses, counter payments, changes, lag strata, cold starts, calibration, residuals, ties, exposure and causal interventions. Arrays in cells are JSON. Empty loss fields on zero observations have no estimate. In the calibration table, divide the three sums by the corresponding count to get a bin mean. Equality cases include last bit and unit rate, frozen and no teacher and silence, mandatory and no counter, and identical forecasts with the alternative tie rule.

| Local SHA-256 | Digest |
|---|---|
| Freeze | `6c06be8ef6b948b1f98c91910cad3825364dae3743347e414e5c40f98fb57c08` |
| Inputs | `455177390cd3c501268a18f391fea4803ce65b74a9a065f595dfcde2faa0dd84` |
| Score manifest | `5452420eec59fb1bcd5aa03a0f7665c39de693e66c02d5914758d1041f15f89b` |
| CSV index | `1d1fb7d0530cd5ce5edd78bff5413d4642cb44ebc296f2e68597e0cf6ad458fe` |

A changed binary, source path or timing receipt can change provenance hashes. This experiment tests a local update mechanism and its failure under correlated inputs. It uses a designed generator, binary observations, a fixed neural cadence and a supplied anatomical partition. It supplies no result on animal or human recordings.
