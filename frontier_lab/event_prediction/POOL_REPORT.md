# P3a | When can one group tell another which memory to read?

**Correctly routed evidence about a shared change helped at one step. The advantage reversed at twenty.** The same selector spikes went to the same number of cells in both conditions. Their destination determined whether the timing helped. This finding concerns conditional prediction in a synthetic process. The adaptive circuit did not beat strong causal estimators. No animal recording enters this result.

[Prospective design](POOL_STUDY.md) at dba9d7f · [wiring, biological precedents and numerical limits](../../neuron/streams/POOLING.md) · [formal identities](../../formal/Paula/Pooling.lean) · implementation at 2360ee369de3bdec1572f93f9c856821056f7a93

## Experiment

Each channel learns two estimates from its own observations at fixed rates. A disjoint group of four channels supplies a third quantity, the fraction of the fast estimate to express. A single spiking graph computes this fraction from their last four matured forecast errors. The fraction does not alter either learning rate. A downstream cell fires for at least 32 incoming spikes out of a possible 64. A comparison group with the same anatomy and different wires receives advice from the other field, which changes independently. A second contrast includes the recipient itself among the donors.

The four synthetic worlds differ in when high and low emission probabilities exchange. Within a world and birth every circuit receives exactly the same input. The four seeds, 11, 23, 44 and 77, vary both anatomy and events. Each of 12 physical circuit conditions runs for 6,144 observations at 10 ticks per observation, without resetting or replay during a life. Each horizon scores all 5,612 origins after acquisition with complete follow-up at all horizons. That yields 89,792 binary outcomes per seed and world. All comparisons pair the same positions. Four seeds provide limited replication. The 359,168 observations per world and horizon are correlated.

## A real but narrow gain

Mean squared probability error, smaller is better. Hindsight chooses the best constant mixing fraction separately per channel on the scoring outcomes themselves. Sign LS learns two fractions using only the focal channel's previous completed predictions, conditioned on whether the donor advantage at issuance was positive. Remote LS uses the very same delayed donor spike counts and window as the circuit with a continuous fraction instead of four slots. Neither observer participates in a neural decision.

| Shared changes, next observation | Intact | Opposite field | Fast | Hindsight | Sign LS | Remote LS |
|---|---:|---:|---:|---:|---:|---:|
| 11 | .1133724 | .1320844 | .1134457 | .1134131 | .1125813 | .1131530 |
| 23 | .1152318 | .1352723 | .1160532 | .1159947 | .1148292 | .1149937 |
| 44 | .1153541 | .1331837 | .1154424 | .1154117 | .1145986 | .1150571 |
| 77 | .1124269 | .1275290 | .1129312 | .1128999 | .1117448 | .1122246 |
| Mean | .1140963 | .1320174 | .1144681 | .1144298 | .1134385 | .1138571 |

All four passed the primary test. The routing gain was .017921 on average, ranging from .015102 to .020040. It exceeded the corresponding independent-world gain by .017731 on average, ranging from .014779 to .020269. Intact beat an equal blend (.132945) and even hindsight, though the latter margin was only .000041 on seed 11. The acquisition period separately favored fast (.119295 versus .121706).

After removing the mean residual across all 16 channels the routing gain was .016775. After removing each four-recipient group's own mean it was .014049. **Project out the initial sign direction within each group and the gain falls to .0000089, with two reversals in four seeds.** This last diagnostic uses generator information unavailable to the neural system. By construction a whole field's true conditional mean moves along a signed axis. The result localizes the information to shared change timing. It provides no evidence that independent innovations can be anticipated.

Actual neural responses changed on 17,842 positions. Intact made 46,652 errors versus 59,422 for displacement. Cutting the return on an unchanged live copy at origin 2048 changed the delivered count at 6,950 positions and altered 2,670 binary decisions out of 8,192 during the next 128 observations across seeds. The first effect appeared at the first eligible emission in every seed. Earlier layers retained their spikes. Acute and chronic cuts gave the slow output. Preventing learning or instruction erased both estimates. The self-including condition lost on probability error (.114408) yet made **15 fewer** binary errors than intact.

The benefit was present on average for both positive and quiet targets. Intact scored .114197 and .114174 versus .131844 and .132394 displaced. On origins immediately preceding a flip the order reversed (.654085 versus .611808). In the first 32 observations after the latest switch intact scored .163790 versus .212440, later .101287 versus .111268. Probabilities remained miscalibrated. For the lowest and highest deciles the mean forecasts were .047 and .953, while the actual event frequencies were .108 and .894 (51,588 and 52,419 cases).

## A spike can be necessary for a decision without improving the forecast

Write D for the recently realized advantage of fast over slow predictions and V for their squared disagreement. Retaining V beat a hard competition (.114562) in all four seeds, but only one seed beat a circuit receiving V from the other field (.114004). **The specific V-alignment claim failed.** Displacing D while preserving V made error worse in all four (.126954).

For a separate test enumerate all 4,096 twelve-bit histories. In 11,615 unordered pairs the same positive D accompanies different V and different decisions. Of those, 2,325 share their last four bits and 527 also have the same event count. Each pair can change the final response of at least one fixed recipient. The first qualifying broad pair differs in both count and suffix. It illustrates the mechanism without isolating those variables.

| Donor history | D | V | Fast slots | Delivered spikes | Recipient |
|---|---:|---:|---:|---:|---|
| 000000001010 | 47 | 17 | 4 | 32 | Fires |
| 001111000010 | 47 | 73 | 3 | 25 | Silent |

The focal history was 000000011111 both times. Its fast and slow counts were 8 and 1. At tick 112 the fourth comparator changed from +137/512 to −31/512 at threshold 1/1024. Its output altered the recipient at tick 117. Competition delivered 32 twice. Return cuts delivered 4 twice. An exhaustive history test can establish causal sensitivity without saying which decision has a better future outcome.

## Where it fails

Each entry is the equal-seed mean loss. The joint Bayesian comparator has privileged knowledge of the process family and its parameters. It has the same raw focal and donor observations, with no latent signs or switch events.

| World | Gap | Intact | Opposite field | Fast | Slow | Hindsight | Sign LS | Joint Bayes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared | 1 | .114096 | .132017 | .114468 | .191734 | .114430 | .113438 | .095007 |
| Shared | 4 | .128470 | .142896 | .126553 | .196286 | .126163 | .126250 | .107802 |
| Shared | 20 | .194304 | .190172 | .182783 | .217456 | .175852 | .177008 | .160257 |
| Independent | 1 | .121542 | .121732 | .113937 | .194389 | .113907 | .113990 | .103010 |
| Independent | 4 | .134043 | .134294 | .125983 | .199078 | .125651 | .125855 | .115053 |
| Independent | 20 | .189488 | .189672 | .182736 | .221045 | .176439 | .177764 | .164718 |
| Stationary | 1 | .092058 | .091960 | .096097 | .090669 | .090659 | .091569 | .089793 |
| Stationary | 4 | .092098 | .092175 | .096007 | .090665 | .090651 | .091607 | .089807 |
| Stationary | 20 | .092189 | .092219 | .096067 | .090673 | .090661 | .092089 | .089796 |
| Pulse | 1 | .096588 | .096491 | .100928 | .095108 | .095100 | .096062 | .094319 |
| Pulse | 4 | .096667 | .096710 | .100840 | .095106 | .095094 | .096106 | .094332 |
| Pulse | 20 | .096683 | .096730 | .100809 | .095091 | .095080 | .096565 | .094321 |

Both LS comparators beat intact in every seed at the primary endpoint. Continuous fast alone beat intact on 11 and 44. Applying the same gate to unrounded estimates reduced mean loss to .113723. A competitive claim fails even before comparison with the informed observer.

The graded loss identity verified to 10⁻¹². At the shared one-step endpoint the covariance benefit was .020333, opposed by .017065 from departing from the constant mean fraction, with a further .003565 benefit from intermediate slots. The net timing advantage over that constant was .006832. At twenty steps the covariance became negative (−.001245). The corresponding net advantage was −.017509. These contrasts concern the realized mean duty fraction. The hindsight benchmark fits a different constant to each channel.

An exploratory check suggested a follow-up. In the 32-observation post-switch stratum, the mean fast slot fraction fell from .789 at gap one to .285 at gap twenty. At twenty the loss from correct routing in this stratum outweighed its later benefit. The current experiment changes the interval between each donor forecast and its outcome at the same time as the recipient forecast horizon. Separating the two needs a prospective test.

## Reproduction

Use a checkout of 2360ee3, the locked Python environment and the compiled stream extension described in the [stream notes](../../neuron/streams/README.md). The first study invocation checks wiring without exposing a life. The order file must contain all 48 jobs. Run with a new output path. A sequential equivalent of the four-worker run follows.

```sh
uv sync --locked --extra dev
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
uv run python -m frontier_lab.event_prediction.pool_study "$out/data" freeze > "$out/order"
while read -r seed condition
do
  uv run python -m frontier_lab.event_prediction.pool_study "$out/data" record "$seed" "$condition" || exit 1
  uv run python -m frontier_lab.event_prediction.pool_study "$out/data" verify "$seed" "$condition" || exit 1
done < "$out/order"
uv run python -m frontier_lab.event_prediction.pool_score "$out/data"
uv run python -m frontier_lab.event_prediction.pool_score "$out/data" --verify
```

The original 48 graphs used 12,419 cells and 116,805 contacts each. First pass and replay together used 840.1 process CPU seconds in the recorded jobs. Maximum recorded process RSS was 352,157,696 bytes. On this machine the four-worker run including preflight took about four minutes plus two scoring passes. Reconstructing all 9,216 spike chunks covering 11,796,480 ticks in the first pass matched their actual packed digests. No near-boundary rate occurred in these trials. Two independent checks against raw trajectories verified the challenge, neural measures and comparisons. Pre-run fixes corrected a floating point tie check, a disconnected manipulation in the builder and underflow in an observer. None involved cohort outcomes. Scoring the same archive twice produced byte-identical reports. A fresh run has its own provenance, including hashes covering wall time, CPU and peak memory, so its report digest can differ on the same machine. Compare the scientific fields separately.

* Study manifest SHA-256 `fac2f7856cc6c6338e4f8c3fc7802f3a16a67e939ff56e1f4cb0a19b07491f97`
* Report SHA-256 `e8560407b0bc941932c66f384672121cd7435a27d972861305b697b976d707d3`
