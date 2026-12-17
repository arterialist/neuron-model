# Deep local learning on recorded inputs

**D1 failed to establish a useful gain from depth. The SSC panel is withdrawn.** These are development results for the [restricted PAULA hierarchy](../../neuron/streams/HIERARCHY.md). They say little about the full neuron, and they do not evaluate the earlier PAULA+ALERM networks.

## The original endpoints

The [protocol](PROTOCOL.md) required both increases in depth to help on all four seeds with mean gains of at least one percentage point. The table shows the treatment that reactivates the presynaptic pattern in each layer (`fresh`). Percentages are means over 11, 23, 44 and 77. The same examples are used in different orders. Each depth uses a total of 192 hidden principal cells. The cut removes the descending teaching path. The comparator receives no neural activity.

| Task | Scored per seed | One layer | Two | Three | Three with cut | Simple comparison |
|---|---:|---:|---:|---:|---:|---:|
| DVS Gesture classification | 213 | 10.68 | 12.56 | 13.50 | 9.27 | 22.77 centroid |
| Fashion-MNIST classification | 1,021 | 44.05 | 33.67 | 25.83 | 36.02 | 68.12 centroid |
| SHD classification | 1,784 | 11.56 | 8.95 | 8.37 | 8.97 | 28.20 centroid |
| DVS Gesture prediction | 96,256 | 43.75 | 48.30 | 49.08 | 45.79 | 61.73 persistence |
| SHD prediction | 105,280 | 24.80 | 25.10 | 26.03 | 31.16 | 75.04 persistence |

Classification is accuracy on held-out training examples with a supervised token during acquisition. Prediction is balanced accuracy on the next sensory bits across channels and time, with no tokens. The rows are different tasks. The prediction denominators count correlated channel observations from 64 recordings each. A causal third-order frequency baseline obtained 78.74% and 75.72% balanced accuracy on DVS and SHD respectively.

Three-layer gesture classification ranged from 8.92% to 17.37%. The cut did better on seed 44. On Fashion-MNIST, the cut did better on **all four** seeds. Passing a test of transmission inside this circuit does not resolve either failure.

## A competing explanation for failed prediction

The induction signal here is a change in the observed bit. Let `x = 2Y(t−1) − 1` be a copy of the previous observation in signed form. Then `x · (Y(t) − Y(t−1))` is −1 on every transition and zero on every repeat. At this contact the unclipped rule always pushes against persistence, even when persistence is a good forecast. This is an exact statement about that feature. A changing deep representation need not be a copy. In the recorded SHD control, replacing transition conditioning with the current signed observation raised the three-layer result from 26.03% to 73.56%, still below persistence. On DVS the corresponding result was 50.00%. Neither result establishes useful deep credit assignment.

This implementation also uses one-tick membrane constants and cooldowns, fixed terminal release and prescribed phases for the association. The weights, delayed impulses and recurrent state persist. The experiment cannot establish a benefit from membrane integration or retrograde adaptation. The relevant scientific test remains transfer to unfamiliar examples when an additional layer actually learns.

## SSC correction

The frozen experiment at [ac288fc](https://github.com/arterialist/neuron-model/tree/ac288fc/frontier_lab/local_learning) selected the first 5,120 rows of a class-ordered training file. The first 4,096 contained 2,885 examples of class 0 and 1,211 of class 1. Every one of the next 1,024 belonged to class 1. Shuffling within the two groups could never repair that. Exclude the original SSC association, forecast and downstream interventions from cross-corpus claims. Their records remain available as failed development runs.

[Current loading code](design.py) draws the two disjoint memberships from a fixed permutation of the 75,466 training row IDs before reading any labels. The forecast loader never opens the labels. Supervised acquisition and scoring check the training and scored class counts separately, including the three-record warmup exclusion. This is an internal development split without a speaker-disjoint guarantee. The official validation and test members stay closed. Version 2 is a changed design. None of the old scores carry over.
