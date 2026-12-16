"""Sensory consequences of an action inside a unified graph.

Every possible efferent channel projects to every sensory channel. There
is no motor-to-sensory correspondence in the wiring. Only the selected
action evokes an early prediction. Recurrent spikes retain the latest
prediction per action for prospective use on later choices.
"""
from dataclasses import dataclass

from .graph import Cell, Graph
from .prediction import Predictor, doublets


@dataclass(frozen=True)
class Reafference:
    predictor: Predictor
    memory: range
    positive: range
    omission: range
    bins: int
    channels: int
    actions: int

    def indices(self, action, channel):
        if not (0 <= action < self.actions and 0 <= channel < self.channels):
            raise IndexError("unknown action or sensory channel")
        k = self.bins * (self.channels*action + channel)
        return range(k, k+self.bins)


def reafference(graph: Graph, name: str, actions, senses, *, period, motor_tick,
                recall_tick, bins=8, eta=31/256, frozen=False,
                drop_teaching=False, drop_echo=False, no_retention=False):
    """Wire a prospective response and two opponent error pathways.

    Time is relative to a regular afferent spike opportunity at tick zero.
    A single spike among actions occurs at motor_tick. It forecasts the
    next afferent volley at motor_tick + 3. The output is reactivated at
    recall_tick of each subsequent cycle until that action is taken again.
    """
    if not 0 <= recall_tick < motor_tick or not motor_tick+3 < period <= 63:
        raise ValueError("forecast must precede next input and recall must precede action")
    n, c = len(actions), len(senses)
    cue = [[a] for a in actions for _ in senses]
    targets = [s for _ in actions for s in senses]
    pred = doublets(graph, name + ".model", cue, targets, bins=bins, lag=period-motor_tick,
                    eta=eta, frozen=frozen, drop_echo=drop_echo, drop_teaching=drop_teaching)
    mem = graph.population(name + ".recall", n*c*bins, Cell(.5))
    pos = graph.population(name + ".unexpected", c*bins, Cell(.5))
    neg = graph.population(name + ".omitted", c*bins, Cell(.5))
    projection = Reafference(pred, mem, pos, neg, bins, c, n)
    lead = period - (motor_tick+3)
    for j, sensor in enumerate(senses):
        for b in range(bins):
            post = j*bins+b
            graph.connect(sensor, pos[post], 1.)
            graph.connect(sensor, neg[post], -1.)
            for i, command in enumerate(actions):
                k = projection.indices(i, j)[b]
                early = pred.forecast[k]
                # Simultaneous old spike, action collateral and fresh estimate.
                # Unchosen pathways reverberate. A choice erases just its own
                # previous volley. The early estimate can fire despite the veto.
                graph.connect(mem[k], mem[k], 0. if no_retention else 1., delay=period-1)
                graph.connect(command, mem[k], -1., delay=period-motor_tick+recall_tick-1)
                graph.connect(early, mem[k], 2., delay=lead+recall_tick-1)
                # Opponent populations emit the positive and negative parts
                # of the difference between measured and forecast spikes.
                graph.connect(early, pos[post], -1., delay=lead)
                graph.connect(early, neg[post], 1., delay=lead)
    return projection
