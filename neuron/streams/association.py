"""Record associations with positive-only instruction on standard PAULA contacts.

This is wiring, not an external store. Read ASSOCIATION.md for the event
contract, especially exclusion of simultaneous context releases.
"""
from collections.abc import Sequence
from dataclasses import dataclass

from .graph import Cell, Graph


@dataclass(frozen=True)
class Association:
    cells: range
    multiple: range
    width: int

    def outcomes(self, index: int):
        if not 0 <= index < len(self.multiple):
            raise IndexError("unknown input group")
        return self.cells[index*self.width:(index+1)*self.width]


def association(g: Graph, name: str, inputs: Sequence[Sequence[int]], outcomes: Sequence[int],
                *, frozen=False) -> Association:
    """Rows of mutually exclusive caller axons. One teacher per target column.

    Fresh inputs and teaching-only pulses should arrive at different times.
    Registration requires a replay of just the addressed cue simultaneous
    with the teacher. Neither the address nor a read time comes from Python.
    """
    groups = tuple(tuple(group) for group in inputs)
    targets = tuple(outcomes)
    if (not groups or not targets or len(targets)>999 or
            any(not 1<=len(group)<=4093 for group in groups) or
            len(set(targets))!=len(targets)):
        raise ValueError("invalid association geometry")
    for group in groups:
        if len(set(group))!=len(group) or set(group).intersection(targets):
            raise ValueError("duplicate or overlapping inputs")
        if any(not 0<=i<len(g.cells) for i in (*group,*targets)):
            raise IndexError("unknown association input")
    cells = g.population(name+".support",len(groups)*len(targets),
                         Cell(.5,eta=0. if frozen else .5))
    many = g.population(name+".multiple",len(groups),Cell(1.5))
    result = Association(cells,many,len(targets))
    for i,group in enumerate(groups):
        for teacher,dst in zip(targets,result.outcomes(i),strict=True):
            for src in group:
                g.connect(src,dst,0.,mod=(1.,0.))
            g.connect(teacher,dst,1.,mod=(0.,1.))
            g.connect(dst,many[i],1.)
    return result
