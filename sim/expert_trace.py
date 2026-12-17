"""Rank before rounding. Use the host router with an identity lookup."""
from random import Random

from sim.expert_router import route

rng = Random(1616)
for i in range(512):
    bound = (8, 16, 24, 31)[i % 4]
    scores = [rng.randrange(-(1 << bound), 1 << bound) for _ in range(64)]
    if i == 0:
        scores = [-2**31]*64
    if i == 1:
        scores = [2**31-1] + [-2**31]*63
    if i == 2:
        scores = [0, -127, -128, -384] + [-2**31]*60
    if i % 5 == 4:
        scores[1:8] = [max(scores)]*7
    for value in scores:
        print('%08x' % (value & 0xffffffff))
    for expert, weight in route(scores, 4, [1 << 30] + list(range(1,4097))):
        print('%08x' % (expert << 16 | (0 if weight == 1 << 30 else weight)))
