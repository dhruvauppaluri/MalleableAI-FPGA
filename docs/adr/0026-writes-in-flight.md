# ADR-0026: Cache writes in flight

Status: on the card, measured on 2026-12-26 ([results](../v2/evidence/heads-together-20261226/README.md)). Cycle counts below are from simulation.

`SEQ_APPEND` writes 16 entries a layer (eight heads, a key and a value). It waited for the response of each before it sent
the next: 622 cycles in simulation, for each position lane. Nothing needs that order. The command ends when all responses
are in, so whatever reads the cache afterwards sees every write, as before.

With the byte cache the engine now has up to 15 bursts without a response. `hbm_lane_fabric` keeps the response of each
lane until the engine has counted it, because entries of different heads go to different ports. A failed write stops the
append after the responses still due, so none is left for the next command. A core reset already counts the open writes of
every port and drains them. The other builds keep one open write.

`SEQ_APPEND` of a layer: 622 to 317 cycles in simulation, exact results, with 28 aborted runs and five failed writes
(`make test-f2-spans`).
