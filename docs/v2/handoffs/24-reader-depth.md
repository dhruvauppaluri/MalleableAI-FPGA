# 24 · Four outstanding bursts per lane

Run `make formal-v2-reader-witness` for both lane address modes.
Yosys found a legal trace in each mode with four accepted bursts still
queued on **each** lane at step 12 and output consumed at step 15.
The model uses 16-bit addresses, two lanes, four-byte data, eight-byte
stripes, bursts of up to two beats and queue depths of eight.

`make formal-v2-reader-safety` adds a separate 14-step check of all
assertions without the occupancy or output constraints. It can take hours
and is opt-in. The deeper proof is pending. Reachability alone cannot
establish ordering or data integrity. The [routine bounded checks](05-lane-ordering.md)
remain part of `make formal-v2-dma`.
