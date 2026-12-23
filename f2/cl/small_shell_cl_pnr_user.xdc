# Floorplan inside the shell's customer region, read before opt_design.
# HBM is at the bottom, SLR0. The weight engine's slices sit beside it, side A and its scratch
# memory in the middle, side B in SLR2. Every other cell goes where the placer puts it, so the
# engine's control and the sequence engine can end up between the sides and the slices, and no
# wire has to cross two boundaries. Without this, the two-sided build (SIDES=2) put a third of the slices
# in SLR2 and both sides in SLR1, and missed 250 MHz by 0.84 ns after placement.
set_property USER_SLR_ASSIGNMENT SLR0 [get_cells {WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice*.unit}]
set_property USER_SLR_ASSIGNMENT SLR1 [get_cells {WRAPPER/CL/CORE/core/side_a WRAPPER/CL/CORE/core/scratch_ram}]
set_property USER_SLR_ASSIGNMENT SLR2 [get_cells {WRAPPER/CL/CORE/core/second_side.side_b WRAPPER/CL/CORE/core/second_scratch.scratch_ram WRAPPER/CL/CORE/core/second_scratch.writes}]
