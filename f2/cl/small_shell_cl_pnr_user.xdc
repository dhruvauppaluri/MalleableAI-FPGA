# Floorplan inside the shell's customer region, read before opt_design.
# HBM is at the bottom, SLR0. The weight engine's slices sit beside it, side A and its scratch memory in the middle,
# sides B and C with theirs in SLR2. Every other cell goes where the placer puts it, so the engine's control and the
# sequence engine can end up between the sides and the slices, and no wire has to cross two boundaries.
#
# Three sides and six inputs a pass (ADR-0027): the slices need 3072 DSPs and the shell leaves 2544 in SLR0, so eight
# slices (two groups with their own control and activation registers: 0 to 3, 4 to 7) are in SLR1. Half of side C's
# scratch memory is UltraRAM and half block RAM, because one kind alone does not fit beside side B.
#
# USER_SLR_ASSIGNMENT is a wish: a crowded three-sided build put half of the slices and side C in the wrong die
# and missed 250 MHz by 1.1 ns after placement. The regions below are limits. Their ranges are those that AWS's
# cl_mem_perf example uses for this shell.
create_pblock slices_low
resize_pblock slices_low -add {CLOCKREGION_X0Y0:CLOCKREGION_X3Y3}
resize_pblock slices_low -add {CLOCKREGION_X4Y0:CLOCKREGION_X7Y0}
resize_pblock slices_low -add {CLOCKREGION_X4Y3:CLOCKREGION_X4Y3}
resize_pblock slices_low -add {CLOCKREGION_X6Y1:CLOCKREGION_X6Y1}
resize_pblock slices_low -add {CLOCKREGION_X5Y1:CLOCKREGION_X5Y3}
resize_pblock slices_low -add {SLICE_X120Y120:SLICE_X145Y179 DSP48E2_X16Y42:DSP48E2_X19Y65 RAMB18_X8Y48:RAMB18_X9Y71 RAMB36_X8Y24:RAMB36_X9Y35 URAM288_X2Y32:URAM288_X2Y47}
resize_pblock slices_low -add {SLICE_X118Y60:SLICE_X145Y119 DSP48E2_X16Y18:DSP48E2_X19Y41 RAMB18_X8Y24:RAMB18_X9Y47 RAMB36_X8Y12:RAMB36_X9Y23 URAM288_X2Y16:URAM288_X2Y31}
resize_pblock slices_low -add {SLICE_X206Y60:SLICE_X219Y119 DSP48E2_X30Y18:DSP48E2_X30Y41 RAMB18_X12Y24:RAMB18_X12Y47 RAMB36_X12Y12:RAMB36_X12Y23}
resize_pblock slices_low -add {SLICE_X221Y60:SLICE_X232Y119 DSP48E2_X31Y18:DSP48E2_X31Y41 RAMB18_X13Y24:RAMB18_X13Y47 RAMB36_X13Y12:RAMB36_X13Y23}
set_property parent pblock_CL [get_pblocks slices_low]
set_property IS_SOFT 0 [get_pblocks slices_low]
add_cells_to_pblock slices_low [get_cells {WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[8].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[9].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[10].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[11].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[12].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[13].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[14].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[15].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[16].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[17].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[18].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[19].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[20].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[21].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[22].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[23].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[24].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[25].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[26].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[27].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[28].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[29].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[30].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[31].unit}]

create_pblock slices_middle
resize_pblock slices_middle -add {CLOCKREGION_X0Y4:CLOCKREGION_X3Y7}
resize_pblock slices_middle -add {CLOCKREGION_X5Y4:CLOCKREGION_X5Y7}
resize_pblock slices_middle -add {CLOCKREGION_X4Y6:CLOCKREGION_X4Y7}
resize_pblock slices_middle -add {CLOCKREGION_X4Y4:CLOCKREGION_X4Y4}
resize_pblock slices_middle -add {SLICE_X122Y300:SLICE_X145Y359 DSP48E2_X16Y114:DSP48E2_X19Y137 RAMB18_X9Y120:RAMB18_X9Y143 RAMB36_X9Y60:RAMB36_X9Y71 URAM288_X2Y80:URAM288_X2Y95}
resize_pblock slices_middle -add {RAMB18_X8Y120:RAMB18_X8Y143 RAMB36_X8Y60:RAMB36_X8Y71}
set_property parent pblock_CL [get_pblocks slices_middle]
set_property IS_SOFT 0 [get_pblocks slices_middle]
add_cells_to_pblock slices_middle [get_cells {WRAPPER/CL/CORE/core/side_a WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[0].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[1].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[2].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[3].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[4].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[5].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[6].unit WRAPPER/CL/CORE/core/wide_weights.weight_stream/slice[7].unit}]

create_pblock sides_top
resize_pblock sides_top -add {CLOCKREGION_X0Y8:CLOCKREGION_X7Y11}
set_property parent pblock_CL [get_pblocks sides_top]
set_property IS_SOFT 0 [get_pblocks sides_top]
add_cells_to_pblock sides_top [get_cells {WRAPPER/CL/CORE/core/second_side.side_b WRAPPER/CL/CORE/core/second_scratch.scratch_ram WRAPPER/CL/CORE/core/second_scratch.writes WRAPPER/CL/CORE/core/third_side.side_c WRAPPER/CL/CORE/core/third_scratch.scratch_ram WRAPPER/CL/CORE/core/third_scratch.writes}]

set_property USER_SLR_ASSIGNMENT SLR1 [get_cells {WRAPPER/CL/CORE/core/scratch_ram}]
