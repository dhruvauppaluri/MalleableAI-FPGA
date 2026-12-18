# 21 · Enforce combinational logic in legacy paths

The legacy synthesis configuration reported 66 latch warnings. Defaults for the
address temporaries and attention scale temporaries remove the idle-path
storage. All six configurations of `make synth-v2-axi` completed with a new
Yosys assertion immediately after process lowering. As a negative control,
running `proc; select -assert-none t:$dlatch` on streaming_attention.sv
from f337f9d failed and the edited module passed.

The full RTL regression is in progress on an isolated copy. This structural
check gives no FPGA clock or placement result.
