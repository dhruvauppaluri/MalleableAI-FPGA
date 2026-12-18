# 05 · Lane ordering and error recovery

The new adjacent-write test failed at 90 ns on the previous adapter. Once
the last narrow beat transferred, AW remained busy until B. In that gap
the adapter could assert WVALID for the next write without owning its
address. A response-pending bit now gates both WVALID and upstream WREADY.
The test holds the second request through a delayed B and checks both
payloads. It passed with 300 random reads and 100 random strobed writes.
Generic Yosys synthesis and structural checks passed.

Run from the repository root with Icarus Verilog and Yosys installed.

```sh
make formal-v2-dma
make build/axi_lane_adapter_tb.out
.venv/bin/python sim/checked_rtl.py vvp build/axi_lane_adapter_tb.out
make test-host PYTHON=.venv/bin/python
```

All six SAT checks passed. DMA uses 16 steps. Lane checks use ten steps,
16-bit addresses and reduced queues. The adapter proof tracks address,
burst length, strobe and half ordering under legal source and response
handshakes. The striped reader checks both global and local addressing
with two lanes and two outstanding bursts per lane. Each mode produced
witnesses for two accepted bursts followed by output, and a read error
followed by completion after drain. AXI returns are ordered per lane and
successful data is tagged by byte address. These are bounded safety checks.
They do not guarantee eventual responses, timing closure or board behavior.

The 130 host tests include rejection of a late fatal diagnostic even when
a simulator exits zero. Product, sequence and HBM directed runs, slot and
prefetch fault runs and the wide Qwen fixture use the guard. The prior
decoder regression completed with 155 PASS records before the standalone
adapter change. A second regression includes the rebuilt adapter.

Next check the shell's write response ordering and ID mapping when a shell
is available. Extend the reduced proofs to deeper queues as resources allow.
