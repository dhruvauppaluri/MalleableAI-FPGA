`timescale 1ns/1ps

module perf_counters_tb;
reg clk, reset, enable, freeze, mac_fire, mem_stall, compute_starve, dma_busy;
reg [7:0] mac_count;
wire [63:0] cycles, useful_macs, stall_cycles, starve_cycles, dma_busy_cycles;

perf_counters dut (
    .clk(clk), .reset(reset), .enable(enable), .freeze(freeze),
    .mac_fire(mac_fire), .mem_stall(mem_stall), .compute_starve(compute_starve),
    .dma_busy(dma_busy), .mac_count(mac_count),
    .cycles(cycles), .useful_macs(useful_macs), .stall_cycles(stall_cycles),
    .starve_cycles(starve_cycles), .dma_busy_cycles(dma_busy_cycles)
);

always #5 clk = ~clk;

initial
begin
    clk = 0; reset = 1; enable = 0; freeze = 0;
    mac_fire = 0; mem_stall = 0; compute_starve = 0; dma_busy = 0; mac_count = 4;
    repeat (2) @(posedge clk);
    reset = 0;
    enable = 1;
    mac_fire = 1;
    mem_stall = 1;
    repeat (3) @(posedge clk);
    freeze = 1;
    repeat (4) @(posedge clk);
    if (cycles != 64'd3 || useful_macs != 64'd12 || stall_cycles != 64'd3)
        $fatal(1, "counters did not sample/freeze correctly c=%0d m=%0d s=%0d",
               cycles, useful_macs, stall_cycles);
    $display("PASS: telemetry counters sample and freeze");
    $finish;
end
endmodule
