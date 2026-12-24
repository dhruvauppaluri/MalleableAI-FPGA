// Regression only. The V2 product top does not instantiate this module.
`timescale 1ns/1ps

// Lightweight counters. Enable must be the only extra activity on the
// datapath; freeze holds values for host readout.
module perf_counters (
    input  wire        clk,
    input  wire        reset,
    input  wire        enable,
    input  wire        freeze,
    input  wire        mac_fire,
    input  wire        mem_stall,
    input  wire        compute_starve,
    input  wire        dma_busy,
    input  wire [7:0]  mac_count,
    output reg  [63:0] cycles,
    output reg  [63:0] useful_macs,
    output reg  [63:0] stall_cycles,
    output reg  [63:0] starve_cycles,
    output reg  [63:0] dma_busy_cycles
);

wire sample = enable && !freeze;

always @(posedge clk)
begin
    if (reset)
    begin
        cycles <= 64'd0;
        useful_macs <= 64'd0;
        stall_cycles <= 64'd0;
        starve_cycles <= 64'd0;
        dma_busy_cycles <= 64'd0;
    end
    else if (sample)
    begin
        cycles <= cycles + 1'b1;
        if (mac_fire)
            useful_macs <= useful_macs + mac_count;
        if (mem_stall)
            stall_cycles <= stall_cycles + 1'b1;
        if (compute_starve)
            starve_cycles <= starve_cycles + 1'b1;
        if (dma_busy)
            dma_busy_cycles <= dma_busy_cycles + 1'b1;
    end
end

endmodule
