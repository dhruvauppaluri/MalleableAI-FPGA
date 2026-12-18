// Regression only. The V2 product top does not instantiate this module.
`timescale 1ns/1ps

// Two-bank scratchpad with exclusive ownership. Compute uses the active bank
// while fill may write the opposite bank. swap_valid exchanges ownership only
// when both sides are idle on that cycle. This is the Phase 2 ownership
// contract; it does not claim extra DRAM bandwidth.
module pingpong_scratchpad #(
    parameter integer WIDTH = 8,
    parameter integer DEPTH = 16
) (
    input  wire                       clk,
    input  wire                       reset,
    input  wire                       swap_valid,
    output wire                       swap_ready,
    input  wire                       compute_we,
    input  wire [$clog2(DEPTH)-1:0]   compute_addr,
    input  wire [WIDTH-1:0]           compute_wdata,
    output reg  [WIDTH-1:0]           compute_rdata,
    input  wire                       fill_we,
    input  wire [$clog2(DEPTH)-1:0]   fill_addr,
    input  wire [WIDTH-1:0]           fill_wdata,
    output reg  [WIDTH-1:0]           fill_rdata,
    output wire                       bank_a_compute,
    output reg  [31:0]                swaps
);

reg bank_compute_is_a;
reg [WIDTH-1:0] bank_a [0:DEPTH-1];
reg [WIDTH-1:0] bank_b [0:DEPTH-1];

assign bank_a_compute = bank_compute_is_a;
assign swap_ready = !(compute_we || fill_we);

always @(posedge clk)
begin
    if (reset)
    begin
        bank_compute_is_a <= 1'b1;
        swaps <= 32'd0;
        compute_rdata <= {WIDTH{1'b0}};
        fill_rdata <= {WIDTH{1'b0}};
    end
    else
    begin
        if (bank_compute_is_a)
            compute_rdata <= bank_a[compute_addr];
        else
            compute_rdata <= bank_b[compute_addr];

        if (bank_compute_is_a)
            fill_rdata <= bank_b[fill_addr];
        else
            fill_rdata <= bank_a[fill_addr];

        if (compute_we)
        begin
            if (bank_compute_is_a)
                bank_a[compute_addr] <= compute_wdata;
            else
                bank_b[compute_addr] <= compute_wdata;
        end

        if (fill_we)
        begin
            if (bank_compute_is_a)
                bank_b[fill_addr] <= fill_wdata;
            else
                bank_a[fill_addr] <= fill_wdata;
        end

        if (swap_valid && swap_ready)
        begin
            bank_compute_is_a <= !bank_compute_is_a;
            swaps <= swaps + 1'b1;
        end
    end
end

endmodule
