`timescale 1ns/1ps

// Pipelined restoring divider: one quotient per clock, QB + 1 cycles latency.
//
//   quotient = floor(num / den)        when num < den * 2^QB
//   overflow = 1, quotient = all ones  otherwise
//
// `den` must be nonzero. The numerator's top bits (num >> QB) seed the
// remainder; each stage then brings in one of the low QB bits. Side data
// travels with every element. `flush` drops everything in flight, and a
// flushed element never reappears.
module div_pipe #(
    parameter integer NW = 64,
    parameter integer DW = 32,
    parameter integer QB = 32,
    parameter integer SIDE = 1,
    // 1: `den` is held constant while any element is in flight (true for
    // per-vector divisors), so no per-stage divisor registers are needed.
    parameter integer CONST_DEN = 0
) (
    input wire clk,
    input wire reset,
    input wire flush,
    input wire in_valid,
    input wire [NW-1:0] num,
    input wire [DW-1:0] den,
    input wire [SIDE-1:0] in_side,
    output wire out_valid,
    output wire [QB-1:0] quotient,
    output wire overflow,
    output wire [SIDE-1:0] out_side
);
    localparam integer HW = NW > QB ? NW - QB : 0;
    localparam integer CW = (HW > DW ? HW : DW) + 1;

    initial begin
        if (QB < 1 || NW < QB)
            $fatal(1, "div_pipe needs 1 <= QB <= NW");
    end

    wire [CW-1:0] high_ext;
    generate
        if (HW > 0) begin : with_high
            assign high_ext = {{(CW - HW){1'b0}}, num[NW-1:QB]};
        end else begin : no_high
            assign high_ext = {CW{1'b0}};
        end
    endgenerate
    wire first_overflow = high_ext >= {{(CW - DW){1'b0}}, den};

    reg valid [0:QB];
    reg ovf [0:QB];
    reg [DW-1:0] rem [0:QB];
    reg [QB-1:0] low [0:QB];
    reg [QB-1:0] quo [0:QB];
    reg [DW-1:0] dens [0:QB];
    reg [SIDE-1:0] side [0:QB];

    integer k;
    reg [DW:0] shifted;
    reg ge;
    always @(posedge clk) begin
        if (reset || flush) begin
            for (k = 0; k <= QB; k = k + 1)
                valid[k] <= 1'b0;
        end else begin
            valid[0] <= in_valid;
            ovf[0] <= first_overflow;
            rem[0] <= first_overflow ? {DW{1'b0}} : high_ext[DW-1:0];
            low[0] <= num[QB-1:0];
            quo[0] <= {QB{1'b0}};
            if (CONST_DEN == 0)
                dens[0] <= den;
            side[0] <= in_side;
            for (k = 0; k < QB; k = k + 1) begin
                valid[k+1] <= valid[k];
                ovf[k+1] <= ovf[k];
                if (CONST_DEN == 0)
                    dens[k+1] <= dens[k];
                side[k+1] <= side[k];
                low[k+1] <= {low[k][QB-2:0], 1'b0};
                shifted = {rem[k], low[k][QB-1]};
                ge = shifted >= {1'b0, CONST_DEN != 0 ? den : dens[k]};
                rem[k+1] <= ge ? shifted[DW-1:0] - (CONST_DEN != 0 ? den : dens[k]) : shifted[DW-1:0];
                quo[k+1] <= {quo[k][QB-2:0], ge};
            end
        end
    end

    assign out_valid = valid[QB];
    assign overflow = ovf[QB];
    assign quotient = ovf[QB] ? {QB{1'b1}} : quo[QB];
    assign out_side = side[QB];
endmodule
