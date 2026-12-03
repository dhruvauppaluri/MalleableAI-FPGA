`timescale 1ns/1ps

// Sequential restoring divider: one quotient bit per clock, QB + 1 cycles
// from `start` to `done`. Same contract as div_pipe:
//   quotient = floor(num / den) when num < den * 2^QB, else overflow.
// `den` must be nonzero. Used for once-per-vector divisions where latency
// costs a few dozen cycles but a wide combinational divider would cost the
// clock rate.
module div_seq #(
    parameter integer NW = 80,
    parameter integer DW = 16,
    parameter integer QB = 64
) (
    input wire clk,
    input wire reset,
    input wire start,
    input wire [NW-1:0] num,
    input wire [DW-1:0] den,
    output reg busy,
    output reg done,
    output reg [QB-1:0] quotient,
    output reg overflow
);
    localparam integer HW = NW > QB ? NW - QB : 0;
    localparam integer CW = (HW > DW ? HW : DW) + 1;
    localparam integer CB = $clog2(QB + 1) + 1;

    initial begin
        if (QB < 1 || NW < QB)
            $fatal(1, "div_seq needs 1 <= QB <= NW");
    end

    wire [CW-1:0] high_ext;
    generate
        if (HW > 0) begin : with_high
            assign high_ext = {{(CW - HW){1'b0}}, num[NW-1:QB]};
        end else begin : no_high
            assign high_ext = {CW{1'b0}};
        end
    endgenerate

    reg [DW-1:0] rem, divisor;
    reg [QB-1:0] low, quo;
    reg [CB-1:0] left;
    wire [DW:0] shifted = {rem, low[QB-1]};
    wire ge = shifted >= {1'b0, divisor};

    always @(posedge clk) begin
        if (reset) begin
            busy <= 1'b0;
            done <= 1'b0;
            overflow <= 1'b0;
            quotient <= {QB{1'b0}};
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                if (high_ext >= {{(CW - DW){1'b0}}, den}) begin
                    overflow <= 1'b1;
                    quotient <= {QB{1'b1}};
                    done <= 1'b1;
                end else begin
                    overflow <= 1'b0;
                    rem <= high_ext[DW-1:0];
                    low <= num[QB-1:0];
                    divisor <= den;
                    quo <= {QB{1'b0}};
                    left <= QB[CB-1:0];
                    busy <= 1'b1;
                end
            end else if (busy) begin
                rem <= ge ? shifted[DW-1:0] - divisor : shifted[DW-1:0];
                low <= {low[QB-2:0], 1'b0};
                quo <= {quo[QB-2:0], ge};
                left <= left - 1'b1;
                if (left == 1) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    quotient <= {quo[QB-2:0], ge};
                end
            end
        end
    end
endmodule
