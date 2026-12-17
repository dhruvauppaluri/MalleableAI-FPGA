// Regression only. The V2 product top does not instantiate this module.
`timescale 1ns/1ps

// Per-block scale applied to each partial reduction, then accumulated.
// Do not replace this with one shift after the full matrix reduction.
module block_scale_acc (
    input  wire               clk,
    input  wire               reset,
    input  wire               start,
    input  wire               valid,
    input  wire               last,
    input  wire signed [31:0] partial,
    input  wire        [15:0] scale,
    output reg  signed [31:0] result,
    output reg                busy,
    output reg                done,
    output reg                overflow
);

reg signed [47:0] scaled;
reg signed [32:0] next_acc;

always @(posedge clk)
begin
    if (reset)
    begin
        result <= 32'sd0;
        busy <= 1'b0;
        done <= 1'b0;
        overflow <= 1'b0;
    end
    else
    begin
        done <= 1'b0;
        if (start && !busy)
        begin
            result <= 32'sd0;
            busy <= 1'b1;
            overflow <= 1'b0;
        end
        else if (busy && valid)
        begin
            scaled = (partial * $signed({1'b0, scale})) >>> 8;
            next_acc = {result[31], result} + scaled[32:0];
            result <= next_acc[31:0];
            if (next_acc[32] != next_acc[31])
                overflow <= 1'b1;
            if (last)
            begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
end

endmodule
