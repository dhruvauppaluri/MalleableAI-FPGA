`timescale 1ns/1ps

// Rotate-half RoPE on one pair. cos/sin are Q15 host tables.
module int8_rope (
    input  wire signed [7:0]  x0,
    input  wire signed [7:0]  x1,
    input  wire signed [15:0] cos_q15,
    input  wire signed [15:0] sin_q15,
    output reg  signed [7:0]  y0,
    output reg  signed [7:0]  y1
);

reg signed [31:0] p0;
reg signed [31:0] p1;

function automatic signed [7:0] sat8;
    input signed [31:0] value;
    begin
        if (value > 32'sd127)
            sat8 = 8'sd127;
        else if (value < -32'sd128)
            sat8 = -8'sd128;
        else
            sat8 = value[7:0];
    end
endfunction

always @(*)
begin
    p0 = (x0 * cos_q15 - x1 * sin_q15) >>> 15;
    p1 = (x1 * cos_q15 + x0 * sin_q15) >>> 15;
    y0 = sat8(p0);
    y1 = sat8(p1);
end

endmodule
