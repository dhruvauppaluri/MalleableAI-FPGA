`timescale 1ns/1ps

module int8_residual (
    input  wire signed [7:0] a,
    input  wire signed [7:0] b,
    output reg  signed [7:0] y
);

reg signed [8:0] sum;

always @(*)
begin
    sum = {a[7], a} + {b[7], b};
    if (sum > 9'sd127)
        y = 8'sd127;
    else if (sum < -9'sd128)
        y = -8'sd128;
    else
        y = sum[7:0];
end

endmodule
