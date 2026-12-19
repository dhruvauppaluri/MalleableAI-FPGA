// Regression only. The V2 product top does not instantiate this module.
`timescale 1ns/1ps

// Unpack one INT8-packed pair of signed INT4 nibbles. Per-block scale stays
// in block_scale_acc; this is not a Qwen3 quality-gate change.
module int4_unpack (
    input  wire [7:0]        packed_byte,
    output reg  signed [7:0] lo,
    output reg  signed [7:0] hi
);

always @(*)
begin
    lo = {{4{packed_byte[3]}}, packed_byte[3:0]};
    hi = {{4{packed_byte[7]}}, packed_byte[7:4]};
end

endmodule
