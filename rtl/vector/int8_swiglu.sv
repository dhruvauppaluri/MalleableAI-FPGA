`timescale 1ns/1ps

// Integer SwiGLU fragment: y = sat8((silu(gate) * up) >>> 8).
// sigmoid is a 16-bin Q8 LUT, not IEEE exp. Same bins as verification.integer_ops.
module int8_swiglu (
    input  wire signed [7:0] gate,
    input  wire signed [7:0] up,
    output reg  signed [7:0] y
);

reg signed [8:0] sig;
reg signed [7:0] silu;
reg signed [16:0] prod;

function automatic signed [8:0] sigmoid_q8;
    input signed [7:0] x;
    integer idx;
    begin
        idx = (x + 9'sd128) >>> 4;
        case (idx)
            0: sigmoid_q8 = 9'sd6;
            1: sigmoid_q8 = 9'sd9;
            2: sigmoid_q8 = 9'sd15;
            3: sigmoid_q8 = 9'sd24;
            4: sigmoid_q8 = 9'sd37;
            5: sigmoid_q8 = 9'sd56;
            6: sigmoid_q8 = 9'sd81;
            7: sigmoid_q8 = 9'sd111;
            8: sigmoid_q8 = 9'sd143;
            9: sigmoid_q8 = 9'sd173;
            10: sigmoid_q8 = 9'sd198;
            11: sigmoid_q8 = 9'sd218;
            12: sigmoid_q8 = 9'sd231;
            13: sigmoid_q8 = 9'sd240;
            14: sigmoid_q8 = 9'sd246;
            default: sigmoid_q8 = 9'sd250;
        endcase
    end
endfunction

function automatic signed [7:0] sat8;
    input signed [16:0] value;
    begin
        if (value > 17'sd127)
            sat8 = 8'sd127;
        else if (value < -17'sd128)
            sat8 = -8'sd128;
        else
            sat8 = value[7:0];
    end
endfunction

always @(*)
begin
    sig = sigmoid_q8(gate);
    silu = sat8(($signed({{9{gate[7]}}, gate}) * sig) >>> 8);
    prod = $signed({{9{silu[7]}}, silu}) * $signed({{9{up[7]}}, up});
    y = sat8(prod >>> 8);
end

endmodule
