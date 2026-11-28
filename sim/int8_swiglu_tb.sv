`timescale 1ns/1ps
module int8_swiglu_tb;
reg signed [7:0] gate, up;
wire signed [7:0] y;
integer i, errors, sig, silu, prod, exp;

int8_swiglu dut(.gate(gate), .up(up), .y(y));

function integer sigmoid_q8;
    input integer x;
    integer bin;
    begin
        bin = (x + 128) >>> 4;
        case (bin)
            0: sigmoid_q8 = 6;
            1: sigmoid_q8 = 9;
            2: sigmoid_q8 = 15;
            3: sigmoid_q8 = 24;
            4: sigmoid_q8 = 37;
            5: sigmoid_q8 = 56;
            6: sigmoid_q8 = 81;
            7: sigmoid_q8 = 111;
            8: sigmoid_q8 = 143;
            9: sigmoid_q8 = 173;
            10: sigmoid_q8 = 198;
            11: sigmoid_q8 = 218;
            12: sigmoid_q8 = 231;
            13: sigmoid_q8 = 240;
            14: sigmoid_q8 = 246;
            default: sigmoid_q8 = 250;
        endcase
    end
endfunction

function integer sat8;
    input integer value;
    begin
        if (value > 127) sat8 = 127;
        else if (value < -128) sat8 = -128;
        else sat8 = value;
    end
endfunction

initial
begin
    errors = 0;
    for (i = 0; i < 4000; i = i + 1)
    begin
        gate = $random;
        up = $random;
        sig = sigmoid_q8(gate);
        silu = sat8((gate * sig) >>> 8);
        prod = (silu * up) >>> 8;
        exp = sat8(prod);
        #1;
        if (y !== exp[7:0])
        begin
            $display("ERROR swiglu gate=%0d up=%0d y=%0d exp=%0d", gate, up, y, exp);
            errors = errors + 1;
        end
    end
    if (errors) $fatal(1, "FAIL swiglu errors=%0d", errors);
    $display("PASS: int8 swiglu LUT");
    $finish;
end
endmodule
