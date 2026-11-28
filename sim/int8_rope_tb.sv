`timescale 1ns/1ps
module int8_rope_tb;
reg signed [7:0] x0, x1;
reg signed [15:0] cos_q15, sin_q15;
wire signed [7:0] y0, y1;
integer p0, p1, e0, e1, errors, i;

function integer sat8;
    input integer value;
    begin
        if (value > 127) sat8 = 127;
        else if (value < -128) sat8 = -128;
        else sat8 = value;
    end
endfunction

int8_rope dut(.x0(x0), .x1(x1), .cos_q15(cos_q15), .sin_q15(sin_q15), .y0(y0), .y1(y1));

initial
begin
    errors = 0;
    for (i = 0; i < 500; i = i + 1)
    begin
        x0 = $random;
        x1 = $random;
        cos_q15 = $random;
        sin_q15 = $random;
        p0 = (x0 * cos_q15 - x1 * sin_q15) >>> 15;
        p1 = (x1 * cos_q15 + x0 * sin_q15) >>> 15;
        e0 = sat8(p0);
        e1 = sat8(p1);
        #1;
        if (y0 !== e0[7:0] || y1 !== e1[7:0])
        begin
            $display("ERROR rope");
            errors = errors + 1;
        end
    end
    if (errors) $fatal(1, "FAIL rope errors=%0d", errors);
    $display("PASS: int8 RoPE rotate-half");
    $finish;
end
endmodule
