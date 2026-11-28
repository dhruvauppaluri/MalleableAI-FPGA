`timescale 1ns/1ps
module int8_residual_tb;
reg signed [7:0] a, b;
wire signed [7:0] y;
integer i, errors, sum, exp;

int8_residual dut(.a(a), .b(b), .y(y));

initial
begin
    errors = 0;
    for (i = 0; i < 2000; i = i + 1)
    begin
        a = $random;
        b = $random;
        sum = a + b;
        if (sum > 127) exp = 127;
        else if (sum < -128) exp = -128;
        else exp = sum;
        #1;
        if (y !== exp[7:0])
        begin
            $display("ERROR residual a=%0d b=%0d y=%0d exp=%0d", a, b, y, exp);
            errors = errors + 1;
        end
    end
    if (errors) $fatal(1, "FAIL residual errors=%0d", errors);
    $display("PASS: int8 residual saturation");
    $finish;
end
endmodule
