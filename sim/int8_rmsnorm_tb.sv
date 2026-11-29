`timescale 1ns/1ps
module int8_rmsnorm_tb;
localparam integer DIM = 8;
reg clk, reset, start;
reg [DIM*8-1:0] x;
reg signed [15:0] gain;
wire busy, done;
wire [DIM*8-1:0] y;
integer i, n, isqrt_bit, root, trial, mean_sq, sumsq, sample, scaled, exp, errors, timeout;
reg signed [7:0] xs [0:DIM-1];

int8_rmsnorm #(.DIM(DIM)) dut (
    .clk(clk), .reset(reset), .start(start), .x(x), .gain(gain),
    .busy(busy), .done(done), .y(y)
);

always #5 clk = ~clk;

task isqrt32;
    input integer value;
    output integer result;
    begin
        n = value;
        if (n <= 0) result = 0;
        else
        begin
            isqrt_bit = 32'h40000000;
            while (isqrt_bit > n) isqrt_bit = isqrt_bit >> 2;
            root = 0;
            while (isqrt_bit)
            begin
                trial = root + isqrt_bit;
                if (n >= trial)
                begin
                    n = n - trial;
                    root = (root >> 1) + isqrt_bit;
                end
                else
                    root = root >> 1;
                isqrt_bit = isqrt_bit >> 2;
            end
            result = root;
        end
    end
endtask

initial
begin
    clk = 0;
    reset = 1;
    start = 0;
    gain = 63;
    errors = 0;
    repeat (2) @(posedge clk);
    reset = 0;

    for (i = 0; i < DIM; i = i + 1)
        xs[i] = i - 4;
    x = 0;
    for (i = 0; i < DIM; i = i + 1)
        x[i*8 +: 8] = xs[i];

    @(negedge clk);
    start = 1;
    @(negedge clk);
    start = 0;
    timeout = 0;
    while (!done && timeout < 200)
    begin
        @(posedge clk);
        timeout = timeout + 1;
    end
    if (!done) $fatal(1, "rmsnorm timeout");

    sumsq = 0;
    for (i = 0; i < DIM; i = i + 1)
        sumsq = sumsq + xs[i] * xs[i];
    mean_sq = sumsq / DIM;
    isqrt32(mean_sq, n);
    if (n == 0) n = 1;
    #1;
    for (i = 0; i < DIM; i = i + 1)
    begin
        scaled = (xs[i] * gain) / n;
        if (xs[i] * gain < 0 && (xs[i] * gain) % n != 0)
            scaled = scaled - 1;
        if (scaled > 127) exp = 127;
        else if (scaled < -128) exp = -128;
        else exp = scaled;
        if ($signed(y[i*8 +: 8]) !== exp[7:0])
        begin
            $display("ERROR rmsnorm[%0d] got=%0d exp=%0d", i, $signed(y[i*8 +: 8]), exp);
            errors = errors + 1;
        end
    end
    if (errors) $fatal(1, "FAIL rmsnorm");
    $display("PASS: integer RMSNorm");
    $finish;
end
endmodule
