`timescale 1ns/1ps
module block_scale_acc_tb;
reg clk, reset, start, valid, last;
reg signed [31:0] partial;
reg [15:0] scale;
wire signed [31:0] result;
wire busy, done, overflow;
integer acc, i, p, s;

block_scale_acc dut (
    .clk(clk), .reset(reset), .start(start), .valid(valid), .last(last),
    .partial(partial), .scale(scale), .result(result), .busy(busy), .done(done),
    .overflow(overflow)
);

always #5 clk = ~clk;

initial
begin
    clk = 0;
    reset = 1;
    start = 0;
    valid = 0;
    last = 0;
    repeat (2) @(posedge clk);
    reset = 0;
    @(negedge clk);
    start = 1;
    @(negedge clk);
    start = 0;
    acc = 0;
    for (i = 0; i < 4; i = i + 1)
    begin
        p = (i + 1) * 20;
        s = 8 * (i + 1);
        acc = acc + ((p * s) >>> 8);
        partial = p;
        scale = s;
        last = (i == 3);
        valid = 1;
        @(negedge clk);
        valid = 0;
        last = 0;
    end
    while (!done) @(posedge clk);
    #1;
    if (result !== acc[31:0] || overflow)
        $fatal(1, "block scale got %0d exp %0d ov=%0d", result, acc, overflow);
    $display("PASS: per-block scaled accumulation");
    $finish;
end
endmodule
