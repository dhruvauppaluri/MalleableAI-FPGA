`timescale 1ns/1ps
// Random vectors through top_two, with gaps between rows and many equal values: the best word, the
// second, both the first of their value, and the saturated difference, which stay until the next result.
module top_two_tb;
    reg clk = 0, reset = 1, valid = 0, last = 0;
    always #2 clk = !clk;
    reg [15:0] row = 0;
    reg [7:0] on = 0;
    reg [255:0] words = 0;
    wire done;
    wire [15:0] best, second;
    wire [31:0] lead;
    top_two dut (.*);
    integer count, test, i, b, s, kind, seed = 5, waited;
    reg signed [31:0] value [0:4095];
    reg signed [32:0] gap;
    initial begin
        repeat (3) @(negedge clk);
        reset = 0;
        for (test = 0; test < 3000; test = test + 1) begin
            count = test % 50 == 0 ? 2000 : 2 + $unsigned($random(seed)) % 60;
            kind = test % 4;
            for (i = 0; i < count; i = i + 1)
                value[i] = kind == 0 ? $random(seed) : kind == 1 ? $random(seed) % 4 : kind == 2 ? -32'sd2147483648 :
                           $random(seed) % 2 == 0 ? 32'sd2147483647 : -32'sd2147483648;
            b = 0;
            for (i = 1; i < count; i = i + 1) if (value[i] > value[b]) b = i;
            s = b == 0 ? 1 : 0;
            for (i = 0; i < count; i = i + 1) if (i != b && value[i] > value[s]) s = i;
            gap = 33'(value[b]) - 33'(value[s]);
            if (gap > 33'sd2147483647) gap = 33'sd2147483647;
            for (i = 0; i < count; i = i + 8) begin
                while (test % 3 == 1 && $random(seed) % 2 == 0) begin
                    valid = 0;
                    last = 1'b1;
                    words = {8{$random(seed)}};
                    @(negedge clk);
                end
                valid = 1;
                row = 16'(i);
                last = i + 8 >= count;
                for (integer w = 0; w < 8; w = w + 1) begin
                    on[w] = i + w < count;
                    words[32*w +: 32] = i + w < count ? value[i+w] : 32'h7fffffff;
                end
                @(negedge clk);
            end
            valid = 0;
            waited = 0;
            while (!done) begin
                @(negedge clk);
                waited = waited + 1;
                if (waited > 20) $fatal(1, "no result");
            end
            for (i = 0; i < 12; i = i + 1) begin
                if (best !== 16'(b) || second !== 16'(s) || lead !== gap[31:0])
                    $fatal(1, "test %0d count %0d after %0d: %0d %0d %h, expected %0d %0d %h", test, count, i, best, second, lead, b, s, gap[31:0]);
                @(negedge clk);
                if (done) $fatal(1, "a second result");
            end
        end
        $display("PASS: best two of %0d vectors", test);
        $finish;
    end
endmodule
