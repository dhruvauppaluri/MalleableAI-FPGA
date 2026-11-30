`timescale 1ns/1ps
module streaming_attention_tb;
localparam integer DIM = 8;
localparam integer TOKENS = 6;
reg clk, reset, start, kv_valid, kv_last, causal_ok;
reg [DIM*8-1:0] q, k, v;
wire kv_ready, busy, done;
wire [DIM*8-1:0] y;
integer t, i, errors;
integer keys [0:TOKENS-1][0:DIM-1];
integer vals [0:TOKENS-1][0:DIM-1];
integer qv [0:DIM-1];
integer score, m, sumw, decay, weight;
integer acc [0:DIM-1];
integer expv [0:DIM-1];

function integer exp_weight;
    input integer delta;
    begin
        if (delta <= 0) exp_weight = 256;
        else if (delta >= 16) exp_weight = 0;
        else exp_weight = 256 >>> ((delta + 1) >>> 1);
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

streaming_attention #(.DIM(DIM)) dut (
    .clk(clk), .reset(reset), .start(start), .q(q),
    .kv_valid(kv_valid), .kv_ready(kv_ready), .kv_last(kv_last),
    .causal_ok(causal_ok), .k(k), .v(v), .busy(busy), .done(done), .y(y)
);

always #5 clk = ~clk;

initial
begin
    clk = 0;
    reset = 1;
    start = 0;
    kv_valid = 0;
    kv_last = 0;
    causal_ok = 1;
    errors = 0;
    repeat (2) @(posedge clk);
    reset = 0;

    for (i = 0; i < DIM; i = i + 1)
        qv[i] = i - 3;
    for (t = 0; t < TOKENS; t = t + 1)
        for (i = 0; i < DIM; i = i + 1)
        begin
            keys[t][i] = (t + i) - 4;
            vals[t][i] = (i - t);
        end

    q = 0;
    for (i = 0; i < DIM; i = i + 1)
        q[i*8 +: 8] = qv[i][7:0];

    @(negedge clk);
    start = 1;
    @(negedge clk);
    start = 0;
    for (t = 0; t < TOKENS; t = t + 1)
    begin
        k = 0;
        v = 0;
        for (i = 0; i < DIM; i = i + 1)
        begin
            k[i*8 +: 8] = keys[t][i][7:0];
            v[i*8 +: 8] = vals[t][i][7:0];
        end
        kv_last = (t == TOKENS - 1);
        causal_ok = (t != 1);
        kv_valid = 1;
        @(negedge clk);
        kv_valid = 0;
        kv_last = 0;
    end
    while (!done) @(posedge clk);
    #1;

    m = -1073741824;
    sumw = 0;
    for (i = 0; i < DIM; i = i + 1)
        acc[i] = 0;
    for (t = 0; t < TOKENS; t = t + 1)
    if (t != 1)
    begin
        score = 0;
        for (i = 0; i < DIM; i = i + 1)
            score = score + qv[i] * keys[t][i];
        if (score > m)
        begin
            decay = exp_weight(score - m);
            for (i = 0; i < DIM; i = i + 1)
                acc[i] = (acc[i] * decay) >>> 8;
            sumw = (sumw * decay) / 256;
            m = score;
            weight = 256;
        end
        else
            weight = exp_weight(m - score);
        sumw = sumw + weight;
        for (i = 0; i < DIM; i = i + 1)
            acc[i] = acc[i] + weight * vals[t][i];
    end
    for (i = 0; i < DIM; i = i + 1)
    begin
        expv[i] = (sumw == 0) ? 0 : acc[i] / sumw;
        if (sumw != 0 && acc[i] < 0 && acc[i] % sumw != 0)
            expv[i] = expv[i] - 1;
        expv[i] = sat8(expv[i]);
        if ($signed(y[i*8 +: 8]) !== expv[i][7:0])
        begin
            $display("ERROR attn[%0d] got=%0d exp=%0d", i, $signed(y[i*8 +: 8]), expv[i]);
            errors = errors + 1;
        end
    end
    // Equal scores and values -1, 0 produce -0.5. The host floor contract
    // returns -1 in every lane.
    @(negedge clk);
    q = 0;
    k = 0;
    start = 1;
    @(negedge clk);
    start = 0;
    causal_ok = 1;
    v = {DIM{8'hff}};
    kv_valid = 1;
    @(negedge clk);
    v = 0;
    kv_last = 1;
    @(negedge clk);
    kv_valid = 0;
    kv_last = 0;
    if (!done || y !== {DIM{8'hff}})
        $fatal(1, "negative fractional attention output must round toward minus infinity");
    // A late score increase halves a large negative accumulator. The
    // multiplication must preserve the high bits before the Q8 shift.
    @(negedge clk);
    q = 1;
    start = 1;
    @(negedge clk);
    start = 0;
    k = 0;
    v = {DIM{8'h80}};
    kv_valid = 1;
    repeat (1025) @(negedge clk);
    k = 1;
    v = 0;
    kv_last = 1;
    @(negedge clk);
    kv_valid = 0;
    kv_last = 0;
    if (!done || y !== {DIM{8'h80}})
        $fatal(1, "late score rescale lost accumulator magnitude");
    if (errors) $fatal(1, "FAIL streaming attention");
    $display("PASS: streaming attention online softmax");
    $finish;
end
endmodule
