`timescale 1ns/1ps

// One query, streamed key/value tokens, integer online softmax (shift LUT).
// Does not write an attention matrix to memory.
module streaming_attention #(
    parameter integer DIM = 8
) (
    input  wire               clk,
    input  wire               reset,
    input  wire               start,
    input  wire [DIM*8-1:0]   q,
    input  wire               kv_valid,
    output wire               kv_ready,
    input  wire               kv_last,
    input  wire               causal_ok,
    input  wire [DIM*8-1:0]   k,
    input  wire [DIM*8-1:0]   v,
    output reg                busy,
    output reg                done,
    output reg  [DIM*8-1:0]   y
);

integer i;
reg signed [7:0] qs;
reg signed [7:0] ks;
reg signed [7:0] vs;
reg signed [31:0] score;
reg signed [31:0] m;
reg signed [31:0] sumw;
reg signed [31:0] acc [0:DIM-1];
reg signed [31:0] next_m;
reg signed [31:0] next_sumw;
reg signed [31:0] next_acc [0:DIM-1];
reg signed [31:0] decay;
reg signed [31:0] weight;
reg signed [31:0] quot;

assign kv_ready = busy;

function automatic signed [31:0] exp_weight;
    input signed [31:0] delta;
    begin
        if (delta <= 0)
            exp_weight = 32'sd256;
        else if (delta >= 32'sd16)
            exp_weight = 32'sd0;
        else
            exp_weight = 32'sd256 >>> ((delta + 32'sd1) >>> 1);
    end
endfunction

// Match the host reference's floor division for a positive denominator.
function automatic signed [31:0] floor_divide;
    input signed [31:0] numerator;
    input signed [31:0] denominator;
    reg signed [32:0] adjusted;
    begin
        adjusted = numerator;
        if (numerator < 0)
            adjusted = adjusted - denominator + 33'sd1;
        floor_divide = adjusted / denominator;
    end
endfunction

function automatic signed [31:0] rescale;
    input signed [31:0] value;
    input signed [31:0] factor;
    reg signed [63:0] product;
    begin
        product = value * factor;
        rescale = product >>> 8;
    end
endfunction

function automatic signed [7:0] sat8;
    input signed [31:0] value;
    begin
        if (value > 32'sd127)
            sat8 = 8'sd127;
        else if (value < -32'sd128)
            sat8 = -8'sd128;
        else
            sat8 = value[7:0];
    end
endfunction

always @(*)
begin
    qs = 0;
    ks = 0;
    vs = 0;
    score = 32'sd0;
    next_m = m;
    next_sumw = sumw;
    decay = 32'sd256;
    weight = 32'sd0;
    for (i = 0; i < DIM; i = i + 1)
        next_acc[i] = acc[i];

    if (busy && kv_valid && causal_ok)
    begin
        for (i = 0; i < DIM; i = i + 1)
        begin
            qs = $signed(q[i*8 +: 8]);
            ks = $signed(k[i*8 +: 8]);
            score = score + qs * ks;
        end
        if (score > m)
        begin
            decay = exp_weight(score - m);
            for (i = 0; i < DIM; i = i + 1)
                next_acc[i] = rescale(acc[i], decay);
            next_sumw = rescale(sumw, decay);
            next_m = score;
            weight = 32'sd256;
        end
        else
            weight = exp_weight(m - score);

        next_sumw = next_sumw + weight;
        for (i = 0; i < DIM; i = i + 1)
        begin
            vs = $signed(v[i*8 +: 8]);
            next_acc[i] = next_acc[i] + weight * vs;
        end
    end
end

always @(posedge clk)
begin
    if (reset)
    begin
        busy <= 1'b0;
        done <= 1'b0;
        y <= {DIM*8{1'b0}};
        m <= -32'sd1073741824;
        sumw <= 32'sd0;
        for (i = 0; i < DIM; i = i + 1)
            acc[i] <= 32'sd0;
    end
    else
    begin
        done <= 1'b0;
        if (start && !busy)
        begin
            busy <= 1'b1;
            m <= -32'sd1073741824;
            sumw <= 32'sd0;
            for (i = 0; i < DIM; i = i + 1)
                acc[i] <= 32'sd0;
        end
        else if (busy && kv_valid)
        begin
            m <= next_m;
            sumw <= next_sumw;
            for (i = 0; i < DIM; i = i + 1)
                acc[i] <= next_acc[i];
            if (kv_last)
            begin
                busy <= 1'b0;
                done <= 1'b1;
                for (i = 0; i < DIM; i = i + 1)
                begin
                    if (next_sumw == 32'sd0)
                        y[i*8 +: 8] <= 8'sd0;
                    else
                    begin
                        quot = floor_divide(next_acc[i], next_sumw);
                        y[i*8 +: 8] <= sat8(quot);
                    end
                end
            end
        end
    end
end

endmodule
