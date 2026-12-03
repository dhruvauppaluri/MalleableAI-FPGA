`timescale 1ns/1ps

// Checks div_pipe and div_seq against the simulator's wide integer divide for
// random operands, the exact quotient-width boundary, and overflow.
module div_tb;
    reg clk = 0;
    always #5 clk = !clk;
    reg reset = 1;

    // Configuration A: wide (attention output): 76-bit / 43-bit -> 33-bit.
    localparam NWA = 76, DWA = 43, QBA = 33;
    // Configuration B: quantisation: 32-bit / 25-bit -> 7-bit.
    localparam NWB = 32, DWB = 32, QBB = 7;
    // Configuration C: SwiGLU sigmoid: 48-bit / 32-bit -> 17-bit.
    localparam NWC = 48, DWC = 32, QBC = 17;

    reg [NWA-1:0] a_num; reg [DWA-1:0] a_den; reg a_valid = 0; reg [15:0] a_tag;
    wire a_out_valid, a_ovf; wire [QBA-1:0] a_q; wire [15:0] a_out_tag;
    div_pipe #(.NW(NWA), .DW(DWA), .QB(QBA), .SIDE(16)) pa (
        .clk(clk), .reset(reset), .flush(1'b0), .in_valid(a_valid), .num(a_num), .den(a_den),
        .in_side(a_tag), .out_valid(a_out_valid), .quotient(a_q), .overflow(a_ovf), .out_side(a_out_tag));

    reg [NWB-1:0] b_num; reg [DWB-1:0] b_den; reg b_valid = 0;
    wire b_out_valid, b_ovf; wire [QBB-1:0] b_q; wire [0:0] b_side;
    div_pipe #(.NW(NWB), .DW(DWB), .QB(QBB), .SIDE(1)) pb (
        .clk(clk), .reset(reset), .flush(1'b0), .in_valid(b_valid), .num(b_num), .den(b_den),
        .in_side(1'b0), .out_valid(b_out_valid), .quotient(b_q), .overflow(b_ovf), .out_side(b_side));

    reg [NWC-1:0] c_num; reg [DWC-1:0] c_den; reg c_valid = 0;
    wire c_out_valid, c_ovf; wire [QBC-1:0] c_q; wire [0:0] c_side;
    div_pipe #(.NW(NWC), .DW(DWC), .QB(QBC), .SIDE(1)) pc (
        .clk(clk), .reset(reset), .flush(1'b0), .in_valid(c_valid), .num(c_num), .den(c_den),
        .in_side(1'b0), .out_valid(c_out_valid), .quotient(c_q), .overflow(c_ovf), .out_side(c_side));

    // Sequential 80-bit / 16-bit -> 64-bit (RMS mean).
    reg s_start = 0; reg [79:0] s_num; reg [15:0] s_den;
    wire s_busy, s_done, s_ovf; wire [63:0] s_q;
    div_seq #(.NW(80), .DW(16), .QB(64)) sq (
        .clk(clk), .reset(reset), .start(s_start), .num(s_num), .den(s_den),
        .busy(s_busy), .done(s_done), .quotient(s_q), .overflow(s_ovf));

    // Expected-result queues, in issue order.
    reg [QBA-1:0] a_exp_q [0:65535]; reg a_exp_o [0:65535]; reg [15:0] a_exp_t [0:65535];
    reg [QBB-1:0] b_exp_q [0:65535]; reg b_exp_o [0:65535];
    reg [QBC-1:0] c_exp_q [0:65535]; reg c_exp_o [0:65535];
    integer a_in = 0, a_out = 0, b_in = 0, b_out = 0, c_in = 0, c_out = 0, errors = 0, i;

    reg [NWA-1:0] wa; reg [DWA-1:0] da; reg [NWA-1:0] qa;
    reg [NWB-1:0] wb; reg [DWB-1:0] db;
    reg [NWC-1:0] wc; reg [DWC-1:0] dc;
    reg [127:0] rnd;
    reg [15:0] sd;
    reg [79:0] sn;

    function [127:0] next_random(input [127:0] x);
        reg [127:0] y;
        begin
            y = x ^ (x << 13);
            y = y ^ (y >> 7);
            y = y ^ (y << 17);
            next_random = y;
        end
    endfunction

    always @(posedge clk) begin
        if (a_out_valid) begin
            if (a_ovf !== a_exp_o[a_out] || (!a_exp_o[a_out] && a_q !== a_exp_q[a_out]) ||
                a_out_tag !== a_exp_t[a_out]) begin
                errors = errors + 1;
                if (errors < 8) $display("A mismatch #%0d got %0d/%b exp %0d/%b", a_out, a_q, a_ovf, a_exp_q[a_out], a_exp_o[a_out]);
            end
            a_out = a_out + 1;
        end
        if (b_out_valid) begin
            if (b_ovf !== b_exp_o[b_out] || (!b_exp_o[b_out] && b_q !== b_exp_q[b_out])) begin
                errors = errors + 1;
                if (errors < 8) $display("B mismatch #%0d got %0d exp %0d", b_out, b_q, b_exp_q[b_out]);
            end
            b_out = b_out + 1;
        end
        if (c_out_valid) begin
            if (c_ovf !== c_exp_o[c_out] || (!c_exp_o[c_out] && c_q !== c_exp_q[c_out])) begin
                errors = errors + 1;
                if (errors < 8) $display("C mismatch #%0d got %0d exp %0d", c_out, c_q, c_exp_q[c_out]);
            end
            c_out = c_out + 1;
        end
    end

    task automatic push_a(input [NWA-1:0] n, input [DWA-1:0] d);
        reg [NWA-1:0] q;
        begin
            q = n / {{(NWA-DWA){1'b0}}, d};
            a_valid = 1; a_num = n; a_den = d; a_tag = a_in[15:0];
            a_exp_o[a_in] = q >= (76'd1 << QBA);
            a_exp_q[a_in] = q[QBA-1:0];
            a_exp_t[a_in] = a_in[15:0];
            a_in = a_in + 1;
        end
    endtask

    task automatic push_b(input [NWB-1:0] n, input [DWB-1:0] d);
        reg [NWB-1:0] q;
        begin
            q = n / d;
            b_valid = 1; b_num = n; b_den = d;
            b_exp_o[b_in] = q >= (32'd1 << QBB);
            b_exp_q[b_in] = q[QBB-1:0];
            b_in = b_in + 1;
        end
    endtask

    task automatic push_c(input [NWC-1:0] n, input [DWC-1:0] d);
        reg [NWC-1:0] q;
        begin
            q = n / {{(NWC-DWC){1'b0}}, d};
            c_valid = 1; c_num = n; c_den = d;
            c_exp_o[c_in] = q >= (48'd1 << QBC);
            c_exp_q[c_in] = q[QBC-1:0];
            c_in = c_in + 1;
        end
    endtask

    task automatic run_seq(input [79:0] n, input [15:0] d);
        reg [79:0] q;
        begin
            q = n / {64'd0, d};
            @(negedge clk);
            s_start = 1; s_num = n; s_den = d;
            @(negedge clk);
            s_start = 0;
            while (!s_done) @(negedge clk);
            if (q >= (80'd1 << 64)) begin
                if (!s_ovf) begin errors = errors + 1; $display("seq expected overflow"); end
            end else if (s_ovf || s_q !== q[63:0]) begin
                errors = errors + 1;
                $display("seq mismatch %0d / %0d got %0d exp %0d", n, d, s_q, q[63:0]);
            end
        end
    endtask

    initial begin
        rnd = 128'h9e3779b97f4a7c15f39cc0605cedc835;
        repeat (4) @(negedge clk);
        reset = 0;
        // Boundary: largest in-range numerator and the first overflowing one.
        for (i = 0; i < 400; i = i + 1) begin
            rnd = next_random(rnd);
            da = rnd[DWA-1:0] | 1;
            rnd = next_random(rnd);
            wa = {rnd[75:0]};
            case (i % 6)
                0: wa = wa;
                1: wa = ({{(NWA-DWA){1'b0}}, da} << QBA) - 1;
                2: wa = ({{(NWA-DWA){1'b0}}, da} << QBA);
                3: wa = ({{(NWA-DWA){1'b0}}, da} << QBA) - {{(NWA-DWA){1'b0}}, da};
                4: wa = rnd[NWA-1:0] >> (i % 40);
                5: wa = {{(NWA-1){1'b0}}, 1'b0};
            endcase
            push_a(wa, da);
            rnd = next_random(rnd);
            db = rnd[24:0] | 1;
            case (i % 4)
                0: wb = {7'd0, rnd[40:16]} * 1;
                1: wb = db * 127 + (db >> 1);
                2: wb = db * 128 - 1;
                3: wb = rnd[63:32];
            endcase
            push_b(wb, db);
            rnd = next_random(rnd);
            dc = (32'd1 << 30) + (rnd[29:0]);
            wc = (48'd1 << 46) + (dc >> 1);
            if (i % 5 == 0) wc = {rnd[47:0]};
            push_c(wc, dc);
            @(negedge clk);
        end
        a_valid = 0; b_valid = 0; c_valid = 0;
        repeat (QBA + 8) @(negedge clk);
        for (i = 0; i < 60; i = i + 1) begin
            rnd = next_random(rnd);
            sd = rnd[79:64] | 16'd1;
            case (i % 4)
                0: sn = {2'b0, rnd[77:0]};
                1: sn = {16'd0, rnd[63:0]} * {64'd0, sd};
                2: sn = {sd, 64'd0} - 80'd1;
                3: sn = {sd, 64'd0};
            endcase
            run_seq(sn, sd);
        end
        if (a_out != a_in || b_out != b_in || c_out != c_in)
            errors = errors + 1;
        if (errors == 0)
            $display("PASS: div_pipe (%0d/%0d/%0d vectors) and div_seq match integer division", a_in, b_in, c_in);
        else
            $fatal(1, "divider mismatches: %0d (outputs %0d/%0d/%0d of %0d/%0d/%0d)", errors, a_out, b_out, c_out, a_in, b_in, c_in);
        $finish;
    end

    initial begin
        #200000000;
        $fatal(1, "divider testbench timeout");
    end
endmodule
