`timescale 1ns/1ps
// The batched vector commands (ADR-0022) against the commands they replace, on the same
// unit and the same random words: HEAD_RMS against one RMS a head, HIGHLOW against
// QUANTIZE, REMAINDER, QUANTIZE. Memory must agree word for word, and so must success.
module batched_ops_tb #(parameter integer HEAD_DIM = 128, VLANES = 16, SCRATCH_LATENCY = 2, RUNS = 400);
    localparam [15:0] SOURCE = 0, GAINS = 9000, EPSILON = 9300, HIGH = 10000, LOW = 12000, STEPS = 14000,
                      TEMP = 20000, OUT = 30000;
    reg clk = 0, reset = 1, start = 0;
    always #2 clk = !clk;
    reg [7:0] operation = 0;
    reg [15:0] source = 0, destination = 0, auxiliary = 0, extra = 0, count = 0, table_base = 0;
    wire done, error, write_enable;
    wire [16*VLANES-1:0] ra, rb, rc;
    reg [32*VLANES-1:0] da [0:2], db [0:2], dc [0:2];
    wire [15:0] wa;
    wire [32*VLANES-1:0] wd;
    wire [VLANES-1:0] wm;
    reg [31:0] mem [0:65535];
    reg [31:0] want [0:65535];
    v2_scaled_ops #(.HEAD_DIM(HEAD_DIM), .VLANES(VLANES), .SCORE_WORDS(2), .ATTENTION(0), .BATCHED(1),
                    .SCRATCH_LATENCY(SCRATCH_LATENCY)) dut (
        .clk(clk), .reset(reset), .start(start), .stream_mode(1'b0), .last_query(3'd0), .kv_valid(1'b0), .kv_lanes('0),
        .kv_ready(), .abort(1'b0), .stalled(), .operation(operation), .source(source), .destination(destination),
        .auxiliary(auxiliary), .extra(extra), .count(count), .table_base(table_base), .done(done), .error(error),
        .read_a_lanes(ra), .read_b_lanes(rb), .read_c_lanes(rc), .data_a_in(da[SCRATCH_LATENCY-1]),
        .data_b_in(db[SCRATCH_LATENCY-1]), .data_c_in(dc[SCRATCH_LATENCY-1]), .write_enable(write_enable),
        .write_address(wa), .write_data_lanes(wd), .write_mask(wm));
    integer l;
    always @(posedge clk) begin
        for (l = 0; l < VLANES; l = l + 1) begin
            da[0][32*l +: 32] <= mem[ra[16*l +: 16]];
            db[0][32*l +: 32] <= mem[rb[16*l +: 16]];
            dc[0][32*l +: 32] <= mem[rc[16*l +: 16]];
            if (write_enable && wm[l]) mem[wa + 16'(l)] <= wd[32*l +: 32];
        end
        da[1] <= da[0]; db[1] <= db[0]; dc[1] <= dc[0];
        da[2] <= da[1]; db[2] <= db[1]; dc[2] <= dc[1];
    end

    integer cycles, slow, fast, run, i, h, heads, failures = 0, words = 0, kind, size;
    integer slow_rms = 0, fast_rms = 0, slow_split = 0, fast_split = 0;
    reg failed, bad;
    task automatic command(input [7:0] op, input [15:0] s, d, a, e, n, t);
        begin
            @(negedge clk);
            {operation, source, destination, auxiliary, extra, count, table_base} = {op, s, d, a, e, n, t};
            start = 1;
            @(negedge clk);
            start = 0;
            {operation, source, destination, auxiliary, extra, count, table_base} = '1;
            cycles = 1;
            while (!done) begin
                @(negedge clk) cycles = cycles + 1;
                if (cycles > 20000) $fatal(1, "operation %0d of %0d words hangs", op, n);
            end
            bad = error;
            repeat (2) @(negedge clk);             // the last write lands
        end
    endtask
    function automatic [31:0] draw(input integer k);
        case (k)
            0: draw = $urandom % (1 << 20) - (1 << 19);
            1: draw = $urandom;
            2: draw = 0;
            3: draw = $urandom % 3 - 1;
            4: draw = $urandom % 2 ? 32'h80000000 : 32'h7fffffff;
            default: draw = $urandom % (1 << 26) - (1 << 25);
        endcase
    endfunction
    task automatic clear_results;
        for (i = OUT; i < OUT + 4200; i = i + 1) mem[i] = 32'hdeadbeef;
        for (i = HIGH; i < STEPS + 16; i = i + 1) mem[i] = 32'hdeadbeef;
    endtask
    initial begin
        repeat (5) @(negedge clk);
        reset = 0;
        for (run = 0; run < RUNS; run = run + 1) begin
            // Heads of one kind each, so that one command mixes zero, small and huge ones.
            heads = 1 + $urandom % 16;
            if (heads * HEAD_DIM > 4096) heads = 4096 / HEAD_DIM;
            for (h = 0; h < heads; h = h + 1) begin
                kind = run % 4 == 3 ? $urandom % 6 : run % 4 == 2 ? 3 * ($urandom % 2) : 5 * ($urandom % 2);
                for (i = 0; i < HEAD_DIM; i = i + 1) mem[SOURCE + h*HEAD_DIM + i] = draw(kind);
            end
            for (i = 0; i < HEAD_DIM; i = i + 1) mem[GAINS + i] = run % 8 == 7 ? draw(1) : draw(0);
            mem[EPSILON] = run % 3 == 0 ? 0 : $urandom % 5000;
            clear_results;
            failed = 0;
            slow = 0;
            for (h = 0; h < heads && !failed; h = h + 1) begin
                command(12, SOURCE + h*HEAD_DIM, OUT + h*HEAD_DIM, GAINS, EPSILON, HEAD_DIM, 0);
                failed = bad;
                slow = slow + cycles;
            end
            for (i = OUT; i < OUT + 4200; i = i + 1) want[i] = mem[i];
            clear_results;
            command(20, SOURCE, OUT, GAINS, EPSILON, heads * HEAD_DIM, 0);
            if (bad !== failed) $fatal(1, "run %0d: %0d heads: error %0d, expected %0d", run, heads, bad, failed);
            for (i = OUT; i < OUT + 4200; i = i + 1)
                if (mem[i] !== want[i]) $fatal(1, "run %0d: head word %0d is %h, expected %h", run, i - OUT, mem[i], want[i]);
            words = words + (failed ? 0 : heads * HEAD_DIM);
            failures = failures + 32'(failed);
            if (!failed && heads == 16) begin slow_rms = slow; fast_rms = cycles; end

            size = run % 5 == 0 ? 4096 : run % 5 == 1 ? 1024 : 1 + $urandom % 3100;
            kind = run % 6;
            for (i = 0; i < size; i = i + 1) mem[SOURCE + i] = draw(kind);
            clear_results;
            command(11, SOURCE, HIGH, STEPS, 0, size, 0);
            slow = cycles;
            failed = bad;
            command(17, SOURCE, TEMP, 0, 0, size, 0);
            slow = slow + cycles;
            failed = failed || bad;
            command(11, TEMP, LOW, STEPS + 3, 0, size, 0);
            slow = slow + cycles;
            if (failed || bad) $fatal(1, "run %0d: quantisation of %0d words failed", run, size);
            for (i = HIGH; i < STEPS + 16; i = i + 1) want[i] = mem[i];
            clear_results;
            command(21, SOURCE, HIGH, STEPS, LOW, size, STEPS + 3);
            if (bad) $fatal(1, "run %0d: high and low parts of %0d words failed", run, size);
            for (i = HIGH; i < STEPS + 16; i = i + 1)
                if (mem[i] !== want[i]) $fatal(1, "run %0d: %0d words, part word %0d is %h, expected %h", run, size, i - HIGH, mem[i], want[i]);
            words = words + 2 * size;
            if (size == 1024) begin slow_split = slow; fast_split = cycles; end
        end
        if (failures == 0) $fatal(1, "no failing case was drawn");
        $display("PASS: batched vector commands, %0d lanes, %0d-wide heads: %0d runs, %0d words, %0d failures; 16 heads %0d cycles for %0d, 1024 parts %0d for %0d",
                 VLANES, HEAD_DIM, RUNS, words, failures, fast_rms, slow_rms, fast_split, slow_split);
        $finish;
    end
endmodule
