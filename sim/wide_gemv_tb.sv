`timescale 1ns/1ps

// wide_gemv on its own against exact arithmetic: random shapes, extreme bytes,
// scales and steps, ports that answer independently, overflow, bad metadata and
// bad reads. After every failure the next command must be right. A third of the runs
// with an even number of inputs take half of them from a second scratch. With PICK, as many
// picks follow (ADR-0024), with close and equal scores, negative ones and the same failures.
module wide_gemv_tb;
    parameter integer PORTS = 32, INPUTS = 2, READ_WORDS = 8, RUNS = 400, READ_LATENCY = 1, PICK = 0;
    localparam integer GROUP = 8 * PORTS, SCRATCH = 65536, BEATS = 16384;
    reg clk = 0;
    always #2 clk = !clk;
    reg reset = 1, start = 0;
    reg [28:0] address = 0;
    reg [15:0] activation = 0, output_base = 0, rows = 0, columns = 0, step_base = 0;
    reg [7:0] inputs = 0;
    wire done, error, busy, stalled, beat, write_enable;
    wire [16*READ_WORDS-1:0] read_address;
    reg twin = 0, second = 0, triple = 0, third = 0, merge = 0, pick = 0;
    wire write_second, write_third, write_both;
    reg several = 0;
    reg [1:0] alone = 0;                           // the only side of a command, if not several
    reg [32*READ_WORDS-1:0] read_data, read_now, read_data_b, read_now_b, read_data_c, read_now_c, read_late [1:2], read_late_b [1:2], read_late_c [1:2];
    always @* for (int rn = 0; rn < READ_WORDS; rn++) begin
        read_now[32*rn +: 32] = scratch[0][read_address[16*rn +: 16]];
        read_now_b[32*rn +: 32] = scratch[1][read_address[16*rn +: 16]];
        read_now_c[32*rn +: 32] = scratch[2][read_address[16*rn +: 16]];
    end
    wire [15:0] write_address;
    wire [3:0] write_mask;
    wire [127:0] write_data;
    wire [PORTS*29-1:0] araddr;
    wire [PORTS*4-1:0] arlen;
    wire [PORTS-1:0] arvalid;
    reg [PORTS-1:0] arready = 0, rerror = 0, rlast = 0, rvalid = 0;
    reg [PORTS*256-1:0] rdata = 0;
    wide_gemv #(.PORTS(PORTS), .INPUTS(INPUTS), .READ_WORDS(READ_WORDS), .READ_LATENCY(READ_LATENCY), .PICK(PICK)) dut (.*);

    reg [31:0] scratch [0:2][0:SCRATCH-1];
    integer w, writes = 0;
    always @(posedge clk) begin
        read_data <= READ_LATENCY == 1 ? read_now : read_late[READ_LATENCY-1];
        read_data_b <= READ_LATENCY == 1 ? read_now_b : read_late_b[READ_LATENCY-1];
        read_data_c <= READ_LATENCY == 1 ? read_now_c : read_late_c[READ_LATENCY-1];
        read_late_c[1] <= read_now_c;
        read_late_c[2] <= read_late_c[1];
        read_late[1] <= read_now;
        read_late_b[1] <= read_now_b;
        read_late[2] <= read_late[1];
        read_late_b[2] <= read_late_b[1];
        if (write_enable && !busy) $fatal(1, "a result after the command ended");
        if (write_enable && (!several && write_second || !triple && write_third || write_second && write_third)) $fatal(1, "a result for the wrong side");
        if (write_enable) begin
            for (w = 0; w < 4; w = w + 1)
                if (write_mask[w]) begin
                    for (int z = 0; z < 3; z++)
                        if (write_both || z == (several ? (write_third ? 2 : int'(write_second)) : int'(alone)))
                            scratch[z][16'(write_address + w)] <= write_data[32*w +: 32];
                    writes = writes + 1;
                end
        end
    end

    // Ports: a queue of bursts each, answered in order at their own pace.
    reg [32*PORTS*8-1:0] store [0:BEATS-1];
    integer speed = 0, bad_port = -1, bad_beat = 0;
    genvar g;
    generate for (g = 0; g < PORTS; g = g + 1) begin : port
        reg [28:0] queue [0:63];
        integer size [0:63], due [0:63], head = 0, tail = 0, at = 0, now = 0, seen = 0;
        always @(posedge clk) begin
            now = now + 1;
            if (reset) begin
                rvalid[g] <= 0;
                arready[g] <= 0;
            end else begin
                if (start) seen = 0;
                if (arvalid[g] && arready[g]) begin
                    if (araddr[29*g +: 4] + arlen[4*g +: 4] > 15) $fatal(1, "burst crosses 512 bytes");
                    if (tail - head >= 64) $fatal(1, "too many bursts");
                    queue[tail % 64] = araddr[29*g +: 29];
                    size[tail % 64] = int'(arlen[4*g +: 4]) + 1;
                    due[tail % 64] = now + 20 + (speed == 0 ? 0 : $urandom % 40);
                    tail = tail + 1;
                end
                arready[g] <= speed == 0 || $urandom % 4 != 0;
                rvalid[g] <= 0;
                if (head != tail && now >= due[head % 64] && (speed == 0 || $urandom % (speed + 1) == 0)) begin
                    rvalid[g] <= 1;
                    rdata[256*g +: 256] <= store[(queue[head % 64] + at) % BEATS][256*g +: 256];
                    rerror[g] <= g == bad_port && seen == bad_beat;
                    seen = seen + 1;
                    at = at + 1;
                    rlast[g] <= at == size[head % 64];
                    if (at == size[head % 64]) begin
                        at = 0;
                        head = head + 1;
                    end
                end
            end
        end
    end endgenerate

    function automatic [7:0] weight_byte(input integer kind);
        case (kind)
            0: weight_byte = 8'($urandom);
            1: weight_byte = $urandom % 2 ? 8'h80 : 8'h7f;
            2: weight_byte = 8'h80;
            default: weight_byte = 8'($urandom % 5 - 2);
        endcase
    endfunction

    integer merges = 0, twins = 0, triples = 0, s, h, half, run, i, r, c, b, k, stride, row_beats, kind, beat_index, group_beat, failures, faults, words, cycles, best;
    reg [31:0] scale, step;
    reg signed [31:0] dot;
    reg signed [127:0] exact, magnitude;
    reg signed [31:0] expected [0:INPUTS-1][0:4095];
    reg fails;
    integer picks = 0, kept = 0, groups, position, quick, top0, top1, row0, row1, peak, listed, winner;
    reg signed [31:0] winning;
    // A pick by the rules of ADR-0024 for input h of side s. Sets winner, and fails on a bad scale or value.
    task automatic reference_pick(input integer s, input integer h);
        begin
            peak = 0; listed = 0; winner = -1; winning = 0;
            for (int g = 0; g < groups; g++) begin
                row0 = -1; row1 = -1; top0 = 0; top1 = 0;
                for (int m = 0; m < 64; m++) begin
                    position = 64*g + m;
                    quick = 0;
                    for (int c = 0; c < 8*PORTS; c++)
                        quick = quick + $signed(store[(address + position/4) % BEATS][8*(8*PORTS*(position % 4) + c) +: 8]) *
                                        $signed(scratch[s][columns + 64*h + c/4][8*(c%4) +: 8]);
                    if (row0 < 0 || quick > top0) begin
                        row1 = row0; top1 = top0; row0 = position; top0 = quick;
                    end else if (row1 < 0 || quick > top1) begin
                        row1 = position; top1 = quick;
                    end
                end
                if (g == 0 || top0 > peak) peak = top0;
                for (int m = 0; m < 2; m++) if (m == 0 ? 4*top0 >= peak || top0 == peak : 4*top1 >= peak || top1 == peak) begin
                    position = m == 0 ? row0 : row1;
                    dot = 0;
                    for (int c = 0; c < 32*PORTS; c++)
                        dot = dot + $signed(store[(address + 16*groups + 2*position + 1) % BEATS][8*c +: 8]) *
                                    $signed(scratch[s][activation + 8*PORTS*h + c/4][8*(c%4) +: 8]);
                    scale = store[(address + 16*groups + 2*position) % BEATS][31:0];
                    step = scratch[s][step_base + h];
                    exact = 128'(dot) * $signed({96'd0, scale}) * $signed({96'd0, step});
                    magnitude = ((exact < 0 ? -exact : exact) + (128'sd1 << 29)) >>> 30;
                    exact = exact < 0 ? -magnitude : magnitude;
                    if (exact > 128'sd2147483647 || exact < -128'sd2147483648 || scale[31] || step[31] || step == 0) fails = 1;
                    if (winner < 0 || $signed(exact[31:0]) > winning) begin
                        winner = position;
                        winning = exact[31:0];
                    end
                    listed = listed + 1;
                end
            end
        end
    endtask
    task automatic command(input integer check_speed);
        begin
            @(negedge clk) start = 1;
            @(negedge clk) start = 0;
            cycles = 1;
            while (!done) begin
                @(negedge clk) cycles = cycles + 1;
                if (cycles > 2000000) $fatal(1, "run %0d hangs", run);
            end
            if (check_speed != 0 && cycles > check_speed) $fatal(1, "run %0d took %0d cycles, limit %0d", run, cycles, check_speed);
        end
    endtask
    initial begin
        failures = 0; faults = 0; words = 0; best = 0;
        repeat (5) @(negedge clk);
        reset = 0;
        repeat (5) @(negedge clk);
        for (run = 0; run < RUNS; run = run + 1) begin
            speed = run % 3;
            rows = run < 40 ? run + 1 : run % 10 == 0 ? 1000 + $urandom % 1000 : 1 + $urandom % 600;
            columns = run % 7 == 0 ? 4096 : run % 7 == 1 ? 32 * PORTS : 1 + $urandom % 4096;
            if (run % 13 == 5) columns = 1 + $urandom % 40;
            inputs = 1 + $urandom % INPUTS;
            twin = inputs % 2 == 0 && $urandom % 3 == 0;
            if (inputs > 4) inputs = 6;
            triple = INPUTS == 6 && (inputs == 6 || inputs == 3 && $urandom % 2 == 0);
            if (inputs == 6 || triple) twin = 0;
            several = twin || triple;
            second = !several && $urandom % 4 == 0;
            third = INPUTS == 6 && !several && !second && $urandom % 3 == 0;
            alone = third ? 2'd2 : 2'(second);
            merge = inputs == 6 || (inputs == 2 && !twin || inputs == 4 && twin) && $urandom % 2 == 0;
            half = twin ? int'(inputs) / 2 : triple ? int'(inputs) / 3 : INPUTS;
            stride = (int'(columns) + 3) / 4;
            row_beats = (int'(columns) + 32*PORTS - 1) / (32*PORTS);
            address = $urandom % 512;
            step_base = $urandom % 64;
            activation = 100 + $urandom % 64;
            output_base = 100 + 64 + INPUTS * 1024 + $urandom % 64;
            kind = run % 5 == 4 ? 1 + $urandom % 2 : run % 5 == 3 ? 3 : 0;
            fails = 0;
            for (i = 0; i < INPUTS; i = i + 1) begin
                step = run % 5 == 4 ? 32'd1 + $urandom % 3 : 1 + ($urandom % (1 << (4 + $urandom % 8)));
                if (run % 29 == 7 && i == 0) step = $urandom % 2 ? 0 : 32'h80000001;
                s = several ? i / half : int'(alone);
                h = i % half;
                if (i < inputs) begin
                    scratch[s][step_base + h] = step;
                    if (!several) for (k = 0; k < 3; k = k + 1) if (k != s) scratch[k][step_base + h] = $urandom;
                end
                if (i < inputs) for (c = 0; c < stride; c = c + 1) begin
                    for (b = 0; b < 4; b = b + 1) scratch[s][activation + h*stride + c][8*b +: 8] = weight_byte(kind);
                end
            end
            for (r = 0; r < rows; r = r + 1) begin
                group_beat = address + (r / GROUP) * (1 + GROUP * row_beats);
                beat_index = group_beat + 1 + (r % GROUP) * row_beats;
                if (r % GROUP == 0) store[group_beat % BEATS] = 0;
                scale = 1 + $urandom % (1 << (10 + $urandom % 20));
                if (run % 5 != 4) scale = scale >> 4;
                if (run % 31 == 9 && r == rows / 2) scale[31] = 1;
                store[group_beat % BEATS][32*(r % GROUP) +: 32] = scale;
                for (k = 0; k < row_beats; k = k + 1) store[(beat_index + k) % BEATS] = 0;
                for (c = 0; c < columns; c = c + 1)
                    store[(beat_index + c / (32*PORTS)) % BEATS][8*(c % (32*PORTS)) +: 8] = weight_byte(kind);
                for (i = 0; i < inputs; i = i + 1) begin
                    dot = 0;
                    s = several ? i / half : int'(alone);
                    h = i % half;
                    for (c = 0; c < columns; c = c + 1)
                        dot = dot + $signed(store[(beat_index + c / (32*PORTS)) % BEATS][8*(c % (32*PORTS)) +: 8]) *
                                    $signed(scratch[s][activation + h*stride + c/4][8*(c%4) +: 8]);
                    step = scratch[s][step_base + h];
                    exact = 128'(dot) * $signed({96'd0, scale}) * $signed({96'd0, step});
                    magnitude = ((exact < 0 ? -exact : exact) + (128'sd1 << 29)) >>> 30;
                    exact = exact < 0 ? -magnitude : magnitude;
                    expected[i][r] = exact[31:0];
                    // Inputs 2k and 2k + 1 leave their sum in the place of 2k.
                    if (merge && i % 2 == 1) begin
                        exact = 128'($signed(expected[i-1][r])) + 128'($signed(exact[31:0]));
                        expected[i-1][r] = exact[31:0];
                        if (exact > 128'sd2147483647 || exact < -128'sd2147483648) fails = 1;
                    end
                    if (exact > 128'sd2147483647 || exact < -128'sd2147483648 || scale[31] || step[31] || step == 0) fails = 1;
                end
            end
            bad_port = run % 17 == 3 ? $urandom % PORTS : -1;
            bad_beat = $urandom % (rows * row_beats + (rows + GROUP - 1) / GROUP);
            for (s = 0; s < 3; s = s + 1) begin
                for (i = 0; i < INPUTS * rows; i = i + 1) scratch[s][output_base + i] = 32'hdeadbeef;
                scratch[s][output_base - 16'd1] = 32'h600dcafe;
            end
            // Full speed: a wide beat a cycle after a fixed start.
            command(speed == 0 && !fails && bad_port < 0
                    ? rows * row_beats + (rows + GROUP - 1) / GROUP + inputs * (stride / READ_WORDS + 1) + 150 : 0);
            if (error !== (fails || bad_port >= 0))
                $fatal(1, "run %0d: error %0d, expected %0d (bad port %0d)", run, error, fails, bad_port);
            for (i = 0; i < inputs; i = i + 1 + 32'(merge))
                for (r = 0; r < rows; r = r + 1) begin
                    s = several ? i / half : int'(alone);
                    h = i % half;
                    if (scratch[s][output_base + h*rows + r] !== expected[i][r] &&
                        !(error && scratch[s][output_base + h*rows + r] === 32'hdeadbeef))
                        $fatal(1, "run %0d, %0dx%0d, input %0d of %0d, row %0d: %h, expected %h", run, rows, columns, i,
                               inputs, r, scratch[s][output_base + h*rows + r], expected[i][r]);
                    words = words + (error ? 0 : 1);
                end
            for (s = 0; s < 3; s = s + 1) begin
                if (scratch[s][output_base - 16'd1] !== 32'h600dcafe) $fatal(1, "run %0d wrote outside its output", run);
                for (i = several && s >= (triple ? 3 : 2) || !several && s != int'(alone) ? 0 : merge ? rows : several ? half * rows : inputs * rows; i < INPUTS * rows; i = i + 1)
                    if (scratch[s][output_base + i] !== 32'hdeadbeef) $fatal(1, "run %0d wrote outside its output", run);
            end
            if (twin) twins = twins + 1;
            if (triple) triples = triples + 1;
            if (merge) merges = merges + 1;
            if (busy !== 0) $fatal(1, "busy after done");
            if (bad_port >= 0) faults = faults + 1;
            else if (error) failures = failures + 1;
        end
        merge = 0;
        for (run = 0; PICK != 0 && run < RUNS / 4; run = run + 1) begin
            speed = run % 3;
            pick = 1;
            groups = run < 8 ? run + 1 : 1 + $urandom % (run % 10 == 0 ? 80 : 24);
            rows = groups;
            inputs = 1 + run % (INPUTS == 6 ? 3 : 2);
            twin = inputs == 2 && $urandom % 3 != 0;
            triple = inputs == 3;
            several = twin || triple;
            second = !several && $urandom % 4 == 0;
            third = INPUTS == 6 && !several && !second && $urandom % 3 == 0;
            alone = third ? 2'd2 : 2'(second);
            address = 2 * ($urandom % 256);
            step_base = $urandom % 64;
            activation = 100 + $urandom % 64;
            columns = activation + 512 + $urandom % 64;
            output_base = columns + 128 + $urandom % 64;
            kind = run % 7 == 6 ? 1 : run % 7 == 5 ? 3 : 0;
            fails = 0;
            for (s = 0; s < 3; s = s + 1) begin
                for (i = 0; i < 2; i = i + 1) scratch[s][step_base + i] = run % 19 == 11 && i == 0 ? 0 : 1 + $urandom % 5000;
                for (i = 0; i < 512; i = i + 1) for (b = 0; b < 4; b = b + 1) scratch[s][activation + i][8*b +: 8] = weight_byte(kind);
                for (i = 0; i < 128; i = i + 1) for (b = 0; b < 4; b = b + 1) scratch[s][columns + i][8*b +: 8] = weight_byte(kind);
                scratch[s][output_base - 16'd1] = 32'h600dcafe;
                for (i = 0; i < 4; i = i + 1) scratch[s][output_base + i] = 32'hdeadbeef;
            end
            for (r = 0; r < 144 * groups; r = r + 1)
                for (c = 0; c < 8 * PORTS; c = c + 1)
                    store[(address + r) % BEATS][32*c +: 32] = {weight_byte(kind), weight_byte(kind), weight_byte(kind), weight_byte(kind)};
            // Rows equal to an earlier one give equal scores, in the group and across groups.
            for (r = 0; r < groups; r = r + 1) begin
                position = 64*r + $urandom % 64;
                c = $urandom % (64 * groups);
                store[(address + position/4) % BEATS][8*8*PORTS*(position % 4) +: 64*PORTS] =
                    store[(address + c/4) % BEATS][8*8*PORTS*(c % 4) +: 64*PORTS];
                store[(address + 16*groups + 2*position + 1) % BEATS] = store[(address + 16*groups + 2*c + 1) % BEATS];
            end
            // Every score negative: all rows opposed to the input of side `second`.
            if (run % 7 == 4) for (r = 0; r < 64*groups; r = r + 1) for (c = 0; c < 8*PORTS; c = c + 1)
                store[(address + r/4) % BEATS][8*(8*PORTS*(r%4) + c) +: 8] =
                    $signed(scratch[alone][columns + c/4][8*(c%4) +: 8]) > 0 ? -8'(1 + $urandom % 100) : 8'(1 + $urandom % 100);
            for (r = 0; r < 64 * groups; r = r + 1) begin
                scale = 1 + $urandom % (1 << (10 + $urandom % 16));
                if (run % 7 == 5) scale = 32'd900;
                if (run % 23 == 17) scale[31] = $urandom % 8 == 0;
                store[(address + 16*groups + 2*r) % BEATS][31:0] = scale;
            end
            for (i = 0; i < inputs; i = i + 1) begin
                reference_pick(several ? i : int'(alone), several ? 0 : i);
                expected[i][0] = winner;
                kept = kept + listed;
                if (i == 0) c = listed; else c = c + listed;
            end
            bad_port = run % 17 == 3 ? $urandom % PORTS : -1;
            bad_beat = $urandom % (16 * groups + (run % 2) * 2);
            command(speed == 0 && !fails && bad_port < 0 ? 16*groups + 2*c + 220*int'(inputs) + 250 : 0);
            if (error !== (fails || bad_port >= 0)) $fatal(1, "pick %0d: error %0d, expected %0d (bad port %0d)", run, error, fails, bad_port);
            for (i = 0; i < inputs; i = i + 1)
                for (s = 0; s < 3; s = s + 1) if (!error && scratch[s][output_base + i] !== expected[i][0])
                    $fatal(1, "pick %0d of %0d groups, input %0d, side %0d: %0d, expected %0d", run, groups, i, s,
                           scratch[s][output_base + i], expected[i][0]);
            for (s = 0; s < 3; s = s + 1) begin
                if (scratch[s][output_base - 16'd1] !== 32'h600dcafe) $fatal(1, "pick %0d wrote outside its output", run);
                for (i = int'(inputs); i < 4; i = i + 1)
                    if (scratch[s][output_base + i] !== 32'hdeadbeef) $fatal(1, "pick %0d wrote outside its output", run);
            end
            if (busy !== 0) $fatal(1, "busy after done");
            if (error) faults = faults + 1; else picks = picks + 1;
        end
        pick = 0;
        // Nothing to do is a success.
        rows = 0;
        command(0);
        if (error) $fatal(1, "empty command failed");
        if (failures == 0 || faults == 0) $fatal(1, "no failing case was drawn");
        $display("PASS: wide_gemv, %0d ports, %0d inputs, %0d read words: %0d commands, %0d exact words, %0d arithmetic failures, %0d bus errors, %0d on two sides, %0d on three, %0d merged, %0d picks from %0d candidates",
                 PORTS, INPUTS, READ_WORDS, RUNS, words, failures, faults, twins, triples, merges, picks, kept);
        $finish;
    end
endmodule
