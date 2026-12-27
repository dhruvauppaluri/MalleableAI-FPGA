`timescale 1ns/1ps
// Runs the commands of sim/kv8_vectors.py on kv8_unit and compares every written word.
// An attend of one query also runs with skip_tail 1, 3 and 2: one or two positions more, last or the one
// before the last, whose keys and values are noise, and the same result.
module kv8_unit_tb #(parameter integer HEAD_DIM = 128, LANES = 16, SCRATCH_LATENCY = 2, POSITIONS = 4096);
    reg clk = 0, reset = 1;
    always #2 clk = !clk;
    reg pack_start = 0, attend_start = 0, pair = 0, cancel = 0;
    reg [1:0] skip_tail = 0;
    reg [3:0] more = 0;
    reg [15:0] source = 0, destination = 0, shifts = 0, count = 0;
    wire done, error, stalled, beat_ready, write_enable;
    reg beat_valid = 0;
    reg [8*HEAD_DIM-1:0] beat = 0;
    wire [16*LANES-1:0] ra, rb, rc;
    reg [32*LANES-1:0] da [0:2], db [0:2], dc [0:2];
    wire [15:0] wa;
    wire [32*LANES-1:0] wd;
    wire [LANES-1:0] wm;
    kv8_unit #(.HEAD_DIM(HEAD_DIM), .LANES(LANES), .SCRATCH_LATENCY(SCRATCH_LATENCY), .POSITIONS(POSITIONS)) dut (
        .clk(clk), .reset(reset), .pack_start(pack_start), .attend_start(attend_start), .source(source),
        .destination(destination), .shifts(shifts), .count(count), .value_offset(16'((32'(more) + 1) * HEAD_DIM / 4)), .pair(pair), .more_heads(more), .skip_tail(skip_tail), .cancel(cancel), .done(done), .error(error),
        .stalled(stalled), .beat_valid(beat_valid), .beat_ready(beat_ready), .beat(beat), .read_a_lanes(ra), .read_b_lanes(rb),
        .read_c_lanes(rc), .data_a_in(da[SCRATCH_LATENCY-1]), .data_b_in(db[SCRATCH_LATENCY-1]), .data_c_in(dc[SCRATCH_LATENCY-1]),
        .write_enable(write_enable), .write_address(wa), .write_data_lanes(wd), .write_mask(wm));
    reg [31:0] mem [0:65535];
    integer l, writes = 0;
    reg cancelling = 0;
    always @(posedge clk) begin
        for (l = 0; l < LANES; l = l + 1) begin
            da[0][32*l +: 32] <= mem[ra[16*l +: 16]];
            db[0][32*l +: 32] <= mem[rb[16*l +: 16]];
            dc[0][32*l +: 32] <= mem[rc[16*l +: 16]];
            if (write_enable && wm[l]) begin
                mem[wa + 16'(l)] <= wd[32*l +: 32];
                writes = writes + 1;
            end
        end
        da[1] <= da[0]; db[1] <= db[0]; dc[1] <= dc[0];
        da[2] <= da[1]; db[2] <= db[1]; dc[2] <= dc[1];
        if (done && error && !cancelling) $fatal(1, "unit reported an error");
    end
    reg [8*HEAD_DIM-1:0] beats [0:65535];
    reg [31:0] checks [0:262143];
    reg [63:0] loads [0:262143];
    string prefix;
    integer file, code, kind, first_beat, beat_count, first_check, check_count, first_load, load_count, two;
    integer src, dst, tab, cnt, i, gaps, total = 0, cycles = 0, start, sent, seed = 1, skip, skipped = 0, beats_due, run, heads, extra, at;
    always @(posedge clk) cycles = cycles + 1;
    initial begin
        if (!$value$plusargs("vectors=%s", prefix)) $fatal(1, "+vectors is required");
        if (!$value$plusargs("gaps=%d", gaps)) gaps = 0;
        $readmemh({prefix, ".beats"}, beats);
        $readmemh({prefix, ".checks"}, checks);
        $readmemh({prefix, ".loads"}, loads);
        file = $fopen({prefix, ".commands"}, "r");
        for (i = 0; i < 65536; i = i + 1) mem[i] = 32'hdeadbeef;
        repeat (4) @(negedge clk);
        reset = 0;
        @(negedge clk);
        while ($fscanf(file, "%h %h %h %h %h %h %h %h %h %h %h %h", kind, src, dst, tab, cnt, two, first_beat, beat_count,
                       first_check, check_count, first_load, load_count) == 12) begin
            for (i = first_load; i < first_load + load_count; i = i + 1) mem[loads[i][47:32]] = loads[i][31:0];
            for (skip = 0; skip <= (kind == 1 && !two[0] && cnt + 1 < POSITIONS ? 3 : 0); skip = skip + 1) if (skip != 2 || cnt > 1) begin       // the first beat always counts
            heads = two[7:4] + 1;
            extra = skip == 0 ? 0 : skip == 3 ? 2 : 1;
            beats_due = beat_count + 2 * extra * heads;
            run = cnt + extra;                      // beats of one head's keys, or of its values
            skipped = skipped + 32'(skip != 0);
            for (i = 0; i < check_count + 32; i = i + 1) mem[dst + i] = 32'hdeadbeef;
            writes = 0;
            {source, destination, shifts, count} = {16'(src), 16'(dst), 16'(tab), 16'(cnt + extra)};
            skip_tail = 2'(skip);
            pair = two[0];
            more = two[7:4];
            pack_start = kind == 0;
            attend_start = kind == 1;
            start = cycles;
            @(negedge clk);
            {pack_start, attend_start} = 0;
            {source, destination, shifts, count, pair} = '1;
            more = ~more;
            skip_tail = ~skip_tail;
            sent = 0;
            while (!done) begin
                beat_valid = sent < beats_due && ($unsigned($random(seed)) % 100) >= gaps;
                at = sent % run;
                // Noise lies last (1), in the last two places (3), or before the last (2).
                beat = !beat_valid ? 'x : (skip == 2 ? at == run - 2 : at >= cnt) ? {(HEAD_DIM/4){$random(seed)}} :
                       beats[first_beat + sent / run * cnt + (skip == 2 && at == run - 1 ? at - 1 : at)];
                #1;
                if (beat_valid && beat_ready) sent = sent + 1;
                @(negedge clk);
                if (cycles - start > 100000) $fatal(1, "command did not finish");
            end
            beat_valid = 0;
            if (sent != beats_due) $fatal(1, "%0d of %0d beats taken", sent, beats_due);
            if (writes != check_count) $fatal(1, "%0d words written, expected %0d", writes, check_count);
            for (i = 0; i < check_count; i = i + 1)
                if (mem[dst + i] !== checks[first_check + i])
                    $fatal(1, "kind %0d count %0d word %0d: %h, expected %h", kind, cnt, i, mem[dst + i], checks[first_check + i]);
            total = total + check_count;
            if (gaps == 0 && kind == 1) $display("attend %0d heads, %0d positions, %0d queries: %0d cycles", heads, cnt, 32'(two[0]) + 1, cycles - start);
            @(negedge clk);
            end
        end
        if (total == 0 || skipped == 0) $fatal(1, "no commands");
        // A cancelled command ends with an error and leaves the unit usable.
        attend_start = 1; count = 9; source = 0; destination = 100; shifts = 200;
        @(negedge clk); attend_start = 0;
        repeat (40) @(negedge clk);
        cancelling = 1;
        cancel = 1;
        @(posedge clk); #1 cancel = 0;
        if (!done || !error || beat_ready) $fatal(1, "cancel was ignored");
        $display("PASS: %0d words, %0d attends leave out one or two positions", total, skipped);
        $finish;
    end
endmodule
