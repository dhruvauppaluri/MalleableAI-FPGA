`timescale 1ns/1ps

// Weight-streaming INT8 GEMV as wide as the memory (ADR-0018).
//
// PORTS memory ports each deliver 32 weight bytes a cycle. Port i carries bytes
// 32i..32i+31 of every wide beat, so each port has its own slice of the engine
// (wide_slice) and only sums leave it. A matrix is stored as groups of
// 8*PORTS rows, each group led by one beat of unsigned Q30 row scales, each row
// padded with zeros to whole beats.
//
// Results are those of stream_gemv in scaled mode: round(dot * scale * step /
// 2^30), ties away from zero, with step = scratch[step_base + input], written
// to output_base + input * rows + row. A scale or step with bit 31 set, a zero
// step or a result outside signed INT32 stops the command with `error`. Rows
// written before the failure stay written; the last few before it may be missing.
//
// One wide beat starts whenever every port has its part. From there to the
// scratch write everything has a fixed latency and nothing can block: a row a
// cycle at most enters the restoration units, and each input writes four words
// every fourth row, on its own cycle.
//
// With two sides (ADR-0021) `twin` takes the first half of the inputs from read_data and
// the second half from read_data_b, both from the same addresses, and write_second
// marks the results of the second half. `second` takes everything from read_data_b.
//
// With three sides (INPUTS = 6, ADR-0027) `triple` divides the inputs over read_data, read_data_b and
// read_data_c, `third` takes everything from the last, and write_third marks the last side's results. The
// inputs of all sides load at the same time. A pass with more than four inputs has to merge.
//
// `merge` (ADR-0022) adds the results of inputs 0 and 1, of 2 and 3, and of 4 and 5, and writes the sum
// where the even input's results would go. A sum outside signed INT32 is a failure too.
//
// `pick` (ADR-0024) finds the row with the largest result instead, and writes its position, one word an
// input. A quick pass over a quarter of a beat for each row lists candidates; their full rows decide.
// The address must be an even beat, so that a row and its scale are one burst.
module wide_gemv #(
    parameter integer PORTS = 32,                  // a power of two, at least 8
    parameter integer INPUTS = 2,                  // activation vectors per pass, 2, 4 or 6
    parameter integer MAX_COLUMNS = 4096,
    parameter integer READ_WORDS = 4,              // scratch words read per cycle, 4 or 8
    parameter integer READ_LATENCY = 1,            // cycles from a scratch address to its data, 1 to 3
    parameter integer FIFO_BEATS = 128,            // per port
    parameter integer SPREAD = 6,                  // register stages between here and the slices
    parameter integer PICK = 0,                    // 1 adds pick; needs 32 ports
    parameter integer LIST_LG = 13                 // candidates an input can have
) (
    input wire clk,
    input wire reset,
    input wire start,
    input wire [28:0] address,                     // first wide beat, the same in every port
    input wire [15:0] activation,
    input wire [15:0] output_base,
    input wire [15:0] rows,
    input wire [15:0] columns,
    input wire [7:0] inputs,
    input wire [15:0] step_base,
    input wire twin, second, triple, third, merge, pick,
    output reg done,
    output reg error,
    output wire busy,
    output reg stalled,                            // a beat is due and a port has none
    output reg beat,                               // a wide beat started

    // Scratch reads: data is valid READ_LATENCY cycles after the address.
    output reg [16*READ_WORDS-1:0] read_address,
    input wire [32*READ_WORDS-1:0] read_data, read_data_b, read_data_c,
    // Up to four consecutive words a cycle.
    output reg write_enable,
    output reg [15:0] write_address,
    output reg [3:0] write_mask,
    output reg [127:0] write_data,
    output reg write_second, write_third, write_both,

    // Weight ports: 32-byte beats, bursts of at most 16 inside 512 bytes.
    // Read data is always taken.
    output wire [PORTS*29-1:0] araddr,             // in 32-byte beats, within the port's memory
    output wire [PORTS*4-1:0] arlen,
    output wire [PORTS-1:0] arvalid,
    input wire [PORTS-1:0] arready,
    input wire [PORTS*256-1:0] rdata,
    input wire [PORTS-1:0] rerror,
    input wire [PORTS-1:0] rlast,
    input wire [PORTS-1:0] rvalid
);
    localparam integer PB = $clog2(PORTS);
    localparam integer GROUP = 8 * PORTS;          // rows per scale beat
    localparam integer GB = PB + 3;
    localparam integer BEAT_WORDS = 8 * PORTS;     // activation words per wide beat
    localparam integer WB = PB + 3;
    localparam integer ROW_BEATS = (MAX_COLUMNS + 32*PORTS - 1) / (32*PORTS);
    localparam integer BB = ROW_BEATS > 1 ? $clog2(ROW_BEATS) : 1;
    localparam integer IB = $clog2(INPUTS);
    // Sides that load at the same time, each on a channel of its own.
    localparam integer CHANNELS = INPUTS == 6 ? 3 : 1;
    localparam integer RB = $clog2(READ_WORDS);
    // Cycles from a beat leaving the slice input registers to the slice's sums,
    // set by wide_slice, then the tree below.
    localparam integer SLICE_LATENCY = 14, TREE = 4;

    initial begin
        if (PORTS < 8 || (PORTS & (PORTS - 1)) != 0) $fatal(1, "wide_gemv needs a power of two of at least 8 ports");
        if (INPUTS != 2 && INPUTS != 4 && INPUTS != 6) $fatal(1, "wide_gemv takes 2, 4 or 6 inputs");
        if (READ_WORDS != 4 && READ_WORDS != 8) $fatal(1, "wide_gemv reads 4 or 8 words a cycle");
        if (PICK != 0 && (PORTS != 32 || MAX_COLUMNS < 2048)) $fatal(1, "pick needs 32 ports and room for two activation beats");
    end

    localparam [2:0] IDLE = 0, SIZE = 1, STEP = 2, LOAD = 3, STREAM = 4, FLUSH = 5;
    reg [2:0] state;
    // The request, registered: the caller's decode ends here.
    reg start_q;
    reg [28:0] address_q;
    reg [15:0] activation_q, output_q, rows_q, columns_q, step_q;
    reg [7:0] inputs_q;
    reg twin_q, second_q, triple_q, third_q, merge_q, pick_q;
    always @(posedge clk) begin
        start_q <= start && !reset;
        {address_q, activation_q, output_q, rows_q, columns_q, step_q, inputs_q, twin_q, second_q, triple_q, third_q, merge_q, pick_q} <=
            {address, activation, output_base, rows, columns, step_base, inputs, twin, second, triple, third, merge, PICK != 0 && pick};
    end
    assign busy = state != IDLE || start_q;
    integer i, p, n;

    // ----- Request -----
    reg [15:0] row_count, stride, row_beats, act_base, step_addr;
    reg [15:0] first [0:INPUTS-1];                 // output address of each input's row 0
    reg [IB:0] input_count, half;                  // half: first input of side B, or none
    reg [IB:0] share;                              // inputs a side has
    reg [1:0] side_of [0:INPUTS-1];
    reg [IB:0] place [0:INPUTS-1];                 // among the inputs of its side
    reg all_second, all_third, several, merging;
    reg paired;                                    // two inputs on each of several sides
    reg [31:0] beats;
    reg [28:0] base;
    reg [3:0] sizing;
    reg [15:0] group_count;
    reg fetch, clear;
    // A pick streams quick rows (quick), then the listed rows of input `current` (exact).
    reg picking, quick, exact;
    reg [IB:0] current;
    reg [28:0] exact_base;
    wire failing_pick, listed;
    reg pick_done, pick_over;

    // ----- Scratch reads: the steps, then every activation word -----
    // Address register, scratch, data register.
    localparam integer SEEN = 1 + READ_LATENCY;
    reg [15:0] load_base, load_word;
    reg [IB:0] load_input;
    reg load_quick;                                // the second round of a pick
    reg [SEEN:0] issue_valid, step_seen;
    reg [IB:0] tag_input [0:SEEN];
    reg [15:0] tag_word [0:SEEN];
    reg [SEEN:0] tag_quick;
    reg [31:0] step [0:INPUTS-1];
    reg [32*READ_WORDS-1:0] words, step_words;     // step_words: side B's steps
    reg [32*READ_WORDS-1:0] words_b, words_c;      // channels 1 and 2
    reg [INPUTS-1:0] load_mask;                    // the inputs that take these words
    reg word_second;
    wire load_row_end = load_word + 16'(READ_WORDS) >= (load_quick ? 16'(2 * PORTS) : stride);
    always @(posedge clk) begin
        for (i = 0; i < READ_WORDS; i = i + 1)
            read_address[16*i +: 16] <= (state == STEP ? step_addr : load_base + load_word) + 16'(i);
        word_second <= all_second || tag_input[SEEN-2] >= half;
        if (CHANNELS == 1) words <= word_second ? read_data_b : read_data;
        else begin                                 // one side alone is on every channel
            words <= all_second ? read_data_b : all_third ? read_data_c : read_data;
            words_b <= all_second || several ? read_data_b : all_third ? read_data_c : read_data;
            words_c <= all_third || several ? read_data_c : all_second ? read_data_b : read_data;
        end
        step_words <= all_second ? read_data : read_data_b;
        issue_valid <= reset ? '0 : {issue_valid[SEEN-1:0], state == LOAD};
        step_seen <= reset ? '0 : {step_seen[SEEN-1:0], state == STEP};
        tag_input[0] <= load_input;
        tag_word[0] <= load_word;
        tag_quick <= {tag_quick[SEEN-1:0], load_quick};
        for (i = 1; i <= SEEN; i = i + 1) begin
            tag_input[i] <= tag_input[i-1];
            tag_word[i] <= tag_word[i-1];
        end
        if (step_seen[SEEN])
            for (i = 0; i < INPUTS; i = i + 1)
                if (CHANNELS > 1)
                    step[i] <= 32'((side_of[i] == 2'd0 ? words : side_of[i] == 2'd1 ? words_b : words_c) >> (32 * 32'(place[i])));
                else step[i] <= i < 32'(half) ? words[32*i +: 32] : step_words[32*(i - 32'(half)) % (32*INPUTS) +: 32];
    end

    // ----- Beat start -----
    // Each port reports a stored beat once; a beat may start when all have one.
    // The reports are joined in a registered tree, so the start decision looks at
    // one counter and not at every port.
    wire [PORTS-1:0] arrived, slice_error, slice_quiet;
    wire [PORTS/4-1:0] joined4;
    wire [PORTS/8-1:0] joined8;
    wire joined;
    genvar j;
    generate for (j = 0; j < PORTS / 4; j = j + 1) begin : join4
        token_join #(4) unit (.clk(clk), .reset(reset || clear), .in(arrived[4*j +: 4]), .out(joined4[j]));
    end
    for (j = 0; j < PORTS / 8; j = j + 1) begin : join8
        token_join #(2) unit (.clk(clk), .reset(reset || clear), .in(joined4[2*j +: 2]), .out(joined8[j]));
    end endgenerate
    token_join #(PORTS / 8) join_all (.clk(clk), .reset(reset || clear), .in(joined8), .out(joined));
    reg some, more;                                // at least one / two beats waiting
    reg [7:0] level;
    reg streaming, header_next;
    reg [31:0] beats_left;
    reg [BB-1:0] row_beat;
    reg [GB-1:0] group_row;
    reg [15:0] row;
    wire row_end = 16'(row_beat) + 16'd1 == row_beats;
    wire go = streaming && some;
    always @(posedge clk) begin
        stalled <= streaming && !some;
        beat <= go;
        if (reset || clear) begin
            level <= 0;
            some <= 0;
            more <= 0;
        end else begin
            level <= level + 8'(joined) - 8'(go);
            some <= joined || (go ? more : some);
            more <= go ? level > 2 || (joined && level > 1) : level > 1 || (joined && level != 0);
        end
    end

    // ----- To the slices: control and activation words, SPREAD registers -----
    localparam integer CW = 3 + BB + GB;           // valid, header, last, beat, row in group
    localparam integer AW = 1 + 1 + INPUTS + BB + PB + 1 + 32*READ_WORDS*CHANNELS;    // spread first
    reg [CW-1:0] control [0:SPREAD-2];
    reg [AW-1:0] loading [0:SPREAD-2];
    // The last stage has a copy for every four slices: the slices span the whole chip.
    (* keep = "true" *) reg [AW-1:0] loading_near [0:(PORTS+3)/4-1];
    (* keep = "true" *) reg [CW-1:0] control_near [0:(PORTS+3)/4-1];
    always @* for (int m = 0; m < INPUTS; m++)
        load_mask[m] = issue_valid[SEEN] && (CHANNELS > 1 ? place[m] == tag_input[SEEN] && m < 32'(input_count)
                                                          : 32'(tag_input[SEEN]) == m);
    always @(posedge clk) begin
        control[0] <= {go && !reset, header_next, row_end, quick ? BB'(1) : row_beat, group_row};
        loading[0] <= {tag_quick[SEEN], paired, load_mask,
                       tag_quick[SEEN] ? BB'(1) : BB'(tag_word[SEEN] >> WB), tag_word[SEEN][3 +: PB],
                       tag_word[SEEN][2], (32*READ_WORDS*CHANNELS)'({words_c, words_b, words})};
        for (n = 1; n < SPREAD; n = n + 1) begin
            if (n < SPREAD - 1) control[n] <= control[n-1];
            if (n < SPREAD - 1) loading[n] <= loading[n-1];
        end
        for (n = 0; n < (PORTS+3)/4; n = n + 1) loading_near[n] <= loading[SPREAD-2];
        for (n = 0; n < (PORTS+3)/4; n = n + 1) control_near[n] <= control[SPREAD-2];
    end

    // ----- Slices -----
    // The slices sit next to their ports; one register brings their results here.
    wire [PORTS*INPUTS*21-1:0] far_sum;
    wire [PORTS*32-1:0] far_scale;
    reg [PORTS*INPUTS*21-1:0] slice_sum;
    reg [PORTS*32-1:0] slice_scale;
    always @(posedge clk) begin
        slice_sum <= far_sum;
        slice_scale <= far_scale;
    end
    localparam integer PW = 18;                    // a position in the vocabulary
    wire [PW-1:0] winner;                          // of a pick
    reg [PW:0] asking [0:SPREAD-1];                // valid, position: a listed row to fetch
    wire ask_valid;
    wire [PW-1:0] ask_row;
    always @(posedge clk) begin
        asking[0] <= {ask_valid && !reset, ask_row};
        for (n = 1; n < SPREAD; n = n + 1) asking[n] <= asking[n-1];
    end
    genvar g;
    generate for (g = 0; g < PORTS; g = g + 1) begin : slice
        wide_slice #(.INDEX(g), .PORTS(PORTS), .INPUTS(INPUTS), .CHANNELS(CHANNELS), .BEAT_BITS(BB), .READ_WORDS(READ_WORDS),
                     .FIFO_BEATS(FIFO_BEATS), .PICK(PICK), .POSITION_BITS(PW)) unit (
            .clk(clk), .reset(reset), .clear(clear), .fetch(fetch), .stop(state == FLUSH),
            .base(base), .beats(beats), .exact_base(exact_base), .asking(asking[SPREAD-1]),
            .arrived(arrived[g]), .error(slice_error[g]), .quiet(slice_quiet[g]),
            .control(control_near[g/4]), .loading(loading_near[g/4]),
            .sum(far_sum[21*INPUTS*g +: 21*INPUTS]), .scale(far_scale[32*g +: 32]),
            .araddr(araddr[29*g +: 29]), .arlen(arlen[4*g +: 4]), .arvalid(arvalid[g]), .arready(arready[g]),
            .rdata(rdata[256*g +: 256]), .rerror(rerror[g]), .rlast(rlast[g]), .rvalid(rvalid[g]));
    end endgenerate

    // ----- Sums of all slices, four, two and four at a time -----
    localparam integer Q1 = PORTS / 4, Q2 = PORTS / 8;
    reg signed [22:0] sum1 [0:INPUTS-1][0:Q1-1];
    reg signed [23:0] sum2 [0:INPUTS-1][0:Q2-1];
    reg signed [31:0] dot [0:INPUTS-1];
    reg [31:0] scale1 [0:Q1-1];
    reg [31:0] scale2 [0:Q2-1];
    reg [31:0] scale3;
    reg signed [22:0] part1;
    reg signed [31:0] part3;
    reg [31:0] gather;
    always @(posedge clk) begin
        for (i = 0; i < INPUTS; i = i + 1) begin
            for (p = 0; p < Q1; p = p + 1) begin
                part1 = 0;
                for (n = 0; n < 4; n = n + 1)
                    part1 = part1 + 23'($signed(slice_sum[21*(INPUTS*(4*p + n) + i) +: 21]));
                sum1[i][p] <= part1;
            end
            for (p = 0; p < Q2; p = p + 1) sum2[i][p] <= 24'(sum1[i][2*p]) + 24'(sum1[i][2*p+1]);
            part3 = 0;
            for (p = 0; p < Q2; p = p + 1) part3 = part3 + 32'(sum2[i][p]);
            dot[i] <= part3;
        end
        // At most one slice drives a scale, so the gather is an OR.
        for (p = 0; p < Q1; p = p + 1) begin
            gather = 0;
            for (n = 0; n < 4; n = n + 1) gather = gather | slice_scale[32*(4*p + n) +: 32];
            scale1[p] <= gather;
        end
        for (p = 0; p < Q2; p = p + 1) scale2[p] <= scale1[2*p] | scale1[2*p+1];
        gather = 0;
        for (p = 0; p < Q2; p = p + 1) gather = gather | scale2[p];
        scale3 <= gather;
    end

    // The beat's own control, delayed to meet its dot products.
    localparam integer DELAY = SPREAD + SLICE_LATENCY + TREE;
    reg [DELAY-1:0] due, due_last;
    reg [DELAY-1:0] due_quick;                     // the same for quick rows
    reg [15:0] due_row [0:DELAY-1];
    always @(posedge clk) begin
        due <= reset || clear ? '0 : {due[DELAY-2:0], go && !header_next && !quick};
        due_quick <= reset || clear ? '0 : {due_quick[DELAY-2:0], go && quick};
        due_last <= {due_last[DELAY-2:0], row_end};
        due_row[0] <= row;
        for (n = 1; n < DELAY; n = n + 1) due_row[n] <= due_row[n-1];
    end

    // ----- Accumulate the beats of a row -----
    reg signed [31:0] accumulator [0:INPUTS-1];
    reg signed [31:0] total [0:INPUTS-1];
    reg total_valid, partial;
    reg [31:0] total_scale;
    reg [15:0] total_row;
    always @(posedge clk) begin
        total_valid <= !reset && !clear && due[DELAY-1] && due_last[DELAY-1];
        total_row <= due_row[DELAY-1];
        total_scale <= scale3;                     // driven with the row's last beat
        if (reset || clear) partial <= 0;
        else if (due[DELAY-1]) partial <= !due_last[DELAY-1];
        for (i = 0; i < INPUTS; i = i + 1)
            if (due[DELAY-1]) begin
                accumulator[i] <= (partial ? accumulator[i] : 32'sd0) + dot[i];
                total[i] <= (partial ? accumulator[i] : 32'sd0) + dot[i];
            end
    end

    // ----- Restore, one unit per input -----
    localparam integer RESTORE = 9;                // eight in the unit, one for the merge
    wire [31:0] restored [0:INPUTS-1];
    wire [INPUTS-1:0] restore_invalid;
    reg [31:0] value [0:INPUTS-1];
    reg [INPUTS-1:0] invalid;
    reg signed [32:0] merged;
    always @(posedge clk)
        for (i = 0; i < INPUTS; i = i + 1) begin
            merged = 33'($signed(restored[i])) + (merging && i % 2 == 0 ? 33'($signed(restored[i | 1])) : 33'sd0);
            value[i] <= merged[31:0];
            invalid[i] <= restore_invalid[i] || (merging && restore_invalid[i ^ 1]) || merged[32] != merged[31];
        end
    generate for (g = 0; g < INPUTS; g = g + 1) begin : restore
        q30_restore unit (.clk(clk), .raw(total[g]), .scale(total_scale), .step(step[g]),
                          .value(restored[g]), .invalid(restore_invalid[g]));
    end endgenerate
    reg [RESTORE-1:0] value_valid;
    reg [15:0] value_row [0:RESTORE-1];
    always @(posedge clk) begin
        value_valid <= reset || clear ? '0 : {value_valid[RESTORE-2:0], total_valid};
        value_row[0] <= total_row;
        for (n = 1; n < RESTORE; n = n + 1) value_row[n] <= value_row[n-1];
    end

    // ----- Collect four rows of each input and write them, one input a cycle -----
    // A last group of fewer than four rows is filled up first, so that groups
    // always end four cycles apart.
    wire row_valid = value_valid[RESTORE-1] && !picking;
    wire [15:0] at = value_row[RESTORE-1];
    wire final_row = at + 16'd1 == row_count;
    reg filling;
    reg [1:0] fill_slot, final_slot;
    reg [13:0] fill_group;
    wire [1:0] slot = filling ? fill_slot : at[1:0];
    wire group_end = (row_valid || filling) && slot == 2'd3;
    reg [INPUTS-1:0] used;
    reg late;
    reg bad;
    reg [95:0] kept [0:INPUTS-1];
    reg [127:0] full [0:INPUTS-1];
    localparam integer TURNS = INPUTS < 4 ? INPUTS : 4;     // a group of four rows takes four cycles
    reg [TURNS-1:0] turn;                          // which input, or merged pair, writes in this cycle
    wire [IB:0] last_turn = (merging ? input_count >> 1 : input_count) - 1'b1;
    integer from;
    reg [3:0] full_mask;
    reg [15:0] full_row;
    reg finishing, failing;
    always @(posedge clk) begin
        if (reset || clear) filling <= 0;
        else if (row_valid && final_row && at[1:0] != 2'd3) filling <= 1;
        else if (group_end) filling <= 0;
        fill_slot <= slot + 2'd1;
        if (row_valid) begin
            final_slot <= at[1:0];
            fill_group <= at[15:2];
        end
        for (i = 0; i < INPUTS; i = i + 1) begin
            used[i] <= i < 32'(input_count) && !(merging && i % 2 != 0);
            if (row_valid && at[1:0] == 2'd0) kept[i][31:0] <= value[i];
            if (row_valid && at[1:0] == 2'd1) kept[i][63:32] <= value[i];
            if (row_valid && at[1:0] == 2'd2) kept[i][95:64] <= value[i];
            if (group_end) full[i] <= {value[i], kept[i]};
        end
        failing <= !reset && !clear && (row_valid && |(invalid & used) || failing_pick);
        turn <= reset || clear || failing ? '0 : group_end ? TURNS'(1) : turn << 1;
        if (group_end) begin
            full_mask <= filling ? 4'hf >> (2'd3 - final_slot) : 4'hf;
            full_row <= {filling ? fill_group : at[15:2], 2'b00};
            finishing <= filling || final_row;
        end
        write_enable <= 0;
        write_mask <= full_mask;
        write_address <= 0;
        write_data <= 0;
        for (i = 0; i < TURNS; i = i + 1) begin
            from = merging && 2 * i < INPUTS ? 2 * i : i;
            if (turn[i] && !(merging && 2 * i >= INPUTS)) begin
                write_enable <= !reset && !failing && !bad && used[from];
                write_address <= first[from] + full_row;
                write_data <= full[from];
                write_second <= several && side_of[from] == 2'd1;
                write_third <= several && side_of[from] == 2'd2;
            end
        end
        write_both <= 0;
        if (pick_done && !failing && !bad) begin
            write_enable <= !reset;
            write_mask <= 4'b0001;
            write_address <= first[0] + 16'(current);
            write_data <= 128'(winner);
            write_second <= 0;
            write_third <= 0;
            write_both <= 1;                       // like argmax, a pick serves both sides
        end
        late <= !reset && !clear && finishing && |(turn & (TURNS'(1) << last_turn));
        if (reset || clear) bad <= 0;
        else if (failing) bad <= 1;
    end

    // ----- Pick: the best two quick scores of each group, then the best exact value -----
    localparam integer PICKS = INPUTS == 6 ? 3 : 2, SW = 24;         // inputs, bits of a quick score
    reg [LIST_LG:0] kept_count [0:PICKS-1];
    wire [LIST_LG:0] current_count = kept_count[32'(current) % PICKS];
    reg next_input;                                // fetch the list of `current`
    generate if (PICK != 0) begin : picks
        localparam integer CAND = SW + PW;
        integer c;
        // Beat `due_row` holds the scores of four positions, one stage before the full dot product.
        // q1: two sorted pairs. q2: compare them. q3: the best two of four. q4: with the group so far.
        // q5: best of all groups so far. q6: does each stay? q7, q8: append.
        reg [7:0] stage;                           // valid
        reg [7:0] opens, closes, ends;             // first beat of a group, last one, last of all
        reg [15:0] last_beat;
        reg [CAND-1:0] high [0:PICKS-1][0:1], low [0:PICKS-1][0:1];
        reg [CAND-1:0] high_q [0:PICKS-1][0:1], low_q [0:PICKS-1][0:1];
        reg [2:0] order [0:PICKS-1];
        reg [CAND-1:0] new0 [0:PICKS-1], new1 [0:PICKS-1], top0 [0:PICKS-1], top1 [0:PICKS-1];
        reg [CAND-1:0] end0 [0:PICKS-1], end1 [0:PICKS-1], stay0 [0:PICKS-1], stay1 [0:PICKS-1];
        reg signed [SW-1:0] peak [0:PICKS-1];
        reg some_group;
        reg [PICKS-1:0] keep0, keep1, second_push;
        reg [PW-1:0] second_row [0:PICKS-1];
        reg [PICKS-1:0] push;
        reg [PW-1:0] push_row [0:PICKS-1];
        function automatic better(input [CAND-1:0] a, b);      // a no worse than b
            better = $signed(a[PW +: SW]) >= $signed(b[PW +: SW]);
        endfunction
        // Scores are compared after two more bits: 4 score >= peak.
        function automatic stays(input [CAND-1:0] a, input signed [SW-1:0] p);
            stays = 26'($signed(a[PW +: SW])) * 26'sd4 >= 26'(p) || $signed(a[PW +: SW]) == p;
        endfunction
        wire [15:0] beat_row = due_row[DELAY-2];
        reg [CAND-1:0] four [0:PICKS-1][0:3];
        always @* for (int u = 0; u < PICKS; u++) for (int v = 0; v < 4; v++)
            four[u][v] = {SW'(sum2[u][v]), beat_row, 2'(v)};
        always @(posedge clk) begin
            last_beat <= 16'(beats - 1'b1);
            stage <= reset || clear ? '0 : {stage[6:0], due_quick[DELAY-2]};
            opens <= {opens[6:0], beat_row[3:0] == 4'd0};
            closes <= {closes[6:0], beat_row[3:0] == 4'd15};
            ends <= {ends[6:0], beat_row == last_beat};
            for (c = 0; c < PICKS; c = c + 1) begin
                for (n = 0; n < 2; n = n + 1) begin                              // q1
                    high[c][n] <= better(four[c][2*n], four[c][2*n+1]) ? four[c][2*n] : four[c][2*n+1];
                    low[c][n] <= better(four[c][2*n], four[c][2*n+1]) ? four[c][2*n+1] : four[c][2*n];
                    high_q[c][n] <= high[c][n];                                  // q2
                    low_q[c][n] <= low[c][n];
                end
                order[c] <= {better(high[c][0], low[c][1]), better(low[c][0], high[c][1]), better(high[c][0], high[c][1])};
                new0[c] <= order[c][0] ? high_q[c][0] : high_q[c][1];            // q3
                new1[c] <= order[c][0] ? (order[c][1] ? low_q[c][0] : high_q[c][1])
                                       : (order[c][2] ? high_q[c][0] : low_q[c][1]);
                if (stage[2]) begin                                              // q4
                    if (opens[2]) begin
                        top0[c] <= new0[c];
                        top1[c] <= new1[c];
                    end else begin
                        top0[c] <= better(top0[c], new0[c]) ? top0[c] : new0[c];
                        top1[c] <= better(top0[c], new0[c]) ? (better(top1[c], new0[c]) ? top1[c] : new0[c])
                                                            : (better(top0[c], new1[c]) ? top0[c] : new1[c]);
                    end
                end
                if (stage[3] && closes[3]) begin                                 // q5
                    if (!some_group || $signed(top0[c][PW +: SW]) > peak[c]) peak[c] <= top0[c][PW +: SW];
                    end0[c] <= top0[c];
                    end1[c] <= top1[c];
                end
                keep0[c] <= stage[4] && closes[4] && stays(end0[c], peak[c]);    // q6
                keep1[c] <= stage[4] && closes[4] && stays(end1[c], peak[c]);
                stay0[c] <= end0[c];
                stay1[c] <= end1[c];
                push[c] <= keep0[c] || second_push[c];                           // q7: the first, q8: the second
                push_row[c] <= keep0[c] ? stay0[c][PW-1:0] : second_row[c];
                second_push[c] <= !reset && !clear && keep1[c];
                if (keep1[c]) second_row[c] <= stay1[c][PW-1:0];
            end
            if (reset || clear || start_q) some_group <= 0;
            else if (stage[3] && closes[3]) some_group <= 1;
        end
        // The first of a group is always at least the second, so it stays whenever the second does.

        // Lists, one an input.
        reg list_done;
        reg [2:0] list_end;
        reg [LIST_LG-1:0] ask_at;
        reg [LIST_LG:0] ask_left;
        reg [6:0] inflight;                        // rows asked for and not yet used
        reg [1:0] ask_seen;
        reg [PW-1:0] list_q [0:PICKS-1], list_out;
        for (g = 0; g < PICKS; g = g + 1) begin : list
            (* ram_style = "block" *) reg [PW-1:0] memory [0:(1<<LIST_LG)-1];
            always @(posedge clk) begin
                if (push[g]) memory[kept_count[g][LIST_LG-1:0]] <= push_row[g];
                list_q[g] <= memory[ask_at];
                if (reset || clear || start_q) kept_count[g] <= 0;
                else if (push[g]) kept_count[g] <= kept_count[g] + 1'b1;
            end
        end
        wire ask = exact && ask_left != 0 && inflight < 7'd56;
        wire used_row = go && exact && !header_next;
        // The best value of the current list, by its place there.
        reg signed [31:0] best;
        reg [LIST_LG-1:0] best_at;
        reg have, finished;
        reg [3:0] look;
        wire pick_valid = value_valid[RESTORE-1] && picking;
        wire signed [31:0] candidate = value[32'(current) % PICKS];
        assign failing_pick = pick_valid && invalid[32'(current) % PICKS];
        always @(posedge clk) begin
            list_out <= list_q[32'(current) % PICKS];
            ask_seen <= reset || clear ? '0 : {ask_seen[0], ask};
            // The last group's second candidate is in the list three cycles after q6.
            list_end <= reset || clear ? '0 : {list_end[1:0], stage[7] && ends[7]};
            list_done <= list_end[2];
            if (next_input) begin
                ask_at <= 0;
                ask_left <= current_count;
                have <= 0;
            end else if (ask) begin
                ask_at <= ask_at + 1'b1;
                ask_left <= ask_left - 1'b1;
            end else if (finished) ask_at <= best_at;
            inflight <= reset || clear || next_input ? '0 : inflight + 7'(ask) - 7'(used_row);
            if (pick_valid) begin
                have <= 1;
                if (!have || candidate > best) begin
                    best <= candidate;
                    best_at <= at[LIST_LG-1:0];
                end
            end
            finished <= !reset && !clear && pick_valid && (LIST_LG+1)'(at) + 1'b1 == current_count;
            look <= reset || clear ? '0 : {look[2:0], finished};
            pick_done <= look[2];                  // address, memory, register: list_out is the winner
        end
        assign ask_valid = ask_seen[1];
        assign ask_row = list_out;
        assign winner = list_out;
        assign listed = list_done;
    end else begin : no_picks
        assign ask_valid = 1'b0;
        assign ask_row = '0;
        assign winner = '0;
        assign listed = 1'b0;
        assign failing_pick = 1'b0;
        always @(posedge clk) begin
            pick_done <= 0;
            for (n = 0; n < PICKS; n = n + 1) kept_count[n] <= 0;
        end
    end endgenerate

    // ----- Control -----
    reg [5:0] settle;
    reg port_error, all_quiet;
    reg [15:0] quick_base;
    always @(posedge clk) begin
        port_error <= |slice_error;
        all_quiet <= &slice_quiet;
        done <= 0;
        fetch <= 0;
        clear <= 0;
        sizing <= {sizing[2:0], state == IDLE && start_q};
        // Sizes, in small steps: beats = rows * row_beats + groups.
        group_count <= 16'((17'(row_count) + 17'(GROUP - 1)) >> GB);
        if (sizing[0]) beats <= picking ? 32'(row_count) << 4 : row_count * row_beats;
        if (sizing[1] && !picking) beats <= beats + 32'(group_count);
        if (sizing[1]) exact_base <= base + 29'({row_count, 4'd0});
        next_input <= 0;
        pick_over <= !reset && !clear && pick_done && !failing && !bad && current + 1'b1 == input_count;
        if (sizing[2]) begin
            fetch <= 1;
            beats_left <= beats;
        end
        if (reset) begin
            state <= IDLE;
            error <= 0;
            streaming <= 0;
            sizing <= 0;
            settle <= 0;
            quick <= 0;
            exact <= 0;
            picking <= 0;
        end else case (state)
            IDLE: if (start_q) begin
                error <= 0;
                if (rows_q == 0 || columns_q == 0 || inputs_q == 0) done <= 1;
                else begin
                    row_count <= rows_q;
                    // A pick's rows fill a beat, and its columns field holds the address of the quick inputs.
                    stride <= pick_q ? 16'(BEAT_WORDS) : (columns_q + 16'd3) >> 2;
                    row_beats <= pick_q ? 16'd1 : 16'((17'(columns_q) + 17'(32*PORTS - 1)) >> (PB + 5));
                    quick_base <= columns_q;
                    picking <= pick_q;
                    quick <= pick_q;
                    exact <= 0;
                    current <= 0;
                    load_quick <= 0;
                    input_count <= inputs_q[IB:0];
                    half <= twin_q ? inputs_q[IB:0] >> 1 : (IB+1)'(INPUTS);
                    all_second <= second_q;
                    all_third <= CHANNELS > 1 && third_q;
                    several <= twin_q || (CHANNELS > 1 && triple_q);
                    paired <= CHANNELS > 1 && (twin_q ? inputs_q == 8'd4 : triple_q && inputs_q == 8'd6);
                    share <= twin_q ? inputs_q[IB:0] >> 1 : triple_q ? (inputs_q == 8'd6 ? (IB+1)'(2) : (IB+1)'(1)) : inputs_q[IB:0];
                    for (i = 0; i < INPUTS; i = i + 1) begin
                        side_of[i] <= second_q ? 2'd1 : third_q ? 2'd2 : 2'd0;
                        place[i] <= (IB+1)'(i);
                        if (twin_q && i >= 32'(inputs_q >> 1)) begin
                            side_of[i] <= 2'd1;
                            place[i] <= (IB+1)'(i - 32'(inputs_q >> 1));
                        end
                        if (triple_q && CHANNELS > 1) begin
                            side_of[i] <= inputs_q == 8'd6 ? 2'(i / 2) : 2'(i % 3);
                            place[i] <= inputs_q == 8'd6 ? (IB+1)'(i % 2) : (IB+1)'(i / 3);
                        end
                    end
                    merging <= merge_q;
                    act_base <= activation_q;
                    step_addr <= step_q;
                    base <= address_q;
                    first[0] <= output_q;
                    state <= SIZE;
                end
            end
            SIZE: begin
                load_base <= act_base;
                load_word <= 0;
                load_input <= 0;
                header_next <= !picking;
                row_beat <= 0;
                group_row <= 0;
                row <= 0;
                state <= STEP;
            end
            STEP: state <= LOAD;
            LOAD: begin
                load_word <= load_word + 16'(READ_WORDS);
                if (load_row_end) begin
                    load_word <= 0;
                    load_base <= CHANNELS == 1 && load_input + 1'b1 == half ? (load_quick ? quick_base : act_base)
                                                           : load_base + (load_quick ? 16'(2 * PORTS) : stride);
                    load_input <= load_input + 1'b1;
                    if (load_input + 1'b1 == (CHANNELS > 1 ? share : input_count)) begin
                        settle <= 0;
                        if (picking && !load_quick) begin
                            load_quick <= 1;
                            load_input <= 0;
                            load_base <= quick_base;
                        end else state <= STREAM;
                    end
                end
            end
            STREAM: begin
                // The last activation words are SEEN + 1 cycles behind the last address, and the
                // slices store them a cycle later than they take control words.
                if (settle != 6'(SEEN + 3)) settle <= settle + 1'b1;
                else if (beats_left != 0 && !(go && beats_left == 1)) streaming <= 1;
                if (go) begin
                    beats_left <= beats_left - 1'b1;
                    if (beats_left == 1) streaming <= 0;
                    if (header_next) header_next <= 0;
                    else if (row_end) begin
                        row_beat <= 0;
                        row <= row + 1'b1;
                        group_row <= group_row + 1'b1;
                        if (group_row == GB'(GROUP - 1)) header_next <= !quick;
                        if (exact) begin           // a scale beat before every row
                            header_next <= 1;
                            group_row <= 0;
                        end
                    end else row_beat <= row_beat + 1'b1;
                end
                if (failing || port_error) begin
                    streaming <= 0;
                    settle <= 0;
                    quick <= 0;
                    exact <= 0;
                    state <= FLUSH;
                end else if (listed || pick_done && current + 1'b1 != input_count) begin
                    // Fetch the candidates of the first or the next input.
                    quick <= 0;
                    exact <= 0;
                    if (!listed) current <= current + 1'b1;
                    next_input <= 1;
                end else if (next_input) begin
                    exact <= 1;
                    header_next <= 1;
                    row <= 0;
                    group_row <= 0;
                    beats_left <= {31'(current_count), 1'b0};
                end else if (pick_over) begin      // its last word is in the scratch memory
                    exact <= 0;
                    picking <= 0;
                    state <= IDLE;
                    done <= 1;
                end else if (late) begin
                    state <= IDLE;
                    done <= 1;
                end
            end
            // Issue nothing more, drop what is on its way, then start clean. The wait is longer
            // than the way from a beat to its last write, so none follows `done`.
            FLUSH: begin
                if (settle != 6'd63) settle <= settle + 1'b1;
                else if (all_quiet && !clear) begin
                    clear <= 1;
                    picking <= 0;
                    state <= IDLE;
                    done <= 1;
                    error <= 1;
                end
            end
            default: state <= IDLE;
        endcase
        for (i = 1; i < INPUTS; i = i + 1)
            if (sizing[0]) first[i] <= first[0] + 16'(place[i] * row_count);
    end
endmodule

// One memory port's share of the engine: 32 weight bytes a cycle against 32 bytes
// of each input. `sum` is valid SLICE_LATENCY cycles after `control`.
module wide_slice #(
    parameter integer INDEX = 0,
    parameter integer PORTS = 32,
    parameter integer INPUTS = 2,
    parameter integer CHANNELS = 1,
    parameter integer BEAT_BITS = 2,
    parameter integer READ_WORDS = 4,
    parameter integer FIFO_BEATS = 128,
    parameter integer PICK = 0,
    parameter integer POSITION_BITS = 18
) (
    input wire clk, reset, clear, fetch, stop,     // all registered again here
    input wire [28:0] base,
    input wire [31:0] beats,
    input wire [28:0] exact_base,
    input wire [POSITION_BITS:0] asking,           // fetch the two beats of this position
    output reg arrived, error, quiet,
    input wire [3 + BEAT_BITS + $clog2(PORTS) + 3 - 1:0] control,
    input wire [1 + 1 + INPUTS + BEAT_BITS + $clog2(PORTS) + 1 + 32*READ_WORDS*CHANNELS - 1:0] loading,
    output reg [21*INPUTS-1:0] sum,
    output reg [31:0] scale,
    output reg [28:0] araddr,
    output reg [3:0] arlen,
    output reg arvalid,
    input wire arready,
    input wire [255:0] rdata,
    input wire rerror, rlast, rvalid
);
    localparam integer PB = $clog2(PORTS), FB = $clog2(FIFO_BEATS);
    localparam integer QUADS = 8, PAIRS = INPUTS / 2;
    integer i, n;

    // ----- Fetch: bursts to 512-byte boundaries, while the FIFO has room for them -----
    reg reset_q, fetch_q, stop_q, clear_q;
    reg [28:0] next;
    reg [31:0] left;
    reg [FB:0] promised;                           // beats asked for and not yet used
    reg [5:0] open;                                // bursts on their way
    reg [4:0] burst;                               // length of the next burst
    reg planned;
    wire take = rvalid;
    wire [4:0] to_edge = 5'd16 - {1'b0, next[3:0]};
    // The sizes stand still from the cycle before `fetch`; a copy in every slice shortens their way.
    (* keep = "true" *) reg [28:0] base_q, exact_base_q;
    (* keep = "true" *) reg [31:0] beats_q;
    always @(posedge clk) begin
        base_q <= base;
        beats_q <= beats;
        exact_base_q <= exact_base;
    end
    // At most one address every other cycle, so the port's ready steers nothing else.
    wire issue = planned && !stop_q && !clear_q && !arvalid && open != 6'd63 &&
                 promised <= (FB+1)'(FIFO_BEATS - 16);
    wire pop;
    // Positions asked for wait here; the engine never has more than 56 under way.
    wire asked;
    wire [28:0] asked_beat;
    reg listed;                                    // the planned burst is a position's
    wire plan_asked = PICK != 0 && !fetch_q && !issue && !planned && left == 0 && asked;
    generate if (PICK != 0) begin : ask
        (* ram_style = "distributed" *) reg [POSITION_BITS-1:0] waiting [0:63];
        reg [5:0] ask_head, ask_tail;
        reg [POSITION_BITS:0] asking_q;
        reg [28:0] beat;
        reg ready;
        assign asked = ready;
        assign asked_beat = beat;
        always @(posedge clk) begin
            asking_q <= asking;
            if (asking_q[POSITION_BITS]) waiting[ask_tail] <= asking_q[POSITION_BITS-1:0];
            if (!ready || plan_asked) beat <= exact_base_q + 29'({waiting[ask_head], 1'b0});
            if (reset_q || clear_q) begin
                ask_head <= 0;
                ask_tail <= 0;
                ready <= 0;
            end else begin
                ask_tail <= ask_tail + 6'(asking_q[POSITION_BITS]);
                if (!ready || plan_asked) begin
                    ready <= ask_head != ask_tail;
                    ask_head <= ask_head + 6'(ask_head != ask_tail);
                end
            end
        end
    end else begin : no_ask
        assign asked = 1'b0;
        assign asked_beat = '0;
    end endgenerate
    always @(posedge clk) begin
        reset_q <= reset;
        fetch_q <= fetch;
        stop_q <= stop;
        clear_q <= clear;
        if (reset_q || clear_q) begin
            planned <= 0;
            left <= 0;
            promised <= 0;
        end else begin
            if (fetch_q) begin
                next <= base_q;
                left <= beats_q;
                planned <= 0;
            end else if (issue) begin
                next <= next + 29'(burst);
                if (!listed) left <= left - 32'(burst);
                planned <= 0;
            end else if (!planned && left != 0) begin
                burst <= left < 32'(to_edge) ? left[4:0] : to_edge;
                planned <= 1;
                listed <= 0;
            end else if (plan_asked) begin
                next <= asked_beat;
                burst <= 5'd2;
                planned <= 1;
                listed <= 1;
            end
            promised <= promised + (issue ? (FB+1)'(burst) : '0) - (FB+1)'(pop);
        end
        if (reset_q) begin
            arvalid <= 0;
            open <= 0;
        end else begin
            if (issue) begin
                arvalid <= 1;
                araddr <= next;
                arlen <= 4'(burst - 5'd1);
            end else if (arready) arvalid <= 0;
            open <= open + 6'(issue) - 6'(take && rlast);
        end
        quiet <= open == 0 && !arvalid && !take;
    end

    // ----- FIFO, read through the memory's output register -----
    // In quarters, each with its own write enable; one register more on the way from the port.
    reg [FB-1:0] head, tail;
    // The slice can be a die away from its port: these are registers, not a shift register in one place.
    (* shreg_extract = "no" *) reg [255:0] port_data, near_data;
    reg [255:0] in_data, weights;
    wire [255:0] fifo_q;
    reg port_valid, near_valid, in_valid;
    (* keep = "true" *) reg [3:0] in_write;
    genvar fq;
    generate for (fq = 0; fq < 4; fq = fq + 1) begin : quarter
        (* ram_style = "block" *) reg [63:0] fifo [0:FIFO_BEATS-1];
        reg [63:0] q;
        always @(posedge clk) begin
            if (in_write[fq]) fifo[tail] <= in_data[64*fq +: 64];
            q <= fifo[head];
        end
        assign fifo_q[64*fq +: 64] = q;
    end endgenerate
    always @(posedge clk) begin
        port_data <= rdata;
        port_valid <= take && !reset_q && !stop_q;
        near_data <= port_data;
        near_valid <= port_valid && !reset_q && !stop_q;
        in_data <= near_data;
        in_valid <= near_valid && !reset_q && !stop_q;
        in_write <= {4{near_valid && !reset_q && !stop_q}};
        weights <= fifo_q;
        arrived <= in_valid && !reset_q;
        // Held until the flush: weights may arrive while activations still load.
        error <= !reset_q && !clear_q && (error || (take && rerror));
        if (reset_q || clear_q) begin
            head <= 0;
            tail <= 0;
        end else begin
            tail <= tail + FB'(in_valid);
            head <= head + FB'(pop);
        end
    end

    // ----- Control: s0 pops, s1 fifo_q, s2 weights -----
    reg s0_valid, s0_header, s0_last, s1_valid, s1_header, s1_last, s2_header, s2_last;
    reg [BEAT_BITS-1:0] s0_beat;
    reg [PB+2:0] s0_row, s1_row, s2_row;
    assign pop = s0_valid;
    always @(posedge clk) begin
        {s0_valid, s0_header, s0_last, s0_beat, s0_row} <= control;
        if (reset_q) s0_valid <= 0;
        s1_valid <= s0_valid;
        s1_header <= s0_valid && s0_header;
        s1_last <= s0_valid && !s0_header && s0_last;
        s1_row <= s0_row;
        s2_header <= s1_header;
        s2_last <= s1_last;
        s2_row <= s1_row;
    end

    // ----- Row scales: this slice keeps eight of the group's -----
    // s3 selects; the rest of the pipeline only delays it to match the sums.
    reg [255:0] scales;
    reg [31:0] scale_pipe [0:9];
    always @(posedge clk) begin
        if (s2_header) scales <= weights;
        scale_pipe[0] <= s2_last && s2_row[PB+2:3] == PB'(INDEX) ? scales[32*s2_row[2:0] +: 32] : 32'd0;
        for (n = 1; n < 10; n = n + 1) scale_pipe[n] <= scale_pipe[n-1];
        scale <= scale_pipe[9];
    end

    // ----- Activation bytes of every input -----
    wire load_paired, load_half, load_spread;      // paired: inputs 2k and 2k + 1 are on channel k, else input k
    wire [INPUTS-1:0] load_inputs;
    wire [BEAT_BITS-1:0] load_beat;
    wire [PB-1:0] load_slice;
    wire [32*READ_WORDS*CHANNELS-1:0] load_words;
    reg [$bits(loading)-1:0] loading_q;
    always @(posedge clk) loading_q <= loading;
    assign {load_spread, load_paired, load_inputs, load_beat, load_slice, load_half, load_words} = loading_q;
    // The quick inputs of a pick are a quarter of a beat, the same in every quarter.
    wire load_here = (load_spread ? load_slice[PB-3:0] == (PB-2)'(INDEX) : load_slice == PB'(INDEX));
    // Decoded and registered once more before the memories.
    reg [INPUTS-1:0] store;
    reg store_half;
    reg [BEAT_BITS-1:0] store_beat;
    reg [32*READ_WORDS*CHANNELS-1:0] store_words;
    reg store_paired;
    always @(posedge clk) begin
        for (n = 0; n < INPUTS; n = n + 1) store[n] <= load_here && load_inputs[n];
        store_half <= load_half;
        store_beat <= load_beat;
        store_words <= load_words;
        store_paired <= load_paired;
    end
    wire [255:0] active [0:INPUTS-1];
    genvar g, h, k;
    generate for (g = 0; g < INPUTS; g = g + 1) begin : vector
        reg [255:0] picked, held;
        localparam integer ALONE = CHANNELS == 1 ? 0 : g < 3 ? g : 2, IN_PAIR = CHANNELS == 1 ? 0 : g / 2;
        wire [32*READ_WORDS-1:0] mine = store_paired ? store_words[32*READ_WORDS*IN_PAIR +: 32*READ_WORDS]
                                                     : store_words[32*READ_WORDS*ALONE +: 32*READ_WORDS];
        for (h = 0; h < 2; h = h + 1) begin : half
            (* ram_style = "distributed" *) reg [127:0] memory [0:(1<<BEAT_BITS)-1];
            wire [127:0] data = READ_WORDS == 8 ? mine[(READ_WORDS == 8 ? 128*h : 0) +: 128] : mine[127:0];
            always @(posedge clk) begin
                if (store[g] && (READ_WORDS == 8 || store_half == h))
                    memory[store_beat] <= data;
                picked[128*h +: 128] <= memory[s0_beat];
            end
        end
        always @(posedge clk) held <= picked;
        assign active[g] = held;                   // s2, with weights
    end endgenerate

    // ----- Products: four lanes in a DSP cascade, two inputs in each -----
    // w * (a1 * 2^18 + a0). Lane k of a quad runs k cycles behind lane 0.
    wire [36*QUADS*PAIRS-1:0] quad_sums;           // {input 1, input 0}, 18 bits each
    generate for (g = 0; g < PAIRS; g = g + 1) begin : pair
        for (h = 0; h < QUADS; h = h + 1) begin : quad
            wire signed [47:0] chain [0:4];
            assign chain[0] = 48'sd0;
            for (k = 0; k < 4; k = k + 1) begin : lane
                // The first weight register stays in fabric, halfway between the
                // FIFO's block RAM and the DSP.
                (* keep = "true" *) reg signed [7:0] w_first;
                reg signed [7:0] w_pipe [0:k], low_pipe [0:k], high_pipe [0:k];     // w_pipe[0] is unused
                wire signed [7:0] w_last = k == 0 ? w_first : w_pipe[k];
                reg signed [7:0] w_q;
                reg signed [26:0] both;
                (* use_dsp = "yes" *) reg signed [34:0] product;
                (* use_dsp = "yes" *) reg signed [47:0] running;
                integer d;
                always @(posedge clk) begin
                    w_first <= weights[8*(4*h + k) +: 8];                        // s3
                    low_pipe[0] <= active[2*g][8*(4*h + k) +: 8];
                    high_pipe[0] <= active[2*g+1][8*(4*h + k) +: 8];
                    for (d = 1; d <= k; d = d + 1) begin
                        w_pipe[d] <= d == 1 ? w_first : w_pipe[d-1];
                        low_pipe[d] <= low_pipe[d-1];
                        high_pipe[d] <= high_pipe[d-1];
                    end
                    w_q <= w_last;                                               // s4 + k
                    both <= $signed({high_pipe[k][7], high_pipe[k], 18'd0}) + 27'(low_pipe[k]);
                    product <= both * w_q;                                       // s5 + k
                    running <= chain[k] + 48'(product);                          // s6 + k
                end
                assign chain[k+1] = running;
            end
            // The upper field is one short when the lower one is negative.
            reg signed [17:0] first, second;
            always @(posedge clk) begin                                          // s10
                first <= chain[4][17:0];
                second <= chain[4][35:18] + 18'(chain[4][17]);
            end
            assign quad_sums[36*(g*QUADS + h) +: 36] = {second, first};
        end
    end endgenerate

    // ----- Eight quads: pairs, fours, all -----
    reg signed [18:0] two [0:INPUTS-1][0:3];
    reg signed [19:0] four [0:INPUTS-1][0:1];
    always @(posedge clk)
        for (i = 0; i < INPUTS; i = i + 1) begin
            for (n = 0; n < 4; n = n + 1)                                        // s11
                two[i][n] <= 19'($signed(quad_sums[36*((i/2)*QUADS + 2*n) + 18*(i%2) +: 18])) +
                             19'($signed(quad_sums[36*((i/2)*QUADS + 2*n + 1) + 18*(i%2) +: 18]));
            for (n = 0; n < 2; n = n + 1)                                        // s12
                four[i][n] <= 20'(two[i][2*n]) + 20'(two[i][2*n+1]);
            sum[21*i +: 21] <= 21'(four[i][0]) + 21'(four[i][1]);                // s13
        end
endmodule

// Joins N streams of tokens: one token leaves for each that has arrived on every
// input. Up to 255 may wait on an input.
module token_join #(parameter integer N = 4) (
    input wire clk, reset,
    input wire [N-1:0] in,
    output reg out
);
    reg [N-1:0] in_q, some, more;                  // at least one / two waiting
    reg [7:0] level [0:N-1];
    wire go = &some;
    integer i;
    always @(posedge clk) begin
        in_q <= reset ? '0 : in;
        out <= go && !reset;
        for (i = 0; i < N; i = i + 1)
            if (reset) begin
                level[i] <= 0;
                some[i] <= 0;
                more[i] <= 0;
            end else begin
                level[i] <= level[i] + 8'(in_q[i]) - 8'(go);
                some[i] <= in_q[i] || (go ? more[i] : some[i]);
                more[i] <= go ? level[i] > 2 || (in_q[i] && level[i] > 1)
                              : level[i] > 1 || (in_q[i] && level[i] != 0);
            end
    end
endmodule

// round(raw * scale * step / 2^30), ties away from zero: stream_gemv's drain as a
// unit of its own, eight cycles, one result a cycle.
module q30_restore (
    input wire clk,
    input wire signed [31:0] raw,
    input wire [31:0] scale,
    input wire [31:0] step,                        // constant while results are due
    output reg [31:0] value,
    output reg invalid
);
    reg signed [31:0] raw_q;
    reg [31:0] scale_q;
    reg signed [63:0] product, product_q;
    reg [31:0] step_q;
    reg signed [80:0] low, low_q;                  // product * step[15:0]
    reg signed [79:0] high, high_q;                // product * step[30:16]
    reg signed [94:0] whole;
    reg [64:0] rounded;
    reg negative;
    reg [5:0] bad;
    // |whole| + half in one addition: -x is ~x + 1.
    wire [94:0] half = (whole[94] ? ~whole : whole) + (whole[94] ? 95'd536870913 : 95'd536870912);
    wire out_of_range = rounded[64:32] != 0 || (rounded[31] && (!negative || rounded[30:0] != 0));
    always @(posedge clk) begin
        raw_q <= raw;                                                            // 1
        scale_q <= scale;
        product <= raw_q * $signed({33'd0, scale_q[30:0]});                      // 2
        product_q <= product;                                                    // 3
        step_q <= step;
        low <= product_q * $signed({1'b0, step_q[15:0]});                        // 4
        high <= product_q * $signed({1'b0, step_q[30:16]});
        low_q <= low;                                                            // 5
        high_q <= high;
        whole <= 95'(low_q) + (95'(high_q) <<< 16);                              // 6
        negative <= whole[94];                                                   // 7
        rounded <= half[94:30];
        value <= negative ? -rounded[31:0] : rounded[31:0];                      // 8
        bad <= {bad[4:0], scale_q[31]};                                          // 2 to 7
        invalid <= bad[5] || step_q[31] || step_q == 0 || out_of_range;
    end
endmodule
