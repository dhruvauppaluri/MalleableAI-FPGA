`timescale 1ns/1ps

// Attention over an 8-bit key and value cache (ADR-0019). compiler/kv8.py defines
// every result; this unit matches it bit for bit.
//
//   pack     Q16 words of the scratch to signed bytes, round(x / 2^shift) limited to
//            127, LANES words a cycle. Shifts are bytes in the scratch, one a channel.
//   attend   one or two queries over each of 1 + more_heads heads. The stream brings HEAD_DIM bytes a
//            beat, for every head the keys of every position and then the values. Both queries
//            take a beat every cycle.
//
// An attend scans the query for its size, aligns it to 16 bits, takes the keys
// (scores and their maximum), takes the values (weights from the stored scores, and
// one accumulator a channel), divides once and writes LANES words a cycle.
// Nothing after an accepted beat can stall, so every pipeline has a fixed length.
//
// With more_heads the next heads follow in the same attend (ADR-0025), and three parts work at
// once: `prep` scans and aligns the queries of a head ahead, `state` takes beats, and `back`
// divides and writes the head before.
//
// Scratch timing is that of v2_scaled_ops: an address leaves here registered, and its
// data is registered here READ_LATENCY cycles after the cycle that issued it.
module kv8_unit #(
    parameter integer HEAD_DIM = 128,
    parameter integer LANES = 16,
    parameter integer POSITIONS = 4096,
    parameter integer SCRATCH_LATENCY = 1
) (
    input wire clk, reset,
    input wire pack_start, attend_start,
    // pack: source words, packed output, first shift, words.
    // attend: first query, output, key shifts, positions, and how far behind the key
    // shifts the value shifts lie.
    input wire [15:0] source, destination, shifts, count, value_offset,
    input wire pair,                               // attend: two queries
    input wire [3:0] more_heads,                   // attend: heads after the first; queries, results and shifts lie behind each other
    input wire [1:0] skip_tail,                    // attend: take the beats of the last position (0) or the one before it (1) but leave them out
    input wire cancel,
    output wire done, error,
    output wire stalled,

    input wire beat_valid,
    output wire beat_ready,
    input wire [8*HEAD_DIM-1:0] beat,

    output reg [16*LANES-1:0] read_a_lanes, read_b_lanes, read_c_lanes,
    input wire [32*LANES-1:0] data_a_in, data_b_in, data_c_in,
    output reg write_enable,
    output reg [15:0] write_address,
    output reg [32*LANES-1:0] write_data_lanes,
    output reg [LANES-1:0] write_mask
);
    localparam integer READ_LATENCY = 2 + SCRATCH_LATENCY;
    localparam integer ROWS = HEAD_DIM / LANES;
    localparam integer SHIFT_WORDS = LANES / 4;
    localparam integer PB = $clog2(POSITIONS);
    // round(2^20 / sqrt(HEAD_DIM))
    localparam [19:0] FACTOR = HEAD_DIM == 16 ? 20'd262144 : HEAD_DIM == 32 ? 20'd185364 :
                               HEAD_DIM == 64 ? 20'd131072 : HEAD_DIM == 128 ? 20'd92682 : 20'd65536;
    initial if (HEAD_DIM < 16 || HEAD_DIM > 256 || (HEAD_DIM & (HEAD_DIM-1)) != 0 || HEAD_DIM % LANES != 0 ||
                LANES % 4 != 0 || SCRATCH_LATENCY > 3)
        $fatal(1, "kv8_unit: unsupported shape");
    // exp(-i / 256) = COARSE[i >> 6] * FINE[i & 63], 16 fractional bits; entry 0 comes first.
    localparam [64*17-1:0] COARSE = {
        17'd65536, 17'd51039, 17'd39750, 17'd30957, 17'd24109, 17'd18776, 17'd14623, 17'd11388,
        17'd8869, 17'd6907, 17'd5380, 17'd4190, 17'd3263, 17'd2541, 17'd1979, 17'd1541,
        17'd1200, 17'd935, 17'd728, 17'd567, 17'd442, 17'd344, 17'd268, 17'd209,
        17'd162, 17'd127, 17'd99, 17'd77, 17'd60, 17'd47, 17'd36, 17'd28,
        17'd22, 17'd17, 17'd13, 17'd10, 17'd8, 17'd6, 17'd5, 17'd4,
        17'd3, 17'd2, 17'd2, 17'd1, 17'd1, 17'd1, 17'd1, 17'd1,
        17'd0, 17'd0, 17'd0, 17'd0, 17'd0, 17'd0, 17'd0, 17'd0,
        17'd0, 17'd0, 17'd0, 17'd0, 17'd0, 17'd0, 17'd0, 17'd0};
    localparam [64*17-1:0] FINE = {
        17'd65536, 17'd65280, 17'd65026, 17'd64772, 17'd64520, 17'd64268, 17'd64018, 17'd63768,
        17'd63520, 17'd63272, 17'd63025, 17'd62780, 17'd62535, 17'd62291, 17'd62048, 17'd61806,
        17'd61565, 17'd61325, 17'd61086, 17'd60848, 17'd60611, 17'd60375, 17'd60139, 17'd59905,
        17'd59671, 17'd59439, 17'd59207, 17'd58976, 17'd58746, 17'd58517, 17'd58289, 17'd58062,
        17'd57835, 17'd57610, 17'd57385, 17'd57162, 17'd56939, 17'd56717, 17'd56496, 17'd56275,
        17'd56056, 17'd55837, 17'd55620, 17'd55403, 17'd55187, 17'd54972, 17'd54757, 17'd54544,
        17'd54331, 17'd54119, 17'd53908, 17'd53698, 17'd53489, 17'd53280, 17'd53073, 17'd52866,
        17'd52660, 17'd52454, 17'd52250, 17'd52046, 17'd51843, 17'd51641, 17'd51440, 17'd51239};

    // Cycles from the last issue or beat of a phase until its results are settled.
    localparam integer PACK_WAIT = READ_LATENCY + 5;
    localparam integer SCAN_WAIT = READ_LATENCY + 6;
    localparam integer ALIGN_WAIT = READ_LATENCY + 4;
    localparam integer KEY_WAIT = 11;
    localparam integer VALUE_WAIT = 19;
    // The shifts of a written row are read with it; behind a slower scratch the row waits for them.
    localparam integer ROW_DELAY = READ_LATENCY > 4 ? READ_LATENCY - 4 : 0;
    localparam integer WRITE_WAIT = 9 + ROW_DELAY;
    // A value beat reaches the sums 17 cycles after it is taken. With at most this many rows left
    // to write, the next head's values may come: the sums of those rows are read before.
    localparam integer ROWS_AHEAD = 14 - ROW_DELAY;

    localparam [2:0] IDLE = 0, PACK = 1, PACK_DRAIN = 2, KEY_HOLD = 3, KEYS = 4, KEY_DRAIN = 5, VALUES = 6, FINISH = 7;
    localparam [2:0] P_IDLE = 0, P_SCAN_HOLD = 1, P_SCAN = 2, P_SCAN_WAIT = 3, P_ALIGN_HOLD = 4, P_ALIGN = 5, P_ALIGN_WAIT = 6;
    localparam [1:0] B_IDLE = 0, B_DIVIDE = 1, B_PORT = 2, B_WRITE = 3;
    reg [2:0] state, prep;
    reg [1:0] back;
    reg [15:0] src, dst, table_base, value_base, length, index;
    reg [15:0] prep_src, prep_table, prep_index;
    reg [15:0] tail_dst, tail_values, write_dst, write_values, write_index;
    reg two;
    reg [1:0] skip;
    reg [15:0] last_index, before_last;            // of a stream
    reg [3:0] heads_left, prep_left;               // after the one in hand
    reg aligned_ready;                             // the aligned queries wait for their keys
    reg aligned_used;                              // the aligned queries may not change
    reg tail_on, tail_last, write_last_head;       // a head's sums are settling; it is the last head
    reg closing;                                   // the last head's rows are on their way
    reg [4:0] wait_count, prep_wait, tail_wait, close_wait;
    reg done_q, error_q;
    assign done = done_q;
    assign error = error_q;

    wire [15:0] step = 16'(two ? 2 * HEAD_DIM : HEAD_DIM);      // from one head's queries to the next's
    wire prep_row_last = prep_index == 16'(ROWS - 1);
    wire [15:0] write_rows = 16'(two ? 2 * ROWS : ROWS);
    wire write_last = write_index == write_rows - 1'b1;
    wire beat_last = index == last_index;
    assign beat_ready = state == KEYS || state == VALUES;
    assign stalled = beat_ready && !beat_valid;
    wire take = beat_ready && beat_valid;
    wire use_beat = take && !(skip[0] && beat_last) && !(skip[1] && index == before_last);
    reg [4:0] divide_step;
    // Prep and the writer share the shift port. The writer goes first, after the rows prep is reading.
    wire port_open = back != B_PORT && back != B_WRITE;
    wire sums_free = !tail_on && (back == B_IDLE || (back == B_WRITE && write_index + 16'(ROWS_AHEAD) >= write_rows));

    always @(posedge clk) begin
        done_q <= 0;
        error_q <= 0;
        wait_count <= wait_count - 1'b1;
        prep_wait <= prep_wait - 1'b1;
        tail_wait <= tail_wait == 0 ? 5'd0 : tail_wait - 1'b1;
        close_wait <= close_wait - 1'b1;
        divide_step <= divide_step + 1'b1;
        if (reset || (cancel && state != IDLE)) begin
            state <= IDLE;
            prep <= P_IDLE;
            back <= B_IDLE;
            aligned_ready <= 0;
            aligned_used <= 0;
            tail_on <= 0;
            closing <= 0;
            done_q <= !reset;
            error_q <= !reset;
        end else begin
            // Beats, and the pack command.
            case (state)
                IDLE: begin
                    src <= source;
                    dst <= destination;
                    table_base <= shifts;
                    value_base <= shifts + value_offset;
                    length <= count;
                    two <= pair;
                    skip <= skip_tail;
                    last_index <= count - 16'd1;
                    before_last <= count - 16'd2;
                    index <= 0;
                    heads_left <= more_heads;
                    if (pack_start) state <= PACK;
                    else if (attend_start) state <= KEY_HOLD;
                end
                PACK: begin
                    index <= index + 16'(LANES);
                    if ({1'b0, index} + 17'(LANES) >= {1'b0, length}) state <= PACK_DRAIN;
                    wait_count <= 5'(PACK_WAIT);
                end
                PACK_DRAIN: if (wait_count == 0) begin
                    state <= IDLE;
                    done_q <= 1;
                end
                KEY_HOLD: if (aligned_ready) begin
                    aligned_ready <= 0;
                    state <= KEYS;
                end
                KEYS: begin
                    if (take) begin
                        index <= beat_last ? 16'd0 : index + 1'b1;
                        if (beat_last) begin
                            state <= KEY_DRAIN;
                            aligned_used <= 0;     // rows arrive long after the last key has met its query
                        end
                    end
                    wait_count <= 5'(KEY_WAIT);
                end
                KEY_DRAIN: begin
                    if (wait_count == 0) wait_count <= 0;
                    if (wait_count == 0 && sums_free) state <= VALUES;
                end
                VALUES: if (take) begin
                    index <= beat_last ? 16'd0 : index + 1'b1;
                    if (beat_last) begin
                        tail_on <= 1;
                        tail_wait <= 5'(VALUE_WAIT);
                        tail_last <= heads_left == 0;
                        tail_dst <= dst;
                        tail_values <= value_base;
                        dst <= dst + step;
                        value_base <= value_base + 16'(HEAD_DIM / 4);
                        heads_left <= heads_left - 1'b1;
                        state <= heads_left == 0 ? FINISH : KEY_HOLD;
                    end
                end
                FINISH: if (closing && close_wait == 0) begin
                    closing <= 0;
                    state <= IDLE;
                    done_q <= 1;
                end
                default: state <= IDLE;
            endcase

            // The queries of the next head.
            case (prep)
                P_IDLE: begin
                    prep_src <= source;
                    prep_table <= shifts;
                    prep_left <= more_heads;
                    prep_index <= 0;
                    if (state == IDLE && attend_start && !pack_start) prep <= P_SCAN;
                end
                P_SCAN_HOLD: if (port_open) prep <= P_SCAN;
                P_SCAN: begin
                    prep_index <= prep_row_last ? 16'd0 : prep_index + 1'b1;
                    if (prep_row_last) prep <= P_SCAN_WAIT;
                    prep_wait <= 5'(SCAN_WAIT);
                end
                P_SCAN_WAIT: if (prep_wait == 0) prep <= P_ALIGN_HOLD;
                P_ALIGN_HOLD: if (port_open && !aligned_used) begin
                    aligned_used <= 1;
                    prep <= P_ALIGN;
                end
                P_ALIGN: begin
                    prep_index <= prep_row_last ? 16'd0 : prep_index + 1'b1;
                    if (prep_row_last) prep <= P_ALIGN_WAIT;
                    prep_wait <= 5'(ALIGN_WAIT);
                end
                P_ALIGN_WAIT: if (prep_wait == 0) begin
                    aligned_ready <= 1;
                    prep_src <= prep_src + step;
                    prep_table <= prep_table + 16'(HEAD_DIM / 4);
                    prep_left <= prep_left - 1'b1;
                    prep <= prep_left == 0 ? P_IDLE : P_SCAN_HOLD;
                end
                default: prep <= P_IDLE;
            endcase

            // The sums of the head before.
            case (back)
                B_IDLE: begin
                    divide_step <= 0;
                    write_index <= 0;
                    if (tail_on && tail_wait == 0) begin
                        tail_on <= 0;
                        write_dst <= tail_dst;
                        write_values <= tail_values;
                        write_last_head <= tail_last;
                        back <= B_DIVIDE;
                    end
                end
                B_DIVIDE: if (divide_step == 5'd18) back <= B_PORT;
                B_PORT: if (prep != P_SCAN && prep != P_ALIGN) back <= B_WRITE;
                B_WRITE: begin
                    write_index <= write_index + 1'b1;
                    if (write_last) begin
                        back <= B_IDLE;
                        closing <= write_last_head;
                        close_wait <= 5'(WRITE_WAIT);
                    end
                end
            endcase
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (!reset && !cancel) begin
        if (state == VALUES && take && beat_last && tail_on) $fatal(1, "kv8_unit: a head overtakes the one before");
        if (tail_on && tail_wait == 0 && back != B_IDLE) $fatal(1, "kv8_unit: the divider is late");
    end
`endif

    // ----- Scratch reads -----
    localparam integer ROW_BITS = ROWS > 1 ? $clog2(ROWS) : 1;
    localparam [15:0] ROW_MASK = 16'(ROWS - 1);
    reg [15:0] request_a, request_b, request_c;
    always @* begin
        request_a = src + index;
        request_b = prep_src + HEAD_DIM[15:0] + prep_index * LANES[15:0];
        request_c = table_base + (index >> 2);
        if (state != PACK) begin
            request_a = prep_src + prep_index * LANES[15:0];
            request_c = prep_table + prep_index * SHIFT_WORDS[15:0];
            if (back == B_WRITE)
                request_c = write_values + (write_index & ROW_MASK) * SHIFT_WORDS[15:0];
        end
    end
    integer ra;
    (* keep = "true" *) reg [32*LANES-1:0] data_a, data_b;
    (* keep = "true" *) reg [8*LANES-1:0] data_c;
    always @(posedge clk) begin
        for (ra = 0; ra < LANES; ra = ra + 1) begin
            read_a_lanes[16*ra +: 16] <= request_a + 16'(ra);
            read_b_lanes[16*ra +: 16] <= request_b + 16'(ra);
            read_c_lanes[16*ra +: 16] <= request_c + 16'(ra);
        end
        data_a <= data_a_in;
        data_b <= data_b_in;
        data_c <= data_c_in[8*LANES-1:0];
    end
    // Which row's data is in data_* this cycle.
    reg [READ_LATENCY:1] d_pack, d_scan, d_align;
    reg [15:0] d_index [1:READ_LATENCY];
    integer dl;
    always @(posedge clk) begin
        d_pack <= reset ? '0 : READ_LATENCY'({d_pack, state == PACK});
        d_scan <= reset ? '0 : READ_LATENCY'({d_scan, prep == P_SCAN});
        d_align <= reset ? '0 : READ_LATENCY'({d_align, prep == P_ALIGN});
        for (dl = 1; dl <= READ_LATENCY; dl = dl + 1) d_index[dl] <= dl == 1 ? (state == PACK ? index : prep_index) : d_index[dl-1];
    end
    wire [15:0] c_index = d_index[READ_LATENCY];

    // ----- Pack -----
    reg [3:1] p_valid;
    reg [15:0] p_index [1:3];
    reg [31:0] p_size [0:LANES-1];
    reg [4:0] p_shift [0:LANES-1];
    reg [32:0] p_twice [0:LANES-1];                // floor(|x| / 2^(shift-1))
    reg [LANES-1:0] p1_negative, p2_negative;
    reg [8*LANES-1:0] p_bytes;
    reg [6:0] p_limited;
    integer pl;
    always @(posedge clk) begin
        p_valid <= reset || cancel ? 3'd0 : {p_valid[2:1], d_pack[READ_LATENCY]};
        p_index[1] <= c_index;
        p_index[2] <= p_index[1];
        p_index[3] <= p_index[2];
        p2_negative <= p1_negative;
        for (pl = 0; pl < LANES; pl = pl + 1) begin
            p1_negative[pl] <= data_a[32*pl + 31];
            p_size[pl] <= data_a[32*pl + 31] ? -data_a[32*pl +: 32] : data_a[32*pl +: 32];
            p_shift[pl] <= data_c[8*pl +: 5];
            p_twice[pl] <= {p_size[pl], 1'b0} >> p_shift[pl];
            p_limited = p_twice[pl] >= 33'd253 ? 7'd127 : 7'((p_twice[pl][7:0] + 8'd1) >> 1);
            p_bytes[8*pl +: 8] <= p2_negative[pl] ? -{1'b0, p_limited} : {1'b0, p_limited};
        end
    end

    // ----- Scan and align the queries -----
    genvar g, u;
    wire [31:0] x_word [0:1][0:LANES-1];
    generate for (g = 0; g < LANES; g = g + 1) begin : query_words
        assign x_word[0][g] = data_a[32*g +: 32];
        assign x_word[1][g] = data_b[32*g +: 32];
    end endgenerate
    reg [2:1] s_scan;                              // stages after the wide register
    reg s_wide_scan;
    reg [2:0] a_align;
    reg [15:0] a_index [0:2];
    always @(posedge clk) begin
        s_wide_scan <= !reset && d_scan[READ_LATENCY];
        s_scan <= reset ? 2'd0 : {s_scan[1], s_wide_scan};
        a_align <= reset ? 3'd0 : {a_align[1:0], d_align[READ_LATENCY]};
        a_index[0] <= c_index;
        a_index[1] <= a_index[0];
        a_index[2] <= a_index[1];
    end

    // ----- Beat pipeline shared by both queries -----
    // A register on its own first: the beat comes from the other half of the chip.
    (* keep = "true", shreg_extract = "no" *) reg [8*HEAD_DIM-1:0] beat_q;
    reg take_key, take_value;
    reg [15:0] index_q;
    always @(posedge clk) begin
        beat_q <= beat;
        index_q <= index;
        take_key <= !reset && !cancel && use_beat && state == KEYS;
        take_value <= !reset && !cancel && use_beat && state == VALUES;
    end
    // Keys: registered beat, multiplier inputs, product, four adder stages, score.
    reg key_beat, key_first;
    reg [8*HEAD_DIM-1:0] key_q;
    reg [PB-1:0] key_index;
    localparam integer KEY_STAGES = 7;             // from key_q to the score register
    reg [KEY_STAGES:1] k_valid, k_first;
    reg [PB-1:0] k_index [1:KEY_STAGES];
    // Values: the weight takes WEIGHT_STAGES cycles, so the beat waits as long.
    localparam integer WEIGHT_STAGES = 13;
    reg [WEIGHT_STAGES:1] v_valid, v_first;
    (* shreg_extract = "yes" *) reg [8*HEAD_DIM-1:0] v_beat [1:WEIGHT_STAGES];
    reg [PB-1:0] value_index;
    integer kp;
    always @(posedge clk) begin
        key_beat <= !reset && !cancel && take_key;
        key_first <= index_q == 0;
        key_q <= beat_q;
        key_index <= index_q[PB-1:0];
        value_index <= index_q[PB-1:0];
        k_valid <= reset || cancel ? '0 : KEY_STAGES'({k_valid, key_beat});
        k_first <= KEY_STAGES'({k_first, key_first});
        for (kp = 1; kp <= KEY_STAGES; kp = kp + 1) k_index[kp] <= kp == 1 ? key_index : k_index[kp-1];
        v_valid <= reset || cancel ? '0 : WEIGHT_STAGES'({v_valid, take_value});
        v_first <= WEIGHT_STAGES'({v_first, index_q == 0});
        for (kp = 1; kp <= WEIGHT_STAGES; kp = kp + 1) v_beat[kp] <= kp == 1 ? beat_q : v_beat[kp-1];
    end
    reg [2:1] v_accumulate, v_start;               // multiplier inputs, product
    always @(posedge clk) begin
        v_accumulate <= reset || cancel ? 2'd0 : {v_accumulate[1], v_valid[WEIGHT_STAGES]};
        v_start <= {v_start[1], v_first[WEIGHT_STAGES]};
    end

    // ----- Result write pipeline -----
    // acc row (w1), query and shift (w2), multiplier inputs (w3), product (w4),
    // shifted (w5), rounded (the write port).
    reg [5:1] w_valid, w_second;
    reg [15:0] w_index [1:5];
    localparam integer SHIFT_STAGE = READ_LATENCY - ROW_DELAY;   // where data_c holds the row's shifts
    reg [4:0] w_shift [SHIFT_STAGE+1:5][0:LANES-1];    // value shifts of the row in stage i
    wire row_go;
    wire [15:0] w_from;
    generate if (ROW_DELAY > 0) begin : row_wait
        reg [ROW_DELAY:1] go;
        reg [15:0] at [1:ROW_DELAY];
        integer rd;
        always @(posedge clk) begin
            go <= reset || cancel ? '0 : ROW_DELAY'({go, back == B_WRITE});
            for (rd = 1; rd <= ROW_DELAY; rd = rd + 1) at[rd] <= rd == 1 ? write_index : at[rd-1];
        end
        assign row_go = go[ROW_DELAY];
        assign w_from = at[ROW_DELAY];
    end else begin : row_now
        assign row_go = back == B_WRITE;
        assign w_from = write_index;
    end endgenerate
    integer wp, wq;
    always @(posedge clk) begin
        w_valid <= reset || cancel ? 5'd0 : {w_valid[4:1], row_go};
        w_second <= {w_second[4:1], w_from >= 16'(ROWS)};
        for (wp = 1; wp <= 5; wp = wp + 1) w_index[wp] <= wp == 1 ? w_from : w_index[wp-1];
        for (wq = 0; wq < LANES; wq = wq + 1)
            for (wp = SHIFT_STAGE + 1; wp <= 5; wp = wp + 1)
                w_shift[wp][wq] <= wp == SHIFT_STAGE + 1 ? data_c[8*wq +: 5] : w_shift[wp-1][wq];
    end
    // The product of stage 4 is shifted by the row's shifts, which data_c or w_shift hold then.
    wire [4:0] w4_shift [0:LANES-1];
    generate for (g = 0; g < LANES; g = g + 1) begin : row_shift
        if (SHIFT_STAGE == 4) begin : direct
            assign w4_shift[g] = data_c[8*g +: 5];
        end else begin : delayed
            assign w4_shift[g] = w_shift[4][g];
        end
    end endgenerate
    wire signed [24:0] w_row [0:1][0:LANES-1];     // stage 2, by query
    wire [16:0] w_inverse [0:1];

    generate for (u = 0; u < 2; u = u + 1) begin : query
        // Scan: the largest magnitude's length, from the OR of all magnitudes.
        reg signed [56:0] wide [0:LANES-1];
        reg [55:0] any_row, any;
        reg [5:0] bits, drop;
        integer s, b;
        reg [55:0] any_next;
        always @* begin
            any_next = 0;
            for (s = 0; s < LANES; s = s + 1) any_next = any_next | (wide[s][55:0] ^ {56{wide[s][56]}});
        end
        always @(posedge clk) begin
            for (s = 0; s < LANES; s = s + 1)
                wide[s] <= 57'($signed(x_word[u][s])) <<< data_c[8*s +: 5];
            any_row <= any_next;
            if (prep == P_SCAN && prep_index == 0) any <= 0;   // its first row arrives later
            else if (s_scan[1]) any <= any | any_row;
            bits <= 0;
            for (b = 0; b < 56; b = b + 1) if (any[b]) bits <= 6'(b + 1);
            drop <= bits > 6'd16 ? bits - 6'd16 : 6'd0;
        end
        // Align: floor(2x / 2^drop), then half of that rounded up.
        reg signed [18:0] twice [0:LANES-1];
        reg signed [17:0] rounded [0:LANES-1];     // on its own, so that only wires lead to the multipliers' inputs
        reg signed [17:0] aligned [0:HEAD_DIM-1];
        reg signed [19:0] twice_up;
        reg [ROWS-1:0] align_row;                  // the row in `rounded`, decoded a cycle ahead
        integer r, c;
        always @(posedge clk) begin
            for (r = 0; r < ROWS; r = r + 1) align_row[r] <= !reset && a_align[1] && 32'(a_index[1]) == r;
            for (r = 0; r < LANES; r = r + 1) begin
                twice[r] <= 19'($signed({wide[r], 1'b0}) >>> drop);
                twice_up = 20'(twice[r]) + 20'sd1;
                rounded[r] <= 18'(twice_up >>> 1);
            end
            for (c = 0; c < HEAD_DIM; c = c + 1)
                if (align_row[c / LANES]) aligned[c] <= rounded[c % LANES];
        end

        // Scores.
        (* use_dsp = "yes" *) reg signed [25:0] kp_m [0:HEAD_DIM-1];
        reg signed [7:0] kp_k [0:HEAD_DIM-1];
        reg signed [17:0] kp_q [0:HEAD_DIM-1];
        reg signed [27:0] sum4 [0:HEAD_DIM/4-1];
        reg signed [29:0] sum16 [0:HEAD_DIM/16-1];
        reg signed [31:0] sum64 [0:3];
        reg signed [32:0] score, peak;
        integer m;
        reg signed [31:0] part [0:3];
        always @* begin
            for (m = 0; m < 4; m = m + 1) part[m] = 0;
            for (m = 0; m < HEAD_DIM/16; m = m + 1) part[m % 4] = part[m % 4] + 32'(sum16[m]);
        end
        always @(posedge clk) begin
            for (m = 0; m < HEAD_DIM; m = m + 1) begin
                kp_k[m] <= key_q[8*m +: 8];
                kp_q[m] <= aligned[m];
                kp_m[m] <= kp_k[m] * kp_q[m];
            end
            for (m = 0; m < HEAD_DIM/4; m = m + 1)
                sum4[m] <= 28'(kp_m[4*m]) + 28'(kp_m[4*m+1]) + 28'(kp_m[4*m+2]) + 28'(kp_m[4*m+3]);
            for (m = 0; m < HEAD_DIM/16; m = m + 1)
                sum16[m] <= 30'(sum4[4*m]) + 30'(sum4[4*m+1]) + 30'(sum4[4*m+2]) + 30'(sum4[4*m+3]);
            for (m = 0; m < 4; m = m + 1) sum64[m] <= part[m];
            score <= 33'(sum64[0]) + 33'(sum64[1]) + 33'(sum64[2]) + 33'(sum64[3]);
            if (k_valid[KEY_STAGES-1] && (k_first[KEY_STAGES-1] || score > peak)) peak <= score;
        end
        (* ram_style = "block" *) reg [32:0] scores [0:POSITIONS-1];
        reg [32:0] score_read, score_q;
        always @(posedge clk) begin
            if (k_valid[KEY_STAGES-1]) scores[k_index[KEY_STAGES-1]] <= score;
            score_read <= scores[value_index];     // stage 2
            score_q <= score_read;                 // stage 3
        end

        // Weights: distance, product, table index (two shift stages), two factors, product.
        reg [32:0] distance;
        reg [32:0] d_operand;
        (* use_dsp = "yes" *) reg [52:0] scaled, scaled_q;
        reg [5:0] right, right_aligned, right_keys;    // of the head whose values, aligned queries and keys are in hand
        reg [52:0] coarse_shift;
        reg [12:0] entry;                          // [12]: beyond the table
        reg [16:0] factor_a, factor_b;
        reg beyond_a, beyond_b;
        (* use_dsp = "yes" *) reg [33:0] weight_p;
        reg [16:0] weight;
        reg [52:0] fine_shift;
        always @* fine_shift = coarse_shift >> right[2:0];
        always @(posedge clk) begin
            if (prep == P_ALIGN_WAIT) right_aligned <= 6'd44 - drop;
            if (state == KEY_HOLD) right_keys <= right_aligned;
            if (state == KEY_DRAIN && wait_count == 0) right <= right_keys;  // the values before are weighed by then
            distance <= peak - $signed(score_q);   // stage 4
            d_operand <= distance;                 // stage 5
            scaled <= d_operand * FACTOR;          // stage 6
            scaled_q <= scaled;                    // stage 7
            coarse_shift <= scaled_q >> {right[5:3], 3'd0};                      // stage 8
            entry <= {fine_shift[52:12] != 0, fine_shift[11:0]};                 // stage 9
            factor_a <= COARSE[17*(63-entry[11:6]) +: 17];       // stage 10
            factor_b <= FINE[17*(63-entry[5:0]) +: 17];
            beyond_a <= entry[12];
            weight_p <= factor_a * factor_b;       // stage 11
            beyond_b <= beyond_a;
            weight <= beyond_b ? 17'd0 : 17'((weight_p + 34'd32768) >> 16);      // stage 12
        end
        // One copy of the weight for every 16 channels, stage 13.
        localparam integer COPIES = HEAD_DIM / 16;
        (* keep = "true" *) reg [16:0] weight_copy [0:COPIES-1];
        integer wc;
        always @(posedge clk) for (wc = 0; wc < COPIES; wc = wc + 1) weight_copy[wc] <= weight;

        // Weighted sums, one multiplier and accumulator a channel.
        wire signed [47:0] acc [0:HEAD_DIM-1];
        genvar h;
        for (h = 0; h < HEAD_DIM; h = h + 1) begin : channel
            reg signed [7:0] value_a;
            reg signed [17:0] weight_a;
            reg signed [25:0] product;
            (* use_dsp = "yes" *) reg signed [47:0] sum;
            always @(posedge clk) begin
                value_a <= v_beat[WEIGHT_STAGES][8*h +: 8];
                weight_a <= {1'b0, weight_copy[h/16]};
                product <= value_a * weight_a;
                if (v_accumulate[2]) sum <= (v_start[2] ? 48'sd0 : sum) + 48'(product);
            end
            assign acc[h] = sum;
        end
        reg [16:0] total_a, total_b;
        reg [29:0] total;
        always @(posedge clk) begin
            total_a <= weight_copy[0];
            total_b <= total_a;
            if (v_accumulate[2]) total <= (v_start[2] ? 30'd0 : total) + 30'(total_b);
        end

        // floor(2^(top+16) / total), where 2^top <= total < 2^(top+1), one bit a cycle.
        reg [4:0] top;
        reg [30:0] remainder;
        reg [16:0] inverse;
        wire bigger = remainder >= {1'b0, total};
        integer t;
        always @(posedge clk) begin
            top <= 0;
            for (t = 16; t < 30; t = t + 1) if (total[t]) top <= 5'(t);
            if (back == B_IDLE) remainder <= 31'd1 << top;
            else if (back == B_DIVIDE && divide_step < 5'd17) begin
                remainder <= (bigger ? remainder - {1'b0, total} : remainder) << 1;
                inverse <= {inverse[15:0], bigger};
            end
        end
        assign w_inverse[u] = inverse;

        // Rows for the write pipeline.
        reg signed [47:0] row [0:LANES-1];
        reg signed [24:0] row_shifted [0:LANES-1];
        integer wr;
        always @(posedge clk) for (wr = 0; wr < LANES; wr = wr + 1) begin
            row[wr] <= acc[(32'(w_from) & 32'(ROW_MASK)) * LANES + wr];
            row_shifted[wr] <= 25'(row[wr] >>> (top - 5'd16));
        end
        for (h = 0; h < LANES; h = h + 1) begin : row_out
            assign w_row[u][h] = row_shifted[h];
        end
    end endgenerate

    reg signed [24:0] w3_row [0:LANES-1];
    reg signed [17:0] w3_inverse [0:LANES-1];
    (* use_dsp = "yes" *) reg signed [42:0] w4_product [0:LANES-1];
    reg signed [32:0] w5_twice [0:LANES-1];
    reg signed [33:0] w5_up;
    integer wl;
    (* keep = "true" *) reg [(LANES+3)/4-1:0] w_pick;  // w_second[2], once for every four lanes
    always @(posedge clk) begin
        w_pick <= {(LANES+3)/4{w_second[1]}};
        for (wl = 0; wl < LANES; wl = wl + 1) begin
            w3_row[wl] <= w_row[w_pick[wl/4]][wl];
            w3_inverse[wl] <= {1'b0, w_inverse[w_pick[wl/4]]};
            w4_product[wl] <= w3_row[wl] * w3_inverse[wl];
            w5_twice[wl] <= 33'(w4_product[wl] >>> (5'd31 - w4_shift[wl]));
        end
        write_enable <= !reset && !cancel && (p_valid[3] || w_valid[5]);
        if (p_valid[3]) begin
            write_address <= dst + (p_index[3] >> 2);
            write_data_lanes <= (32*LANES)'(p_bytes);
            for (wl = 0; wl < LANES; wl = wl + 1)
                write_mask[wl] <= wl < SHIFT_WORDS && 32'(p_index[3]) + 4*wl < 32'(length);
        end else begin
            write_address <= write_dst + w_index[5] * LANES[15:0];
            write_mask <= '1;
            for (wl = 0; wl < LANES; wl = wl + 1) begin
                w5_up = 34'(w5_twice[wl]) + 34'sd1;
                write_data_lanes[32*wl +: 32] <= 32'(w5_up >>> 1);
            end
        end
    end
endmodule
