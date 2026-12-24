`timescale 1ns/1ps

// Weight-streaming signed INT8 GEMV/GEMM.
//
// Weights arrive row-major from a wide stream, one DATA_BYTES-byte beat per
// cycle, each row padded with zeros to whole beats. Every beat is broadcast
// to `tokens` packed INT8 activation vectors held in synchronous-read
// buffers, so one pass over the weights serves up to MAX_TOKENS inputs. Lanes
// equal stream bytes: compute width tracks memory width instead of adding
// columns that each need their own weight stream.
//
// Activations are read from scratch at `activation + token * stride`, where
// stride = ceil(columns / 4) packed words. Exact INT32 results are written to
// `output + token * rows + row`, the layout of the existing GEMM command.
// Accumulation is exact: |sum| <= 65535 * 128 * 128 < 2^31.
//
// Scaled mode (ADR-0012 projection, fused): the stream carries one scale beat
// (G = DATA_BYTES/4 unsigned Q30 row scales) before every group of G rows.
// Each result is restored as round(acc * scale * step / 2^30), ties away
// from zero, with step = scratch[step_base + token]. Invalid metadata
// (scale or step with bit 31 set, step 0) or a result outside signed INT32
// stops the command with `error`, exactly as VECTOR_OP subtype 10 does. Rows
// written before the failing one stay written.
//
// Structure, for FPGA mapping:
//   * each token's activation buffer is DATA_BYTES/4 separate 32-bit-wide
//     memories with their own write enable (block RAM friendly);
//   * the 8x8 products are explicit registered multipliers (DSP blocks),
//     reduced by a registered two-level adder tree;
//   * the scale restoration drain is a four-stage registered pipeline.
module stream_gemv #(
    parameter integer DATA_BYTES = 32,
    parameter integer MAX_TOKENS = 4,
    parameter integer MAX_COLUMNS = 4096,
    parameter integer RESULT_DEPTH = 8
) (
    input wire clk,
    input wire reset,
    input wire start,
    input wire abort,
    input wire [15:0] activation,
    input wire [15:0] output_base,
    input wire [15:0] rows,
    input wire [15:0] columns,
    input wire [7:0] tokens,
    input wire scaled,
    input wire [15:0] step_base,
    output reg done,
    output reg error,
    output wire busy,
    output wire stalled,

    output wire [15:0] read_address,
    input wire [31:0] read_data,
    output wire write_enable,
    output wire [15:0] write_address,
    output wire [31:0] write_data,

    input wire in_valid,
    output wire in_ready,
    input wire [8*DATA_BYTES-1:0] in_data
);
    localparam integer WORDS_PER_BEAT = DATA_BYTES / 4;
    localparam integer MAX_BEATS = (MAX_COLUMNS + DATA_BYTES - 1) / DATA_BYTES;
    localparam [2:0] IDLE = 0, LOAD = 1, STREAM = 2, STEP = 3, PRIME = 4, FILL = 5;
    localparam integer GROUP = WORDS_PER_BEAT;
    // Lanes are summed in groups of 8, then the groups are summed.
    localparam integer PARTS = DATA_BYTES / 8;
    localparam integer RP = $clog2(RESULT_DEPTH);

    initial begin
        if (DATA_BYTES < 8 || (DATA_BYTES & (DATA_BYTES - 1)) != 0)
            $fatal(1, "stream_gemv needs a power-of-two DATA_BYTES of at least 8");
        if (RESULT_DEPTH < 2 || (RESULT_DEPTH & (RESULT_DEPTH - 1)) != 0)
            $fatal(1, "stream_gemv needs a power-of-two RESULT_DEPTH");
    end

    reg [2:0] state;
    reg scale_mode;
    reg [15:0] step_addr;
    reg [7:0] step_index;
    reg [31:0] step [0:MAX_TOKENS-1];
    reg [15:0] act_base, row_count, column_count, stride;
    reg [15:0] token_base [0:MAX_TOKENS-1];
    reg [7:0] token_count;
    reg [15:0] row_beats;
    reg [31:0] outputs_left;
    reg [1:0] setup;
    reg [15:0] out_base, header_beats;
    reg [31:0] weight_beats, output_words;
    reg [15:0] token_first [0:MAX_TOKENS-1];

    // LOAD stores every word of every token's padded activation row.
    reg [7:0] load_token;
    reg [15:0] load_word;
    wire [15:0] padded_words = row_beats * WORDS_PER_BEAT;
    wire load_valid_word = load_word < stride;
    wire [1:0] tail_bytes = column_count[1:0];
    wire partial_word = load_word + 16'd1 == stride && tail_bytes != 0;
    wire [31:0] byte_mask = !load_valid_word ? 32'd0 :
                            !partial_word ? 32'hffffffff :
                            tail_bytes == 2'd1 ? 32'h000000ff :
                            tail_bytes == 2'd2 ? 32'h0000ffff : 32'h00ffffff;
    reg [31:0] read_word;                         // scratch word, registered
    wire [31:0] load_value = read_word & byte_mask;
    wire load_last = load_word + 16'd1 == padded_words && load_token + 8'd1 == token_count;

    // ----- Read issue -----
    // The issue side walks the step words and then every padded activation word,
    // one registered address per cycle from the cycle after start. Its data is
    // read_data three cycles after issue (address register, scratch read, data
    // register), marked by read_valid. The consumer counters above advance only then, so
    // both sides walk the same sequence.
    reg issue_step, issue_load;
    reg [7:0] issue_index, issue_token;
    reg [15:0] issue_word, issue_row_base;
    reg read_sent, read_back, read_valid;
    always @(posedge clk) read_word <= read_data;
    reg [15:0] read_address_q;
    assign read_address = read_address_q;
    always @(posedge clk) begin
        read_address_q <= issue_step ? step_addr + {8'd0, issue_index} : issue_row_base + issue_word;
        if (reset || abort) begin
            issue_step <= 0;
            issue_load <= 0;
            read_sent <= 0;
            read_back <= 0;
            read_valid <= 0;
        end else begin
            read_sent <= issue_step || issue_load;
            read_back <= read_sent;
            read_valid <= read_back;
            if (state == IDLE) begin
                issue_step <= start && scaled && rows != 0 && columns != 0 && tokens != 0;
                issue_load <= start && !scaled && rows != 0 && columns != 0 && tokens != 0;
                issue_index <= 0;
                issue_token <= 0;
                issue_word <= 0;
                issue_row_base <= activation;
            end else if (issue_step) begin
                issue_index <= issue_index + 1'b1;
                if (issue_index + 8'd1 == token_count) begin
                    issue_step <= 0;
                    issue_load <= 1;
                end
            end else if (issue_load) begin
                if (issue_word + 16'd1 == padded_words) begin
                    issue_word <= 0;
                    issue_token <= issue_token + 1'b1;
                    issue_row_base <= issue_row_base + stride;
                    if (issue_token + 8'd1 == token_count) issue_load <= 0;
                end else
                    issue_word <= issue_word + 1'b1;
            end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && !abort && read_valid && state != STEP && state != LOAD)
            $fatal(1, "stream_gemv scratch data arrived outside STEP and LOAD");
`endif

    // ----- Stream pipeline -----
    // accept -> s1 activation read -> x halfway -> w registered operands -> m products ->
    // h sums of four -> g sums of eight -> r sums of 32 -> s2 row dot ->
    // accumulate -> queue. One beat per cycle throughout.
    reg [15:0] beat_index, row_index;
    reg [31:0] beats_left;
    reg s1_valid, s1_last;
    reg [15:0] s1_row;
    reg [31:0] s1_scale;
    reg header_expected;
    reg [15:0] group_row;
    reg [31:0] group_scale [0:GROUP-1];
    (* keep = "true" *) reg [8*DATA_BYTES-1:0] s1_weights;   // in fabric, between the reader and the DSPs
    wire [8*DATA_BYTES*MAX_TOKENS-1:0] s1_act_bus;

    // Fabric registers between the activation memories and the multipliers.
    reg x_valid, x_last;
    reg [15:0] x_row;
    reg [31:0] x_scale;
    reg [8*DATA_BYTES-1:0] x_weights;
    (* keep = "true" *) reg [8*DATA_BYTES*MAX_TOKENS-1:0] x_act_bus;

    reg w_valid, w_last, h_valid, h_last, r_valid, r_last;
    reg [15:0] w_row, h_row, r_row;
    reg [31:0] w_scale, h_scale, r_scale;
    reg [8*DATA_BYTES-1:0] w_weights;
    reg [8*DATA_BYTES*MAX_TOKENS-1:0] w_act_bus;
    reg signed [17:0] half_sum [0:MAX_TOKENS-1][0:2*PARTS-1];
    localparam integer QUADS = (PARTS + 3) / 4;
    reg signed [20:0] quad_sum [0:MAX_TOKENS-1][0:QUADS-1];

    reg m_valid, m_last;
    reg [15:0] m_row;
    reg [31:0] m_scale;
    wire [16*DATA_BYTES*MAX_TOKENS-1:0] product_bus;

    reg g_valid, g_last;
    reg [15:0] g_row;
    reg [31:0] g_scale;
    reg signed [18:0] group_sum [0:MAX_TOKENS-1][0:PARTS-1];

    reg s2_valid, s2_last;
    reg [15:0] s2_row;
    reg [31:0] s2_scale;
    reg signed [31:0] s2_dot [0:MAX_TOKENS-1];
    reg signed [31:0] accumulator [0:MAX_TOKENS-1];

    // Completed rows wait in a small queue and drain one word per cycle.
    reg signed [31:0] result [0:RESULT_DEPTH-1][0:MAX_TOKENS-1];
    reg [15:0] result_row [0:RESULT_DEPTH-1];
    reg [31:0] result_scale [0:RESULT_DEPTH-1];
    reg [RP:0] result_count;
    reg [RP-1:0] result_head, result_tail;
    reg [7:0] drain_token;
    wire [3:0] lasts_in_flight = (s1_valid && s1_last ? 4'd1 : 4'd0) +
                                 (x_valid && x_last ? 4'd1 : 4'd0) +
                                 (w_valid && w_last ? 4'd1 : 4'd0) +
                                 (m_valid && m_last ? 4'd1 : 4'd0) +
                                 (h_valid && h_last ? 4'd1 : 4'd0) +
                                 (g_valid && g_last ? 4'd1 : 4'd0) +
                                 (r_valid && r_last ? 4'd1 : 4'd0) +
                                 (s2_valid && s2_last ? 4'd1 : 4'd0);
    wire accept_is_last = beat_index + 16'd1 == row_beats;
    wire queue_room = {1'b0, result_count} + lasts_in_flight < RESULT_DEPTH;
    assign in_ready = state == STREAM && beats_left != 0 &&
                      (header_expected || !accept_is_last || queue_room);
    wire accept = in_valid && in_ready;
    wire accept_header = accept && header_expected;
    wire accept_row = accept && !header_expected;
    assign stalled = state == STREAM && beats_left != 0 && !in_valid;

    // ----- Drain pipeline: d0 read -> d1 *scale -> de operands -> dm *step halves -> dn again -> d2 their sum -> dr round -> d3 sign, range -> write -----
    wire drain = state == STREAM && result_count != 0;
    wire drain_last = drain_token + 8'd1 == token_count;
    reg d0_valid, d1_valid, d2_valid, d3_valid;
    reg signed [31:0] d0_raw, d1_raw, d2_raw;
    reg [31:0] d0_scale;
    reg [15:0] d0_address, d1_address, d2_address, d3_address;
    reg [7:0] d0_token, d1_token;
    reg d0_bad, d1_bad, d2_bad;
    reg signed [63:0] d1_product;
    reg signed [94:0] d2_product;
    // de and dn only hold values, so the wide product has registers on both sides.
    reg de_valid, de_bad, dn_valid, dn_bad;
    reg signed [31:0] de_raw, dn_raw;
    reg [15:0] de_address, dn_address;
    reg signed [63:0] de_product;
    reg [31:0] de_step;
    reg signed [80:0] dn_low;
    reg signed [79:0] dn_high;
    reg dm_valid, dm_bad;
    reg signed [31:0] dm_raw;
    reg [15:0] dm_address;
    reg signed [80:0] dm_low;                     // product * step[15:0]
    reg signed [79:0] dm_high;                    // product * step[30:16]
    reg [31:0] d3_value;
    reg d3_invalid;
    // |product| + half in one addition: -x is ~x + 1.
    wire [94:0] d2_half = (d2_product[94] ? ~d2_product : d2_product) +
                          (d2_product[94] ? 95'd536870913 : 95'd536870912);
    reg dr_valid, dr_negative, dr_bad;
    reg [64:0] dr_rounded;
    reg [31:0] dr_raw;
    reg [15:0] dr_address;
    wire dr_out_of_range = dr_rounded[64:32] != 0 ||
                           (dr_rounded[31] && (!dr_negative || dr_rounded[30:0] != 0));
    wire [31:0] dr_value = dr_negative ? -dr_rounded[31:0] : dr_rounded[31:0];
    wire flush_drain = reset || abort || start || (d3_valid && d3_invalid && scale_mode);

    assign write_enable = d3_valid && !d3_invalid;
    assign write_address = d3_address;
    assign write_data = d3_value;
    wire drain_error = d3_valid && d3_invalid;

    assign busy = state != IDLE;

    // ----- Activation buffers: one 32-bit-wide memory per (token, word) -----
    // The write is registered; FILL is the cycle in which the last one lands.
    reg fill_valid;
    reg [7:0] fill_token;
    reg [15:0] fill_word;
    reg [31:0] fill_value;
    always @(posedge clk) begin
        fill_valid <= !reset && !abort && state == LOAD && read_valid;
        fill_token <= load_token;
        fill_word <= load_word;
        fill_value <= load_value;
    end
    genvar gt, gw, gl, gp;
    generate for (gt = 0; gt < MAX_TOKENS; gt = gt + 1) begin : activation_bank
        for (gw = 0; gw < WORDS_PER_BEAT; gw = gw + 1) begin : word
            (* ram_style = "block" *) reg [31:0] memory [0:MAX_BEATS-1];
            reg [31:0] q;                         // the memory's own output register
            always @(posedge clk) begin
                if (fill_valid && fill_token == gt && (fill_word % WORDS_PER_BEAT) == gw)
                    memory[fill_word / WORDS_PER_BEAT] <= fill_value;
                q <= memory[beat_index];          // s1_valid says if it counts
            end
            assign s1_act_bus[gt*8*DATA_BYTES + 32*gw +: 32] = q;
        end
    end endgenerate

    // ----- Explicit registered 8x8 multipliers -----
    generate for (gt = 0; gt < MAX_TOKENS; gt = gt + 1) begin : product_token
        for (gl = 0; gl < DATA_BYTES; gl = gl + 1) begin : lane
            (* use_dsp = "yes" *) reg signed [15:0] product;
            always @(posedge clk)
                product <= $signed(w_weights[8*gl +: 8]) *
                           $signed(w_act_bus[gt*8*DATA_BYTES + 8*gl +: 8]);
            assign product_bus[16*(gt*DATA_BYTES + gl) +: 16] = product;
        end
    end endgenerate

    // Sums of four products, of eight, of 32, then the row dot.
    integer t, p, l;
    reg signed [17:0] half_value;
    reg signed [20:0] quad_value;
    reg signed [15:0] product_value;
    always @(posedge clk) begin
        s1_weights <= in_data;                    // s1_valid says if it counts
        x_weights <= s1_weights;
        x_act_bus <= s1_act_bus;
        w_weights <= x_weights;
        w_act_bus <= x_act_bus;
        for (t = 0; t < MAX_TOKENS; t = t + 1) begin
            for (p = 0; p < 2*PARTS; p = p + 1) begin
                half_value = 0;
                for (l = 0; l < 4; l = l + 1) begin
                    product_value = product_bus[16*(t*DATA_BYTES + 4*p + l) +: 16];
                    half_value = half_value + product_value;
                end
                half_sum[t][p] <= half_value;
            end
            for (p = 0; p < PARTS; p = p + 1)
                group_sum[t][p] <= half_sum[t][2*p] + half_sum[t][2*p+1];
            for (p = 0; p < QUADS; p = p + 1) begin
                quad_value = 0;
                for (l = 0; l < 4; l = l + 1)
                    if (4*p + l < PARTS)
                        quad_value = quad_value + group_sum[t][4*p + l];
                quad_sum[t][p] <= quad_value;
            end
        end
    end

    reg signed [31:0] dot_total [0:MAX_TOKENS-1];
    always @* begin
        for (t = 0; t < MAX_TOKENS; t = t + 1) begin
            dot_total[t] = 0;
            for (p = 0; p < QUADS; p = p + 1)
                dot_total[t] = dot_total[t] + quad_sum[t][p];
        end
    end

    always @(posedge clk) begin
        if (reset || abort || start) begin
            s1_valid <= 0;
            x_valid <= 0;
            w_valid <= 0;
            m_valid <= 0;
            h_valid <= 0;
            g_valid <= 0;
            r_valid <= 0;
            s2_valid <= 0;
        end else if (state == STREAM) begin
            s1_valid <= accept_row;
            x_valid <= s1_valid;
            w_valid <= x_valid;
            m_valid <= w_valid;
            h_valid <= m_valid;
            g_valid <= h_valid;
            r_valid <= g_valid;
            s2_valid <= r_valid;
        end
        if (state == STREAM) begin
            {x_last, x_row, x_scale} <= {s1_last, s1_row, s1_scale};
            {w_last, w_row, w_scale} <= {x_last, x_row, x_scale};
            {m_last, m_row, m_scale} <= {w_last, w_row, w_scale};
            {h_last, h_row, h_scale} <= {m_last, m_row, m_scale};
            {g_last, g_row, g_scale} <= {h_last, h_row, h_scale};
            {r_last, r_row, r_scale} <= {g_last, g_row, g_scale};
            {s2_last, s2_row, s2_scale} <= {r_last, r_row, r_scale};
            for (t = 0; t < MAX_TOKENS; t = t + 1)
                s2_dot[t] <= dot_total[t];
        end
    end

    always @(posedge clk) begin
        if (flush_drain) begin
            d0_valid <= 0;
            d1_valid <= 0;
            de_valid <= 0;
            dm_valid <= 0;
            dn_valid <= 0;
            d2_valid <= 0;
            dr_valid <= 0;
            d3_valid <= 0;
        end else begin
            d0_valid <= drain;
            d1_valid <= d0_valid;
            de_valid <= d1_valid;
            dm_valid <= de_valid;
            dn_valid <= dm_valid;
            d2_valid <= dn_valid;
            dr_valid <= d2_valid;
            d3_valid <= dr_valid;
        end
        d0_raw <= result[result_head][drain_token];
        d0_scale <= result_scale[result_head];
        d0_address <= token_base[drain_token] + result_row[result_head];
        d0_token <= drain_token;
        d0_bad <= result_scale[result_head][31];
        d1_raw <= d0_raw;
        d1_product <= d0_raw * $signed({33'd0, d0_scale[30:0]});
        d1_address <= d0_address;
        d1_token <= d0_token;
        d1_bad <= d0_bad;
        de_raw <= d1_raw;
        de_product <= d1_product;
        de_step <= step[d1_token];
        de_address <= d1_address;
        de_bad <= d1_bad;
        dm_raw <= de_raw;
        dm_low <= de_product * $signed({1'b0, de_step[15:0]});
        dm_high <= de_product * $signed({1'b0, de_step[30:16]});
        dm_address <= de_address;
        dm_bad <= de_bad || de_step[31] || de_step == 0;
        dn_raw <= dm_raw;
        dn_low <= dm_low;
        dn_high <= dm_high;
        dn_address <= dm_address;
        dn_bad <= dm_bad;
        d2_raw <= dn_raw;
        d2_product <= 95'(dn_low) + (95'(dn_high) <<< 16);
        d2_address <= dn_address;
        d2_bad <= dn_bad;
        dr_raw <= d2_raw;
        dr_address <= d2_address;
        dr_bad <= d2_bad;
        dr_negative <= d2_product[94];
        dr_rounded <= d2_half[94:30];
        d3_address <= dr_address;
        d3_value <= scale_mode ? dr_value : dr_raw;
        d3_invalid <= scale_mode && (dr_bad || dr_out_of_range);
    end

`ifndef SYNTHESIS
    // Simulation-only guard: a result row must never overwrite an undrained one.
    always @(posedge clk)
        if (!reset && state == STREAM && s2_valid && s2_last &&
            result_count == RESULT_DEPTH && !(drain && drain_last))
            $fatal(1, "stream_gemv result queue overflow");
`endif

    // ----- Control -----
    always @(posedge clk) begin
        if (reset || abort) begin
            state <= IDLE;
            done <= 0;
            error <= 0;
            header_expected <= 0;
            result_count <= 0;
            result_head <= 0;
            result_tail <= 0;
            drain_token <= 0;
            beats_left <= 0;
            outputs_left <= 0;
            setup <= 0;
        end else begin
            done <= 0;
            case (state)
                // A zero-sized request completes at once instead of hanging.
                IDLE: if (start && (rows == 0 || columns == 0 || tokens == 0))
                    done <= 1;
                else if (start) begin
                    error <= 0;
                    scale_mode <= scaled;
                    step_addr <= step_base;
                    step_index <= 0;
                    header_expected <= scaled;
                    group_row <= 0;
                    act_base <= activation;
                    row_count <= rows;
                    column_count <= columns;
                    stride <= (columns + 16'd3) >> 2;
                    token_count <= tokens;
                    row_beats <= (columns + DATA_BYTES - 1) / DATA_BYTES;
                    load_token <= 0;
                    load_word <= 0;
                    beat_index <= 0;
                    row_index <= 0;
                    result_count <= 0;
                    result_head <= 0;
                    result_tail <= 0;
                    drain_token <= 0;
                    out_base <= output_base;
                    for (t = 0; t < MAX_TOKENS; t = t + 1)
                        accumulator[t] <= 0;
                    state <= PRIME;
                end
                PRIME: state <= scale_mode ? STEP : LOAD;       // set-up below
                STEP: if (read_valid) begin
                    step[step_index] <= read_word;
                    if (step_index + 8'd1 == token_count) begin
                        step_index <= 0;
                        state <= LOAD;
                    end else
                        step_index <= step_index + 1'b1;
                end
                LOAD: if (read_valid) begin
                    if (load_last)
                        state <= FILL;
                    else if (load_word + 16'd1 == padded_words) begin
                        load_word <= 0;
                        load_token <= load_token + 1'b1;
                    end else
                        load_word <= load_word + 1'b1;
                end
                FILL: state <= STREAM;
                STREAM: begin
                    // a0: accept a beat and read the matching activation beat.
                    if (accept)
                        beats_left <= beats_left - 1;
                    if (accept_header) begin
                        for (t = 0; t < GROUP; t = t + 1)
                            group_scale[t] <= in_data[32*t +: 32];
                        header_expected <= 0;
                        group_row <= 0;
                    end
                    if (accept_row) begin
                        s1_scale <= group_scale[group_row];
                        s1_last <= accept_is_last;
                        s1_row <= row_index;
                        if (accept_is_last) begin
                            beat_index <= 0;
                            row_index <= row_index + 1'b1;
                            group_row <= group_row + 1'b1;
                            if (scale_mode && group_row + 16'd1 == GROUP && row_index + 16'd1 != row_count)
                                header_expected <= 1;
                        end else
                            beat_index <= beat_index + 1'b1;
                    end
                    // Accumulate; a finished row enters the result queue.
                    if (s2_valid) begin
                        if (s2_last) begin
                            for (t = 0; t < MAX_TOKENS; t = t + 1) begin
                                result[result_tail][t] <= accumulator[t] + s2_dot[t];
                                accumulator[t] <= 0;
                            end
                            result_row[result_tail] <= s2_row;
                            result_scale[result_tail] <= s2_scale;
                            result_tail <= result_tail + 1'b1;
                        end else
                            for (t = 0; t < MAX_TOKENS; t = t + 1)
                                accumulator[t] <= accumulator[t] + s2_dot[t];
                    end
                    // Pop one result word per cycle into the drain pipeline.
                    if (drain) begin
                        if (drain_last) begin
                            drain_token <= 0;
                            result_head <= result_head + 1'b1;
                        end else
                            drain_token <= drain_token + 1'b1;
                    end
                    result_count <= result_count +
                        (s2_valid && s2_last ? 1'b1 : 1'b0) -
                        (drain && drain_last ? 1'b1 : 1'b0);
                    // Completion and failure are decided where words are written.
                    if (drain_error) begin
                        error <= 1;
                        done <= 1;
                        state <= IDLE;
                    end else if (write_enable) begin
                        outputs_left <= outputs_left - 1'b1;
                        if (outputs_left == 1) begin
                            state <= IDLE;
                            done <= 1;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
            // The sizes of a request are derived in two stages from the captured
            // operands. STREAM, their only user, starts at least four cycles in.
            setup <= {setup[0], state == IDLE && start};
            if (setup[1]) begin
                beats_left <= weight_beats + header_beats;
                outputs_left <= output_words;
                for (t = 0; t < MAX_TOKENS; t = t + 1)
                    token_base[t] <= token_first[t];
            end
        end
        weight_beats <= row_count * row_beats;
        header_beats <= scale_mode ? 16'((17'(row_count) + GROUP - 1) / GROUP) : 16'd0;
        output_words <= row_count * token_count;
        for (t = 0; t < MAX_TOKENS; t = t + 1)
            token_first[t] <= 16'(out_base + t * row_count);
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && state == STREAM && setup != 0)
            $fatal(1, "stream_gemv reached STREAM before its sizes");
`endif
endmodule
