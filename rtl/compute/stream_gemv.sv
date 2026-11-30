`timescale 1ns/1ps

// Weight-streaming signed INT8 GEMV/GEMM.
//
// Weights arrive row-major from a wide stream, one DATA_BYTES-byte beat per
// cycle, each row padded with zeros to whole beats. Every beat is broadcast
// to `tokens` packed INT8 activation vectors held in a synchronous-read
// buffer, so one pass over the weights serves up to MAX_TOKENS inputs. Lanes
// equal stream bytes: compute width tracks memory width instead of adding
// columns that each need their own weight stream.
//
// Activations are read from scratch at `activation + token * stride`, where
// stride = ceil(columns / 4) packed words. Exact INT32 results are written to
// `output + token * rows + row`, the layout of the existing GEMM command.
// Accumulation is exact: |sum| <= 65535 * 128 * 128 < 2^31.
module stream_gemv #(
    parameter integer DATA_BYTES = 32,
    parameter integer MAX_TOKENS = 4,
    parameter integer MAX_COLUMNS = 4096,
    parameter integer RESULT_DEPTH = 4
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
    output reg done,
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
    localparam [1:0] IDLE = 0, LOAD = 1, STREAM = 2;

    reg [1:0] state;
    reg [15:0] act_base, out_base, row_count, column_count, stride;
    reg [7:0] token_count;
    reg [15:0] row_beats;


    // LOAD walks every word of every token's padded activation row.
    reg [7:0] load_token;
    reg [15:0] load_word;
    wire [15:0] padded_words = row_beats * WORDS_PER_BEAT;
    wire load_valid_word = load_word < stride;
    wire [15:0] load_source = act_base + load_token * stride + load_word;
    assign read_address = load_source;
    wire [1:0] tail_bytes = column_count[1:0];
    wire partial_word = load_word + 16'd1 == stride && tail_bytes != 0;
    wire [31:0] byte_mask = !load_valid_word ? 32'd0 :
                            !partial_word ? 32'hffffffff :
                            tail_bytes == 2'd1 ? 32'h000000ff :
                            tail_bytes == 2'd2 ? 32'h0000ffff : 32'h00ffffff;
    wire [31:0] load_value = read_data & byte_mask;
    wire load_last = load_word + 16'd1 == padded_words && load_token + 8'd1 == token_count;

    // Stream pipeline: accept (S0) -> buffer read (S1) -> dot (S2) -> accumulate.
    reg [15:0] beat_index, row_index, emitted_rows;
    reg [31:0] beats_left;
    reg s1_valid, s1_last;
    reg [15:0] s1_row;
    reg [8*DATA_BYTES-1:0] s1_weights;
    reg [8*DATA_BYTES-1:0] s1_act [0:MAX_TOKENS-1];
    reg s2_valid, s2_last;
    reg [15:0] s2_row;
    reg signed [31:0] s2_dot [0:MAX_TOKENS-1];
    reg signed [31:0] accumulator [0:MAX_TOKENS-1];

    // Completed rows wait in a small queue and drain one word per cycle.
    reg signed [31:0] result [0:RESULT_DEPTH-1][0:MAX_TOKENS-1];
    reg [15:0] result_row [0:RESULT_DEPTH-1];
    reg [$clog2(RESULT_DEPTH):0] result_count;
    reg [$clog2(RESULT_DEPTH)-1:0] result_head, result_tail;
    reg [7:0] drain_token;
    wire [1:0] lasts_in_flight = (s1_valid && s1_last ? 2'd1 : 2'd0) +
                                 (s2_valid && s2_last ? 2'd1 : 2'd0);
    wire accept_is_last = beat_index + 16'd1 == row_beats;
    wire queue_room = result_count + lasts_in_flight < RESULT_DEPTH;
    assign in_ready = state == STREAM && beats_left != 0 && (!accept_is_last || queue_room);
    wire accept = in_valid && in_ready;
    assign stalled = state == STREAM && beats_left != 0 && !in_valid;

    assign write_enable = state == STREAM && result_count != 0;
    assign write_address = out_base + drain_token * row_count + result_row[result_head];
    assign write_data = result[result_head][drain_token];
    wire drain_last = drain_token + 8'd1 == token_count;

    assign busy = state != IDLE;

    integer t, lane;
    reg signed [31:0] dot_value [0:MAX_TOKENS-1];
    always @* begin
        for (t = 0; t < MAX_TOKENS; t = t + 1) begin
            dot_value[t] = 0;
            for (lane = 0; lane < DATA_BYTES; lane = lane + 1)
                dot_value[t] = dot_value[t] +
                    $signed(s1_weights[8*lane +: 8]) * $signed(s1_act[t][8*lane +: 8]);
        end
    end

    // One simple dual-port activation buffer per token: 32-bit sub-word
    // writes during LOAD, one registered wide read per accepted beat. Each
    // maps to a block RAM (or UltraRAM) with byte enables.
    genvar token_buffer;
    generate for (token_buffer = 0; token_buffer < MAX_TOKENS; token_buffer = token_buffer + 1) begin : activation_bank
        reg [8*DATA_BYTES-1:0] bank [0:MAX_BEATS-1];
        always @(posedge clk) begin
            if (state == LOAD && load_token == token_buffer)
                bank[load_word / WORDS_PER_BEAT][32*(load_word % WORDS_PER_BEAT) +: 32] <= load_value;
            if (accept)
                s1_act[token_buffer] <= bank[beat_index];
        end
    end endgenerate

    always @(posedge clk) begin
        if (reset || abort) begin
            state <= IDLE;
            done <= 0;
            s1_valid <= 0;
            s2_valid <= 0;
            result_count <= 0;
            result_head <= 0;
            result_tail <= 0;
            drain_token <= 0;
            beats_left <= 0;
            emitted_rows <= 0;
        end else begin
            done <= 0;
            case (state)
                // A zero-sized request completes at once instead of hanging.
                IDLE: if (start && (rows == 0 || columns == 0 || tokens == 0))
                    done <= 1;
                else if (start) begin
                    act_base <= activation;
                    out_base <= output_base;
                    row_count <= rows;
                    column_count <= columns;
                    stride <= (columns + 16'd3) >> 2;
                    token_count <= tokens;
                    row_beats <= (columns + DATA_BYTES - 1) / DATA_BYTES;
                    beats_left <= rows * ((columns + DATA_BYTES - 1) / DATA_BYTES);
                    load_token <= 0;
                    load_word <= 0;
                    beat_index <= 0;
                    row_index <= 0;
                    emitted_rows <= 0;
                    for (t = 0; t < MAX_TOKENS; t = t + 1)
                        accumulator[t] <= 0;
                    state <= LOAD;
                end
                LOAD: begin
                    if (load_last)
                        state <= STREAM;
                    else if (load_word + 16'd1 == padded_words) begin
                        load_word <= 0;
                        load_token <= load_token + 1'b1;
                    end else
                        load_word <= load_word + 1'b1;
                end
                STREAM: begin
                    // S0: accept a beat and read the matching activation beat.
                    s1_valid <= accept;
                    if (accept) begin
                        s1_weights <= in_data;
                        s1_last <= accept_is_last;
                        s1_row <= row_index;
                        beats_left <= beats_left - 1;
                        if (accept_is_last) begin
                            beat_index <= 0;
                            row_index <= row_index + 1'b1;
                        end else
                            beat_index <= beat_index + 1'b1;
                    end
                    // S1: multiply and reduce.
                    s2_valid <= s1_valid;
                    if (s1_valid) begin
                        s2_last <= s1_last;
                        s2_row <= s1_row;
                        for (t = 0; t < MAX_TOKENS; t = t + 1)
                            s2_dot[t] <= dot_value[t];
                    end
                    // S2: accumulate; a finished row enters the result queue.
                    if (s2_valid) begin
                        if (s2_last) begin
                            for (t = 0; t < MAX_TOKENS; t = t + 1) begin
                                result[result_tail][t] <= accumulator[t] + s2_dot[t];
                                accumulator[t] <= 0;
                            end
                            result_row[result_tail] <= s2_row;
                            result_tail <= result_tail + 1'b1;
                        end else
                            for (t = 0; t < MAX_TOKENS; t = t + 1)
                                accumulator[t] <= accumulator[t] + s2_dot[t];
                    end
                    // Drain one result word per cycle.
                    if (write_enable) begin
                        if (drain_last) begin
                            drain_token <= 0;
                            result_head <= result_head + 1'b1;
                            emitted_rows <= emitted_rows + 1'b1;
                        end else
                            drain_token <= drain_token + 1'b1;
                    end
                    result_count <= result_count +
                        (s2_valid && s2_last ? 1'b1 : 1'b0) -
                        (write_enable && drain_last ? 1'b1 : 1'b0);
                    if (write_enable && drain_last && emitted_rows + 16'd1 == row_count) begin
                        state <= IDLE;
                        done <= 1;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
