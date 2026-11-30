`timescale 1ns/1ps

// Word-oriented transformer operations. Four INT8 values occupy each word.
// The parent validates descriptor ranges before starting an operation.
module v2_transformer_ops #(parameter integer HEAD_DIM = 4) (
    input wire clk, reset, start,
    input wire [7:0] operation,
    input wire [15:0] source, destination, auxiliary, extra, count,
    output reg done, error,
    output reg [15:0] read_a, read_b, read_c,
    input wire [31:0] data_a, data_b, data_c,
    output reg write_enable,
    output reg [15:0] write_address,
    output reg [31:0] write_data
);
    localparam [7:0] EMBED = 3, RMS = 4, ROPE = 5, RESIDUAL = 6,
                     SWIGLU = 7, COPY = 8, ATTENTION = 9;
    localparam [3:0] IDLE = 0, EMBED_INDEX = 1, TRANSFORM = 2, SUM = 3,
                     ROOT = 4, ATT_START = 5, ATT_STREAM = 6, ATT_RESULT = 7,
                     ATT_GATHER = 8, ATT_WRITE = 9;
    localparam integer HEAD_WORDS = HEAD_DIM / 4;

    // Scale restoration uses wide intermediates and reports invalid metadata
    // or output overflow. One Q16 activation occupies one scratch word.
    wire signed [95:0] scaled_product = $signed(data_a) *
        $signed({1'b0, data_b}) * $signed({1'b0, data_c});
    wire [95:0] scaled_magnitude = scaled_product < 0 ? -scaled_product : scaled_product;
    wire [95:0] scaled_rounded = (scaled_magnitude + 96'd536870912) >> 30;
    wire scaled_invalid = data_b[31] || data_c[31] || data_c == 0 ||
        (scaled_product < 0 ? scaled_rounded > 96'd2147483648 : scaled_rounded > 96'd2147483647);
    wire [31:0] scaled_result = scaled_product < 0 ? -scaled_rounded[31:0] : scaled_rounded[31:0];

    reg [3:0] state;
    reg [7:0] op;
    reg [15:0] src, dst, aux, spare, length, index;
    reg [31:0] sum;
    reg [7:0] root, candidate_bit;
    wire [7:0] candidate = root | candidate_bit;
    wire [15:0] candidate_square = candidate * candidate;
    wire last = index == length - 1'b1;
    wire attention_ready, attention_done;
    wire [HEAD_DIM*8-1:0] attention_result;
    reg [HEAD_DIM*8-1:0] query, key, value, result_hold;
    integer head_word;
    wire [31:0] residual_result, swiglu_result, rope_result, rms_result;
    wire [15:0] sample_square [0:3];
    wire [17:0] word_square = {2'b0, sample_square[0]} + {2'b0, sample_square[1]}
                              + {2'b0, sample_square[2]} + {2'b0, sample_square[3]};

    function automatic [7:0] normalize;
        input signed [7:0] sample;
        input signed [15:0] gain;
        input [7:0] divisor;
        reg signed [31:0] product, result;
        begin
            product = sample * gain;
            if (product < 0)
                product = product - $signed({1'b0, divisor}) + 32'sd1;
            result = product / $signed({1'b0, divisor});
            if (result > 127)
                normalize = 8'h7f;
            else if (result < -128)
                normalize = 8'h80;
            else
                normalize = result[7:0];
        end
    endfunction

    genvar lane;
    generate for (lane = 0; lane < 4; lane = lane + 1) begin : bytes
        wire signed [7:0] sample = data_a[lane*8 +: 8];
        assign sample_square[lane] = sample * sample;
        int8_residual add (
            .a(sample), .b(data_b[lane*8 +: 8]), .y(residual_result[lane*8 +: 8])
        );
        int8_swiglu gate (
            .gate(sample), .up(data_b[lane*8 +: 8]), .y(swiglu_result[lane*8 +: 8])
        );
        wire [63:0] gains = {data_c, data_b};
        assign rms_result[lane*8 +: 8] =
            normalize(sample, gains[lane*16 +: 16], root == 0 ? 8'd1 : root);
    end endgenerate

    int8_rope rotate_low (
        .x0(data_a[7:0]), .x1(data_a[15:8]), .cos_q15(data_b[15:0]),
        .sin_q15(data_b[31:16]), .y0(rope_result[7:0]), .y1(rope_result[15:8])
    );
    int8_rope rotate_high (
        .x0(data_a[23:16]), .x1(data_a[31:24]), .cos_q15(data_c[15:0]),
        .sin_q15(data_c[31:16]), .y0(rope_result[23:16]), .y1(rope_result[31:24])
    );
    streaming_attention #(.DIM(HEAD_DIM)) attend (
        .clk(clk), .reset(reset), .start(state == ATT_START), .q(HEAD_WORDS == 1 ? data_a : query),
        .kv_valid(state == ATT_STREAM), .kv_ready(attention_ready), .kv_last(last),
        .causal_ok(1'b1), .k(HEAD_WORDS == 1 ? data_b : key),
        .v(HEAD_WORDS == 1 ? data_c : value), .busy(), .done(attention_done),
        .y(attention_result)
    );

    always @* begin
        read_a = src + index;
        read_b = aux + index;
        read_c = 0;
        write_address = dst + index;
        write_data = data_a;
        write_enable = state == TRANSFORM;

        if (state == EMBED_INDEX)
            read_a = aux;
        if (op == 8'd10) begin
            read_c = spare;
            write_data = scaled_result;
            write_enable = state == TRANSFORM && !scaled_invalid;
        end
        if (op == RMS) begin
            read_b = aux + 2 * index;
            read_c = read_b + 1'b1;
            write_data = rms_result;
        end
        if (op == ROPE) begin
            read_b = aux + 2 * (index % HEAD_WORDS);
            read_c = read_b + 1'b1;
            write_data = rope_result;
        end
        if (op == RESIDUAL)
            write_data = residual_result;
        if (op == SWIGLU)
            write_data = swiglu_result;
        if (op == ATTENTION) begin
            read_a = src + head_word;
            read_b = aux + HEAD_WORDS * index + head_word;
            read_c = spare + HEAD_WORDS * index + head_word;
            write_address = dst + head_word;
            write_data = HEAD_WORDS == 1 ? attention_result[31:0] :
                         result_hold[32*head_word +: 32];
            write_enable = HEAD_WORDS == 1 ? state == ATT_RESULT && attention_done :
                           state == ATT_WRITE;
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            done <= 0;
            error <= 0;
            op <= 0;
            src <= 0;
            dst <= 0;
            aux <= 0;
            spare <= 0;
            length <= 0;
            index <= 0;
            sum <= 0;
            root <= 0;
            candidate_bit <= 0;
            head_word <= 0;
            query <= 0;
            key <= 0;
            value <= 0;
            result_hold <= 0;
        end else begin
            done <= 0;
            case (state)
                IDLE: if (start) begin
                    op <= operation;
                    src <= source;
                    dst <= destination;
                    aux <= auxiliary;
                    spare <= extra;
                    length <= count;
                    index <= 0;
                    error <= 0;
                    case (operation)
                        EMBED: state <= EMBED_INDEX;
                        RMS: begin
                            sum <= 0;
                            state <= SUM;
                        end
                        ATTENTION: begin
                            head_word <= 0;
                            state <= ATT_START;
                        end
                        default: state <= TRANSFORM;
                    endcase
                end
                EMBED_INDEX: begin
                    if (data_a >= {16'b0, spare}) begin
                        error <= 1;
                        done <= 1;
                        state <= IDLE;
                    end else begin
                        src <= src + data_a[15:0] * length;
                        state <= TRANSFORM;
                    end
                end
                SUM: begin
                    sum <= sum + {14'b0, word_square};
                    if (last) begin
                        root <= 0;
                        candidate_bit <= 8'd128;
                        state <= ROOT;
                    end else
                        index <= index + 1'b1;
                end
                ROOT: begin
                    if ({18'b0, candidate_square} * ({18'b0, length} << 2) <= {2'b0, sum})
                        root <= candidate;
                    candidate_bit <= candidate_bit >> 1;
                    if (candidate_bit == 1) begin
                        index <= 0;
                        state <= TRANSFORM;
                    end
                end
                TRANSFORM: if (op == 8'd10 && scaled_invalid) begin
                    error <= 1;
                    done <= 1;
                    state <= IDLE;
                end else if (last) begin
                    done <= 1;
                    state <= IDLE;
                end else
                    index <= index + 1'b1;
                ATT_START: state <= HEAD_WORDS == 1 ? ATT_STREAM : ATT_GATHER;
                ATT_GATHER: begin
                    query[32*head_word +: 32] <= data_a;
                    key[32*head_word +: 32] <= data_b;
                    value[32*head_word +: 32] <= data_c;
                    if (head_word == HEAD_WORDS - 1) begin
                        head_word <= 0;
                        state <= ATT_STREAM;
                    end else
                        head_word <= head_word + 1;
                end
                ATT_STREAM: if (attention_ready) begin
                    if (last)
                        state <= ATT_RESULT;
                    else begin
                        index <= index + 1'b1;
                        if (HEAD_WORDS != 1)
                            state <= ATT_GATHER;
                    end
                end
                ATT_RESULT: if (attention_done) begin
                    if (HEAD_WORDS == 1) begin
                        done <= 1;
                        state <= IDLE;
                    end else begin
                        result_hold <= attention_result;
                        state <= ATT_WRITE;
                    end
                end
                ATT_WRITE: begin
                    if (head_word == HEAD_WORDS - 1) begin
                        done <= 1;
                        state <= IDLE;
                    end else
                        head_word <= head_word + 1;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
