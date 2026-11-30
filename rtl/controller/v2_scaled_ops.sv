`timescale 1ns/1ps

// Q16 transformer operations. Scratch reads are combinational. Each vector
// state retires one element per clock, except for the explicitly split phases.
module v2_scaled_ops #(parameter integer HEAD_DIM = 8) (
    input wire clk, reset, start,
    input wire [7:0] operation,
    input wire [15:0] source, destination, auxiliary, extra, count, table_base,
    output reg done, error,
    output reg [15:0] read_a, read_b, read_c,
    input wire [31:0] data_a, data_b, data_c,
    output reg write_enable,
    output reg [15:0] write_address,
    output reg [31:0] write_data
);
    localparam [7:0] QUANTIZE = 11, RMS = 12, ROPE = 13, RESIDUAL = 14, SWIGLU = 15;
    localparam [4:0] IDLE = 0, QMAX = 1, QSTEP = 2, QPACK = 3, RMS_SUM = 4,
                     RMS_MEAN = 5, RMS_ROOT = 6, RMS_WRITE = 7, ROPE_WRITE = 8,
                     ADD_WRITE = 9, ROPE_FIRST = 10, GLU_WRITE = 11,
                     ATT_DOT = 12, ATT_SCORE = 13, ATT_EXP = 14,
                     ATT_ACCUM = 15, ATT_WRITE = 16;
    localparam signed [95:0] Q16 = 96'sd65536;
    localparam signed [95:0] Q30 = 96'sd1073741824;
    localparam signed [95:0] ATT_SCALE = HEAD_DIM == 4 ? 96'sd536870912 : 96'sd379625062;
    localparam integer LANE_BITS = $clog2(HEAD_DIM);
    localparam [15:0] HEAD_SIZE = 16'(HEAD_DIM);
    localparam [15:0] PAIRS = 16'(HEAD_DIM / 2);

    reg [4:0] state;
    reg [15:0] src, dst, aux, spare, table_addr, length, index;
    reg [LANE_BITS-1:0] lane;
    wire [15:0] lane_offset = {{(16-LANE_BITS){1'b0}}, lane};
    reg [31:0] maximum, step_size, packed_word;
    reg [63:0] mean_square;
    reg [31:0] root, root_bit;
    reg signed [95:0] sum, max_score, score_hold;
    reg attention_second_pass;
    reg [42:0] total_probability;
    reg [31:0] probability;
    reg signed [74:0] weighted [0:HEAD_DIM-1];

    wire last = index == length - 1'b1;
    wire last_lane = lane == LANE_BITS'(HEAD_DIM - 1);
    wire signed [95:0] a = {{64{data_a[31]}}, data_a};
    wire signed [95:0] b = {{64{data_b[31]}}, data_b};
    wire signed [95:0] c = {{64{data_c[31]}}, data_c};
    wire [31:0] abs_a = data_a[31] ? -data_a : data_a;
    wire [31:0] root_candidate = root | root_bit;
    wire [63:0] root_square = root_candidate * root_candidate;
    wire [31:0] accepted_root = root_square <= mean_square ? root_candidate : root;
    wire [15:0] rope_pair = (index % HEAD_SIZE) >> 1;
    wire [31:0] next_step = (maximum + 32'd126) / 32'd127;

    function automatic signed [95:0] rounded;
        input signed [95:0] numerator;
        input [95:0] divisor;
        reg [95:0] magnitude, quotient;
        begin
            magnitude = numerator[95] ? -numerator : numerator;
            quotient = (magnitude + (divisor >> 1)) / divisor;
            rounded = numerator[95] ? -quotient : quotient;
        end
    endfunction

    function automatic [15:0] exponential_index;
        input [95:0] distance;
        reg [95:0] bin;
        begin
            bin = (distance + 96'd128) >> 8;
            exponential_index = bin > 4096 ? 16'd4096 : bin[15:0];
        end
    endfunction

    wire [95:0] sigmoid_divisor = Q30 + {64'd0, data_c};
    wire signed [95:0] positive_sigmoid = rounded(Q30 * Q16, sigmoid_divisor);
    wire signed [95:0] sigmoid = data_a[31] ? Q16 - positive_sigmoid : positive_sigmoid;
    wire signed [95:0] normalized_score = rounded(rounded(sum, Q16) * ATT_SCALE, Q30);
    wire [7:0] quantized = 8'(rounded(a, {64'd0, step_size}));
    wire [31:0] packed_next = packed_word | ({24'd0, quantized} << (8 * index[1:0]));
    wire [63:0] averaged_square = 64'($unsigned(sum) / {80'd0, length});
    reg signed [95:0] result;
    reg invalid;

    reg [15:0] base_read_c;
    always @* begin
        read_a = src + index;
        read_b = aux + index;
        base_read_c = spare;
        case (state)
            ROPE_FIRST, ROPE_WRITE: begin
                read_a = src + (index & 16'hfffe);
                read_b = read_a + 1'b1;
                base_read_c = aux + rope_pair +
                         ((index[0] == (state == ROPE_FIRST)) ? PAIRS : 16'd0);
            end
            ATT_DOT: begin
                read_a = src + lane_offset;
                read_b = aux + index * HEAD_SIZE + lane_offset;
            end
            ATT_EXP: base_read_c = table_addr + exponential_index(max_score - score_hold);
            ATT_ACCUM: read_b = spare + index * HEAD_SIZE + lane_offset;
            default: begin end
        endcase
    end

    always @*
        read_c = state == GLU_WRITE ? spare + exponential_index({64'd0, abs_a}) : base_read_c;

    always @* begin
        write_address = dst + index;
        result = 0;
        invalid = 0;
        write_enable = 0;
        case (state)
            QSTEP: begin
                write_address = aux;
                result = $signed({64'd0, next_step == 0 ? 32'd1 : next_step});
                write_enable = 1;
            end
            QPACK: begin
                write_address = dst + (index >> 2);
                result = $signed({{64{packed_next[31]}}, packed_next});
                write_enable = index[1:0] == 2'd3 || last;
            end
            RMS_WRITE: begin
                result = rounded(a * b, {64'd0, root == 0 ? 32'd1 : root});
                write_enable = 1;
            end
            ROPE_WRITE: begin
                result = rounded(index[0] ? sum + b*c : sum - b*c, Q30);
                write_enable = 1;
            end
            ADD_WRITE: begin
                result = a + b;
                write_enable = 1;
            end
            GLU_WRITE: begin
                result = rounded(rounded(a * sigmoid, Q16) * b, Q16);
                invalid = data_c > 32'd1073741824;
                write_enable = 1;
            end
            ATT_EXP: invalid = data_c == 0 || data_c > 32'd1073741824;
            ATT_WRITE: begin
                write_address = dst + lane_offset;
                result = rounded({{21{weighted[lane][74]}}, weighted[lane]}, {53'd0, total_probability});
                write_enable = 1;
            end
            default: begin end
        endcase
        write_data = result[31:0];
        if (write_enable && (result > 96'sd2147483647 || result < -96'sd2147483648))
            invalid = 1;
        if (invalid)
            write_enable = 0;
    end

    integer element;
    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            done <= 0;
            error <= 0;
            src <= 0;
            dst <= 0;
            aux <= 0;
            spare <= 0;
            table_addr <= 0;
            length <= 0;
            index <= 0;
            lane <= 0;
            maximum <= 0;
            step_size <= 0;
            packed_word <= 0;
            mean_square <= 0;
            root <= 0;
            root_bit <= 0;
            sum <= 0;
            max_score <= 0;
            score_hold <= 0;
            attention_second_pass <= 0;
            total_probability <= 0;
            probability <= 0;
            for (element = 0; element < HEAD_DIM; element = element + 1)
                weighted[element] <= 0;
        end else begin
            done <= 0;
            if (invalid) begin
                error <= 1;
                done <= 1;
                state <= IDLE;
            end else case (state)
                IDLE: if (start) begin
                    error <= 0;
                    src <= source;
                    dst <= destination;
                    aux <= auxiliary;
                    spare <= extra;
                    table_addr <= table_base;
                    length <= count;
                    index <= 0;
                    lane <= 0;
                    sum <= 0;
                    root <= 0;
                    root_bit <= 0;
                    case (operation)
                        QUANTIZE: begin
                            maximum <= 0;
                            packed_word <= 0;
                            state <= QMAX;
                        end
                        RMS: state <= RMS_SUM;
                        ROPE: state <= ROPE_FIRST;
                        RESIDUAL: state <= ADD_WRITE;
                        SWIGLU: state <= GLU_WRITE;
                        default: begin
                            attention_second_pass <= 0;
                            total_probability <= 0;
                            for (element = 0; element < HEAD_DIM; element = element + 1)
                                weighted[element] <= 0;
                            state <= ATT_DOT;
                        end
                    endcase
                end
                QMAX: begin
                    if (abs_a > maximum)
                        maximum <= abs_a;
                    if (last) begin
                        index <= 0;
                        state <= QSTEP;
                    end else
                        index <= index + 1'b1;
                end
                QSTEP: begin
                    step_size <= next_step == 0 ? 32'd1 : next_step;
                    state <= QPACK;
                end
                QPACK: begin
                    packed_word <= write_enable ? 32'd0 : packed_next;
                    if (last) begin
                        done <= 1;
                        state <= IDLE;
                    end else
                        index <= index + 1'b1;
                end
                RMS_SUM: begin
                    sum <= sum + a*a;
                    if (last) begin
                        index <= 0;
                        state <= RMS_MEAN;
                    end else
                        index <= index + 1'b1;
                end
                RMS_MEAN: begin
                    mean_square <= averaged_square + {32'd0, data_c};
                    root_bit <= 32'h80000000;
                    state <= RMS_ROOT;
                end
                RMS_ROOT: begin
                    root <= accepted_root;
                    root_bit <= root_bit >> 1;
                    if (root_bit == 1)
                        state <= RMS_WRITE;
                end
                ROPE_FIRST: begin
                    // Three read ports hold the first product while the next
                    // cycle reads the other coefficient of the interleaved pair.
                    sum <= a*c;
                    state <= ROPE_WRITE;
                end
                ROPE_WRITE: begin
                    if (last) begin
                        done <= 1;
                        state <= IDLE;
                    end else begin
                        index <= index + 1'b1;
                        state <= ROPE_FIRST;
                    end
                end
                RMS_WRITE, ADD_WRITE, GLU_WRITE: begin
                    if (last) begin
                        done <= 1;
                        state <= IDLE;
                    end else
                        index <= index + 1'b1;
                end
                ATT_DOT: begin
                    sum <= sum + a*b;
                    if (last_lane) begin
                        lane <= 0;
                        state <= ATT_SCORE;
                    end else
                        lane <= lane + 1'b1;
                end
                ATT_SCORE: begin
                    sum <= 0;
                    if (attention_second_pass) begin
                        score_hold <= normalized_score;
                        state <= ATT_EXP;
                    end else begin
                        if (index == 0 || normalized_score > max_score)
                            max_score <= normalized_score;
                        if (last) begin
                            index <= 0;
                            attention_second_pass <= 1;
                        end else
                            index <= index + 1'b1;
                        state <= ATT_DOT;
                    end
                end
                ATT_EXP: begin
                    probability <= data_c;
                    total_probability <= total_probability + {11'd0, data_c};
                    state <= ATT_ACCUM;
                end
                ATT_ACCUM: begin
                    weighted[lane] <= weighted[lane] + 75'(b * $signed({1'b0, probability}));
                    if (last_lane) begin
                        lane <= 0;
                        if (last)
                            state <= ATT_WRITE;
                        else begin
                            index <= index + 1'b1;
                            state <= ATT_DOT;
                        end
                    end else
                        lane <= lane + 1'b1;
                end
                ATT_WRITE: begin
                    if (last_lane) begin
                        done <= 1;
                        state <= IDLE;
                    end else
                        lane <= lane + 1'b1;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
