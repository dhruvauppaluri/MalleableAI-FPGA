`timescale 1ns/1ps

// Q16 transformer operations. Scratch reads are combinational.
//
// VLANES consecutive words arrive on the a and b read ports (lane i reads
// read_a + i). The division-free hot loops retire VLANES elements per clock:
// the quantisation max scan, the RMS sum of squares, residual adds, and the
// attention dot products and value accumulation (min(VLANES, HEAD_DIM)
// head elements). States that divide by a per-vector value (packing,
// RMS scaling, SwiGLU, attention output) and RoPE retire one element per
// clock. Results are identical for every VLANES.
module v2_scaled_ops #(parameter integer HEAD_DIM = 8, parameter integer VLANES = 1) (
    input wire clk, reset, start,
    input wire [7:0] operation,
    input wire [15:0] source, destination, auxiliary, extra, count, table_base,
    output reg done, error,
    output reg [15:0] read_a, read_b, read_c,
    input wire [32*VLANES-1:0] data_a_lanes, data_b_lanes,
    input wire [31:0] data_c,
    output reg write_enable,
    output reg [15:0] write_address,
    output reg [32*VLANES-1:0] write_data_lanes,
    output reg [VLANES-1:0] write_mask
);
    localparam integer ATT_LANES = VLANES < HEAD_DIM ? VLANES : HEAD_DIM;
    wire [31:0] data_a = data_a_lanes[31:0];
    wire [31:0] data_b = data_b_lanes[31:0];
    reg [31:0] write_data;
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
    wire vector_last = {1'b0, index} + VLANES >= {1'b0, length};
    wire last_lane = {1'b0, lane_offset} + ATT_LANES >= HEAD_DIM;
    wire attention_last_lane = last_lane;

    // Per-lane views for the vectorised states.
    integer vl;
    reg [VLANES-1:0] lane_valid;
    reg [31:0] lane_abs_max;
    reg signed [95:0] lane_square_sum, lane_dot;
    reg signed [95:0] lane_sum [0:VLANES-1];
    reg lane_overflow;
    always @* begin
        lane_abs_max = 0;
        lane_square_sum = 0;
        lane_dot = 0;
        lane_overflow = 0;
        for (vl = 0; vl < VLANES; vl = vl + 1) begin
            lane_valid[vl] = {16'd0, index} + vl < {16'd0, length};
            lane_sum[vl] = $signed({{64{data_a_lanes[32*vl+31]}}, data_a_lanes[32*vl +: 32]}) +
                           $signed({{64{data_b_lanes[32*vl+31]}}, data_b_lanes[32*vl +: 32]});
            if (lane_valid[vl]) begin
                if ((data_a_lanes[32*vl+31] ? -data_a_lanes[32*vl +: 32] : data_a_lanes[32*vl +: 32]) > lane_abs_max)
                    lane_abs_max = data_a_lanes[32*vl+31] ? -data_a_lanes[32*vl +: 32] : data_a_lanes[32*vl +: 32];
                lane_square_sum = lane_square_sum +
                    $signed({{64{data_a_lanes[32*vl+31]}}, data_a_lanes[32*vl +: 32]}) *
                    $signed({{64{data_a_lanes[32*vl+31]}}, data_a_lanes[32*vl +: 32]});
                if (lane_sum[vl] > 96'sd2147483647 || lane_sum[vl] < -96'sd2147483648)
                    lane_overflow = 1;
            end
            if (vl < ATT_LANES)
                lane_dot = lane_dot +
                    $signed({{64{data_a_lanes[32*vl+31]}}, data_a_lanes[32*vl +: 32]}) *
                    $signed({{64{data_b_lanes[32*vl+31]}}, data_b_lanes[32*vl +: 32]});
        end
    end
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
        write_mask = 1;
        write_data_lanes = 0;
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
                write_enable = 1;
                write_mask = lane_valid;
                invalid = lane_overflow;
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
        if (write_enable && state != ADD_WRITE &&
            (result > 96'sd2147483647 || result < -96'sd2147483648))
            invalid = 1;
        if (state == ADD_WRITE)
            for (vl = 0; vl < VLANES; vl = vl + 1)
                write_data_lanes[32*vl +: 32] = lane_sum[vl][31:0];
        else
            write_data_lanes[31:0] = write_data;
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
                    if (lane_abs_max > maximum)
                        maximum <= lane_abs_max;
                    if (vector_last) begin
                        index <= 0;
                        state <= QSTEP;
                    end else
                        index <= index + VLANES[15:0];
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
                    sum <= sum + lane_square_sum;
                    if (vector_last) begin
                        index <= 0;
                        state <= RMS_MEAN;
                    end else
                        index <= index + VLANES[15:0];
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
                ADD_WRITE: begin
                    if (vector_last) begin
                        done <= 1;
                        state <= IDLE;
                    end else
                        index <= index + VLANES[15:0];
                end
                RMS_WRITE, GLU_WRITE: begin
                    if (last) begin
                        done <= 1;
                        state <= IDLE;
                    end else
                        index <= index + 1'b1;
                end
                ATT_DOT: begin
                    sum <= sum + lane_dot;
                    if (attention_last_lane) begin
                        lane <= 0;
                        state <= ATT_SCORE;
                    end else
                        lane <= lane + LANE_BITS'(ATT_LANES);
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
                    for (vl = 0; vl < ATT_LANES; vl = vl + 1)
                        weighted[lane_offset + vl] <= weighted[lane_offset + vl] +
                            75'($signed({{64{data_b_lanes[32*vl+31]}}, data_b_lanes[32*vl +: 32]}) *
                                $signed({1'b0, probability}));
                    if (attention_last_lane) begin
                        lane <= 0;
                        if (last)
                            state <= ATT_WRITE;
                        else begin
                            index <= index + 1'b1;
                            state <= ATT_DOT;
                        end
                    end else
                        lane <= lane + LANE_BITS'(ATT_LANES);
                end
                ATT_WRITE: begin
                    if (lane == LANE_BITS'(HEAD_DIM - 1)) begin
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
