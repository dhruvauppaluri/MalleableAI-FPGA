`timescale 1ns/1ps

// Q16 transformer operations (ADR-0012). Scratch reads are combinational.
//
// VLANES consecutive words arrive on the a and b read ports (lane i reads
// read_a + i). The division-free hot loops retire VLANES elements per clock:
// the quantisation max scan, the RMS sum of squares, residual adds, and the
// attention dot products and value accumulation (min(VLANES, HEAD_DIM)
// head elements).
//
// There is no combinational wide division. Every divide is exact and
// registered:
//   * constant powers of two (RoPE, attention scale) are rounding shifts;
//   * /127 in the quantisation step is a multiply by ceil(2^39 / 127)
//     (checked against all 2^32 inputs);
//   * RMS mean (once per vector) uses a sequential restoring divider;
//   * quantise (/step), RMS scaling (/root), the SwiGLU sigmoid and the
//     attention output (/sum of weights) use pipelined restoring dividers that
//     retire one element per clock after a short fill.
// A failing element (INT32 overflow, bad table value) stops the command: the
// elements before it have been written, the failing one and the rest have not.
// Results are identical for every VLANES.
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
    // QPACK, RMS_WRITE, GLU_WRITE and ATT_WRITE are pipelined "run" states:
    // elements are issued one per clock and written as the divider returns them.
    localparam [4:0] IDLE = 0, QMAX = 1, QSTEP = 2, QPACK = 3, RMS_SUM = 4,
                     RMS_MEAN = 5, RMS_ROOT = 6, RMS_WRITE = 7, ROPE_WRITE = 8,
                     ADD_WRITE = 9, ROPE_FIRST = 10, GLU_WRITE = 11,
                     ATT_DOT = 12, ATT_SCORE = 13, ATT_EXP = 14,
                     ATT_ACCUM = 15, ATT_WRITE = 16, RMS_MEAN_WAIT = 17, ATT_LOAD = 18;
    localparam signed [95:0] Q16 = 96'sd65536;
    localparam [31:0] Q30_U = 32'd1073741824;
    localparam signed [95:0] ATT_SCALE = HEAD_DIM == 4 ? 96'sd536870912 : 96'sd379625062;
    // ceil(2^39 / 127): floor(x / 127) == (x * RECIP127) >> 39 for every 32-bit x.
    localparam [32:0] RECIP127 = 33'd4328785937;
    localparam integer LANE_BITS = $clog2(HEAD_DIM);
    localparam [15:0] HEAD_SIZE = 16'(HEAD_DIM);
    localparam [15:0] PAIRS = 16'(HEAD_DIM / 2);

    reg [4:0] state;
    reg [15:0] src, dst, aux, spare, table_addr, length, index, out_index, elem_count;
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
    // Pass 1 stores every normalised score here so pass 2 does not recompute the
    // dot products. |score| < 2^53 for head dimensions up to 128, so 72 bits suffice.
    reg signed [71:0] score_memory [0:4095];
    wire signed [71:0] stored_score = score_memory[index[11:0]];

    wire last = index == length - 1'b1;
    wire vector_last = {1'b0, index} + VLANES >= {1'b0, length};
    wire last_lane = {1'b0, lane_offset} + ATT_LANES >= HEAD_DIM;
    wire attention_last_lane = last_lane;
    wire issue_done = index == elem_count;

    // ----- Per-lane views for the vectorised states -----
    integer vl;
    reg [VLANES-1:0] lane_valid;
    reg [31:0] lane_abs_max;
    reg signed [95:0] lane_square_sum, lane_dot;
    reg signed [95:0] lane_sum [0:VLANES-1];
    reg signed [63:0] lane_product;
    reg signed [31:0] lane_a, lane_b;
    reg lane_overflow;
    always @* begin
        lane_abs_max = 0;
        lane_square_sum = 0;
        lane_dot = 0;
        lane_overflow = 0;
        lane_product = 0;
        lane_a = 0;
        lane_b = 0;
        for (vl = 0; vl < VLANES; vl = vl + 1) begin
            lane_a = data_a_lanes[32*vl +: 32];
            lane_b = data_b_lanes[32*vl +: 32];
            lane_valid[vl] = {16'd0, index} + vl < {16'd0, length};
            lane_sum[vl] = {{64{lane_a[31]}}, lane_a} + {{64{lane_b[31]}}, lane_b};
            if (lane_valid[vl]) begin
                if ((lane_a[31] ? -lane_a : lane_a) > lane_abs_max)
                    lane_abs_max = lane_a[31] ? -lane_a : lane_a;
                lane_product = lane_a * lane_a;
                lane_square_sum = lane_square_sum + {{32{lane_product[63]}}, lane_product};
                if (lane_sum[vl] > 96'sd2147483647 || lane_sum[vl] < -96'sd2147483648)
                    lane_overflow = 1;
            end
            if (vl < ATT_LANES) begin
                lane_product = lane_a * lane_b;
                lane_dot = lane_dot + {{32{lane_product[63]}}, lane_product};
            end
        end
    end

    wire signed [31:0] sa = data_a;
    wire signed [31:0] sb = data_b;
    wire signed [31:0] sc = data_c;
    wire signed [63:0] lane_ropeproduct = sa * sc;
    wire [31:0] abs_a = data_a[31] ? -data_a : data_a;
    wire [31:0] root_candidate = root | root_bit;
    wire [63:0] root_square = root_candidate * root_candidate;
    wire [31:0] accepted_root = root_square <= mean_square ? root_candidate : root;
    wire [15:0] rope_pair = (index % HEAD_SIZE) >> 1;

    // floor((maximum + 126) / 127), exact by multiplication.
    wire [31:0] step_numerator = maximum + 32'd126;
    wire [64:0] step_product = step_numerator * RECIP127;
    wire [31:0] next_step = {6'd0, step_product[64:39]};

    // Round to nearest, ties away from zero: sign(n) * ((|n| + 2^(k-1)) >> k).
    function automatic signed [95:0] rshift_round;
        input signed [95:0] numerator;
        input integer k;
        reg [95:0] magnitude;
        begin
            magnitude = numerator[95] ? -numerator : numerator;
            magnitude = (magnitude + (96'd1 << (k - 1))) >> k;
            rshift_round = numerator[95] ? -magnitude : magnitude;
        end
    endfunction

    function automatic signed [71:0] rshift_round72;
        input signed [71:0] numerator;
        input integer k;
        reg [71:0] magnitude;
        begin
            magnitude = numerator[71] ? -numerator : numerator;
            magnitude = (magnitude + (72'd1 << (k - 1))) >> k;
            rshift_round72 = numerator[71] ? -magnitude : magnitude;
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

    // Attention score: round(round(dot / 2^16) * scale / 2^30). |dot| < 2^70
    // for head dimensions up to 128, so the first shift fits 72 bits.
    wire signed [71:0] score_q16 = rshift_round72(sum[71:0], 16);
    wire signed [95:0] normalized_score = rshift_round(score_q16 * ATT_SCALE, 30);
    wire signed [63:0] rope_product = sb * sc;
    wire signed [71:0] rope_term = {{8{rope_product[63]}}, rope_product};
    wire signed [71:0] rope_value = index[0] ? sum[71:0] + rope_term : sum[71:0] - rope_term;

    // ----- Pipelined dividers (one per divisor kind) -----
    reg flush;

    // Quantise: round(|a| / step), quotient 0..127.
    wire qd_valid = state == QPACK && !issue_done;
    wire [31:0] qd_num = abs_a + (step_size >> 1);
    wire qd_out_valid, qd_ovf, qd_side;
    wire [6:0] qd_q;
    div_pipe #(.NW(32), .DW(32), .QB(7), .SIDE(1), .CONST_DEN(1)) quantise_div (
        .clk(clk), .reset(reset), .flush(flush), .in_valid(qd_valid), .num(qd_num),
        .den(step_size), .in_side(data_a[31]), .out_valid(qd_out_valid), .quotient(qd_q),
        .overflow(qd_ovf), .out_side(qd_side));

    // RMS scaling: round(a * gain / root).
    wire signed [63:0] rd_product = sa * sb;
    wire rd_negative = rd_product[63];
    wire [63:0] rd_magnitude = rd_negative ? -rd_product : rd_product;
    wire [31:0] rd_divisor = root == 0 ? 32'd1 : root;
    wire rd_valid = state == RMS_WRITE && !issue_done;
    wire rd_out_valid, rd_ovf, rd_side;
    wire [31:0] rd_q;
    div_pipe #(.NW(64), .DW(32), .QB(32), .SIDE(1), .CONST_DEN(1)) rms_div (
        .clk(clk), .reset(reset), .flush(flush), .in_valid(rd_valid),
        .num(rd_magnitude + {32'd0, rd_divisor >> 1}), .den(rd_divisor),
        .in_side(rd_negative), .out_valid(rd_out_valid), .quotient(rd_q),
        .overflow(rd_ovf), .out_side(rd_side));

    // SwiGLU sigmoid: round(2^46 / (2^30 + exp)), exp read from the table.
    wire gd_bad = data_c > Q30_U;
    wire [31:0] gd_divisor = gd_bad ? Q30_U : Q30_U + data_c;
    wire gd_valid = state == GLU_WRITE && !issue_done;
    wire gd_out_valid, gd_ovf;
    wire [16:0] gd_q;
    wire [64:0] gd_side;
    div_pipe #(.NW(48), .DW(32), .QB(17), .SIDE(65), .CONST_DEN(0)) sigmoid_div (
        .clk(clk), .reset(reset), .flush(flush), .in_valid(gd_valid),
        .num(48'd70368744177664 + {16'd0, gd_divisor >> 1}), .den(gd_divisor),
        .in_side({gd_bad, data_a, data_b}), .out_valid(gd_out_valid), .quotient(gd_q),
        .overflow(gd_ovf), .out_side(gd_side));

    // SwiGLU post-pipeline: sigmoid, gate*sigmoid, round, *up, round.
    reg g1_valid, g1_bad;
    reg signed [49:0] g1_product;
    reg signed [31:0] g1_up;
    reg g2_valid, g2_bad;
    reg signed [33:0] g2_gated;
    reg signed [31:0] g2_up;
    reg g3_valid, g3_bad;
    reg signed [71:0] g3_product;
    wire signed [17:0] gd_sigmoid = gd_side[32+31] ? 18'sd65536 - $signed({1'b0, gd_q}) : $signed({1'b0, gd_q});

    // Attention output: round(sum(p*v) / sum(p)), one head element per issue.
    wire signed [74:0] ad_weight = weighted[index[LANE_BITS-1:0]];
    wire ad_negative = ad_weight[74];
    wire [74:0] ad_magnitude = ad_negative ? -ad_weight : ad_weight;
    wire [42:0] ad_divisor = total_probability == 0 ? 43'd1 : total_probability;
    wire ad_valid = state == ATT_WRITE && !issue_done;
    wire ad_out_valid, ad_ovf, ad_side;
    wire [32:0] ad_q;
    div_pipe #(.NW(76), .DW(43), .QB(33), .SIDE(1), .CONST_DEN(1)) attention_div (
        .clk(clk), .reset(reset), .flush(flush), .in_valid(ad_valid),
        .num({1'b0, ad_magnitude} + {33'd0, ad_divisor >> 1}), .den(ad_divisor),
        .in_side(ad_negative), .out_valid(ad_out_valid), .quotient(ad_q),
        .overflow(ad_ovf), .out_side(ad_side));

    // RMS_MEAN: floor(sum of squares / length), once per vector.
    wire ds_done, ds_overflow, ds_busy;
    wire [63:0] ds_quotient;
    div_seq #(.NW(80), .DW(16), .QB(64)) mean_div (
        .clk(clk), .reset(reset), .start(state == RMS_MEAN), .num(sum[79:0]), .den(length),
        .busy(ds_busy), .done(ds_done), .quotient(ds_quotient), .overflow(ds_overflow));

    // ----- Quantised output packing -----
    wire [7:0] q_value = qd_side ? -{1'b0, qd_q} : {1'b0, qd_q};
    wire [31:0] packed_next = packed_word | ({24'd0, q_value} << (8 * out_index[1:0]));
    wire out_last = out_index + 1'b1 == elem_count;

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
        write_address = dst + out_index;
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
                write_address = dst + (out_index >> 2);
                result = $signed({{64{packed_next[31]}}, packed_next});
                write_enable = qd_out_valid && (out_index[1:0] == 2'd3 || out_last);
                invalid = qd_out_valid && qd_ovf;
            end
            RMS_WRITE: begin
                result = rd_side ? -$signed({64'd0, rd_q}) : $signed({64'd0, rd_q});
                write_enable = rd_out_valid;
                invalid = rd_out_valid && rd_ovf;
            end
            ROPE_WRITE: begin
                result = rshift_round72(rope_value, 30);
                write_address = dst + index;
                write_enable = 1;
            end
            ADD_WRITE: begin
                write_address = dst + index;
                write_enable = 1;
                write_mask = lane_valid;
                invalid = lane_overflow;
            end
            GLU_WRITE: begin
                result = rshift_round72(g3_product, 16);
                write_enable = g3_valid;
                invalid = g3_valid && g3_bad;
            end
            ATT_EXP: invalid = data_c == 0 || data_c > Q30_U;
            ATT_WRITE: begin
                result = ad_side ? -$signed({63'd0, ad_q}) : $signed({63'd0, ad_q});
                write_enable = ad_out_valid;
                invalid = ad_out_valid && ad_ovf;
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
        flush = invalid;
    end

    // The run states consume one divider output per clock.
    wire output_fire = (state == QPACK && qd_out_valid) || (state == RMS_WRITE && rd_out_valid) ||
                       (state == GLU_WRITE && g3_valid) || (state == ATT_WRITE && ad_out_valid);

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
            out_index <= 0;
            elem_count <= 0;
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
            g1_valid <= 0;
            g2_valid <= 0;
            g3_valid <= 0;
            for (element = 0; element < HEAD_DIM; element = element + 1)
                weighted[element] <= 0;
        end else begin
            done <= 0;
            // SwiGLU post-pipeline registers advance every clock.
            g1_valid <= gd_out_valid && !flush;
            g1_bad <= gd_side[64] || gd_ovf;
            g1_product <= $signed(gd_side[32 +: 32]) * gd_sigmoid;
            g1_up <= gd_side[0 +: 32];
            g2_valid <= g1_valid && !flush;
            g2_bad <= g1_bad;
            g2_gated <= rshift_round72({{22{g1_product[49]}}, g1_product}, 16);
            g2_up <= g1_up;
            g3_valid <= g2_valid && !flush;
            g3_bad <= g2_bad;
            g3_product <= g2_gated * g2_up;
            if (invalid) begin
                error <= 1;
                done <= 1;
                state <= IDLE;
                g1_valid <= 0;
                g2_valid <= 0;
                g3_valid <= 0;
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
                    out_index <= 0;
                    elem_count <= count;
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
                    if (!issue_done)
                        index <= index + 1'b1;
                    if (qd_out_valid) begin
                        packed_word <= write_enable ? 32'd0 : packed_next;
                        out_index <= out_index + 1'b1;
                        if (out_last) begin
                            done <= 1;
                            state <= IDLE;
                        end
                    end
                end
                RMS_SUM: begin
                    sum <= sum + lane_square_sum;
                    if (vector_last) begin
                        index <= 0;
                        state <= RMS_MEAN;
                    end else
                        index <= index + VLANES[15:0];
                end
                RMS_MEAN: state <= RMS_MEAN_WAIT;
                RMS_MEAN_WAIT: if (ds_done) begin
                    mean_square <= ds_quotient + {32'd0, data_c};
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
                    sum <= {{32{lane_ropeproduct[63]}}, lane_ropeproduct};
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
                    if (!issue_done)
                        index <= index + 1'b1;
                    if (output_fire) begin
                        out_index <= out_index + 1'b1;
                        if (out_last) begin
                            done <= 1;
                            state <= IDLE;
                        end
                    end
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
                    // Pass 1 only: remember the score, track the maximum.
                    sum <= 0;
                    score_memory[index[11:0]] <= normalized_score[71:0];
                    if (index == 0 || normalized_score > max_score)
                        max_score <= normalized_score;
                    if (last) begin
                        index <= 0;
                        attention_second_pass <= 1;
                        state <= ATT_LOAD;
                    end else begin
                        index <= index + 1'b1;
                        state <= ATT_DOT;
                    end
                end
                ATT_LOAD: begin
                    // Pass 2: fetch the stored score of key `index`.
                    score_hold <= {{24{stored_score[71]}}, stored_score};
                    state <= ATT_EXP;
                end
                ATT_EXP: begin
                    probability <= data_c;
                    total_probability <= total_probability + {11'd0, data_c};
                    state <= ATT_ACCUM;
                end
                ATT_ACCUM: begin
                    for (vl = 0; vl < ATT_LANES; vl = vl + 1)
                        weighted[lane_offset + vl] <= weighted[lane_offset + vl] +
                            75'($signed(data_b_lanes[32*vl +: 32]) * $signed({1'b0, probability}));
                    if (attention_last_lane) begin
                        lane <= 0;
                        if (last)
                            begin
                                index <= 0;
                                out_index <= 0;
                                elem_count <= HEAD_DIM[15:0];
                                state <= ATT_WRITE;
                            end
                        else begin
                            index <= index + 1'b1;
                            state <= ATT_LOAD;
                        end
                    end else
                        lane <= lane + LANE_BITS'(ATT_LANES);
                end
                ATT_WRITE: begin
                    if (!issue_done)
                        index <= index + 1'b1;
                    if (ad_out_valid) begin
                        out_index <= out_index + 1'b1;
                        if (out_last) begin
                            done <= 1;
                            state <= IDLE;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
