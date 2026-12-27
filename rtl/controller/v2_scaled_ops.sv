`timescale 1ns/1ps

// Q16 transformer operations (ADR-0012).
//
// Scratch reads take READ_LATENCY = 3 cycles from the state that issues them:
// the address is registered (read_*_lanes), the scratch registers its read, and
// the data is registered here (data_*_q). The state machine issues elements; a
// control delay line (d_*) carries what each element is, and the c_* signals mark
// the cycle in which its data is consumed. No scratch data and no error check
// reaches a scratch address in the same cycle. The *_DRAIN states empty the
// pipeline before a result is used or the command ends.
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
//     attention output (/sum of weights) use reciprocal pipelines that
//     retire a masked vector per clock after a short fill.
// A failing element (INT32 overflow, bad table value) stops the command: the
// elements before it have been written, the failing one and the rest have not.
// Results are identical for every VLANES.
//
// Stream mode (stream_mode high at start, attention only): keys and values
// arrive on kv_lanes (ATT_LANES words per beat, keys for every position, then
// values for every position) instead of scratch port B. ATT_DOT and ATT_ACCUM
// hold a beat for one cycle per query pair. When kv_valid is low nothing is
// issued. An accepted beat is delayed by READ_LATENCY, so it meets the query lanes
// read for it. Every attention sum is an exact integer sum, so results
// are bit-identical to the scratch-fed path. abort ends a stalled command with
// an error (the stream failed).
//
// With BATCHED (ADR-0022) two commands do the work of several:
//   HEAD_RMS   RMS of count / HEAD_DIM vectors of HEAD_DIM words behind each other, all with
//              the gains at `auxiliary`. The sums of squares follow each other without a
//              gap, every vector has a root unit of its own, and the results follow.
//   HIGHLOW    QUANTIZE of the source to `destination` and `auxiliary`, REMAINDER, and
//              QUANTIZE of that to `extra` and `table_base`. The remainder stays in a buffer here.
module v2_scaled_ops #(parameter integer HEAD_DIM = 8, parameter integer VLANES = 1,
                       parameter integer SCORE_WORDS = 4096,
                       parameter integer ATTENTION = 1,    // 0 leaves attention to kv8_unit
                       parameter integer BATCHED = 0,      // HEAD_RMS and HIGHLOW
                       parameter integer SCRATCH_LATENCY = 1) (
    input wire clk, reset, start,
    input wire stream_mode,
    input wire [2:0] last_query,
    input wire kv_valid,
    input wire [32*VLANES-1:0] kv_lanes,
    output wire kv_ready,
    input wire abort,
    output wire stalled,
    input wire [7:0] operation,
    input wire [15:0] source, destination, auxiliary, extra, count, table_base,
    output wire done, error,
    output reg [16*VLANES-1:0] read_a_lanes, read_b_lanes, read_c_lanes,
    input wire [32*VLANES-1:0] data_a_in, data_b_in, data_c_in,
    output reg write_enable,
    output reg [15:0] write_address,
    output reg [32*VLANES-1:0] write_data_lanes,
    output reg [VLANES-1:0] write_mask
);
    localparam integer ATT_LANES = VLANES < HEAD_DIM ? VLANES : HEAD_DIM;
    // SwiGLU looks up one table word a lane, the only reads that are not
    // consecutive. Eight lanes keep the scratch copies they need at eight.
    localparam integer GLU_LANES = VLANES > 8 ? 8 : VLANES;
    // More than eight lanes: one more stage in the lane sums and maxima.
    localparam integer SPLIT = VLANES > 8;
    wire low_pass;                                 // HIGHLOW works on its remainder
    wire [32*VLANES-1:0] low_words;
    // Kept in fabric: absorbed into the multipliers' input registers, they would
    // leave one path from the scratch memory all the way to a DSP.
    (* keep = "true" *) reg [32*VLANES-1:0] data_a_lanes, data_b_lanes, data_c_lanes;
    always @(posedge clk) begin
        data_a_lanes <= low_pass ? low_words : data_a_in;
        data_b_lanes <= data_b_in;
        data_c_lanes <= data_c_in;
    end
    wire [31:0] data_a = data_a_lanes[31:0];
    wire [31:0] data_c = data_c_lanes[31:0];
    wire [31:0] data_b = data_b_lanes[31:0];
    reg [31:0] write_data;
    localparam [7:0] QUANTIZE = 11, RMS = 12, ROPE = 13, RESIDUAL = 14, SWIGLU = 15, REMAINDER = 17, RESTORE = 18,
                     HEAD_RMS = 20, HIGHLOW = 21;
    // QPACK, RMS_WRITE, GLU_WRITE and ATT_WRITE are pipelined "run" states:
    // issue one masked group per clock and retire in lane order.
    // ATT_LOAD issues one query's table lookup per cycle; ATT_EXP waits until the
    // last probability is ready for the first value issued by ATT_ACCUM.
    localparam [4:0] IDLE = 0, QMAX = 1, QSTEP = 2, QPACK = 3, RMS_SUM = 4,
                     RMS_MEAN = 5, RMS_ROOT = 6, RMS_WRITE = 7, ROPE_WRITE = 8,
                     ADD_WRITE = 9, ROPE_FIRST = 10, GLU_WRITE = 11,
                     ATT_DOT = 12, ATT_SCORE = 13, ATT_EXP = 14,
                     ATT_ACCUM = 15, ATT_WRITE = 16, RMS_MEAN_WAIT = 17, ATT_LOAD = 18,
                     UNPACK = 20, ROPE_DRAIN = 21, ATT_DRAIN = 22,
                     QMAX_DRAIN = 23, UNPACK_DRAIN = 24, ADD_DRAIN = 25,
                     RMS_DRAIN = 26, QLOW = 27;
    localparam signed [95:0] Q16 = 96'sd65536;
    localparam [31:0] Q30_U = 32'd1073741824;
    // round(2^30 / sqrt(HEAD_DIM)), as the reference computes it.
    localparam signed [95:0] ATT_SCALE = HEAD_DIM == 4 ? 96'sd536870912 :
                                         HEAD_DIM == 8 ? 96'sd379625062 :
                                         HEAD_DIM == 16 ? 96'sd268435456 :
                                         HEAD_DIM == 32 ? 96'sd189812531 :
                                         HEAD_DIM == 64 ? 96'sd134217728 :
                                         HEAD_DIM == 128 ? 96'sd94906266 : 96'sd67108864;
    initial if (HEAD_DIM != 4 && HEAD_DIM != 8 && HEAD_DIM != 16 && HEAD_DIM != 32 &&
                HEAD_DIM != 64 && HEAD_DIM != 128 && HEAD_DIM != 256)
        $fatal(1, "HEAD_DIM must be 4, 8, 16, 32, 64, 128 or 256");
    // ceil(2^39 / 127): floor(x / 127) == (x * RECIP127) >> 39 for every 32-bit x.
    localparam [32:0] RECIP127 = 33'd4328785937;
    localparam integer LANE_BITS = $clog2(HEAD_DIM);
    localparam [15:0] HEAD_SIZE = 16'(HEAD_DIM);
    localparam [15:0] PAIRS = 16'(HEAD_DIM / 2);

    reg [4:0] state, n_state;
    reg [15:0] src, dst, aux, spare, table_addr, length, index, out_index, elem_count;
    reg [15:0] n_index;
    reg [LANE_BITS-1:0] lane, n_lane;
    wire [15:0] lane_offset = {{(16-LANE_BITS){1'b0}}, lane};
    reg [31:0] maximum, step_size, packed_word;
    reg [31:0] root, root_bit;
    reg signed [95:0] sum;
    reg attention_second_pass;
    // At most SCORE_WORDS terms of 2^30, each times a signed Q16 word.
    localparam integer MASS_BITS = 31 + $clog2(SCORE_WORDS);
    localparam integer VALUE_BITS = MASS_BITS + 32;
    // Two scratch ports serve one pair per cycle. On the final pair the
    // stream advances to the next vector. Score lookup and output drain
    // use a separate single-query cursor.
    reg [2:0] last_q, q_cursor;
    reg [1:0] pair_index;
    wire final_pair=pair_index==last_q[2:1];
    wire [1:0] next_pair=final_pair ? 2'd0 : pair_index+1'b1;
    reg signed [71:0] dot_sum [0:7];              // |sum| <= 2^70 for HEAD_DIM up to 256
    reg signed [95:0] peak [0:7];
    reg [MASS_BITS-1:0] mass [0:7];
    reg [31:0] prob [0:7];
    localparam integer SCORE_BITS = $clog2(SCORE_WORDS);
    localparam integer BANK_DEPTH=4*(1<<SCORE_BITS);
    (* ram_style="block" *) reg signed [71:0] score_even [0:BANK_DEPTH-1];
    (* ram_style="block" *) reg signed [71:0] score_odd [0:BANK_DEPTH-1];
    wire [SCORE_BITS+1:0] score_read={q_cursor[2:1],index[SCORE_BITS-1:0]};
    reg signed [71:0] even_hold, odd_hold;
    always @(posedge clk) begin
        if (state==ATT_LOAD) begin
            even_hold<=score_even[score_read];
            odd_hold<=score_odd[score_read];
        end
    end
    // Table lookup: score read (ATT_LOAD), distance from the peak (x1), table
    // index (x2), table address (x3, an issue like any other), probability (c_prob).
    reg x1_valid, x2_valid, x3_valid;
    reg [1:0] exp_wait;
    reg [2:0] x1_q, x2_q, x3_q;
    reg [15:0] x3_index;
    reg [95:0] x2_distance;
    wire signed [71:0] stored_score=x1_q[0] ? odd_hold : even_hold;
    wire signed [95:0] score_hold={{24{stored_score[71]}},stored_score};
    integer q;
    // Stream mode: keys/values come from kv_lanes in ATT_DOT/ATT_ACCUM.
    reg streaming;
    wire stream_state = streaming && (state == ATT_DOT || state == ATT_ACCUM);
    wire stall = stream_state && !kv_valid;
    assign stalled = stall;
    assign kv_ready = stream_state && kv_valid && final_pair;

    // ----- Issue and consume -----
    localparam integer READ_LATENCY = 2 + SCRATCH_LATENCY;
    localparam integer KINDS = 13;
    localparam integer K_MAX = 0, K_RMS = 1, K_DOT = 2, K_SCORE = 3, K_PACK = 4, K_SCALE = 5,
                       K_GLU = 6, K_ROPE = 7, K_UNPACK = 8, K_ADD = 9, K_ACCUM = 10,
                       K_ROPE1 = 11, K_PROB = 12;
    wire [KINDS-1:0] issue_kind;
    reg [KINDS-1:0] d_kind [1:READ_LATENCY];
    reg [15:0] d_index [1:READ_LATENCY];
    reg [LANE_BITS-1:0] d_lane [1:READ_LATENCY];
    reg [1:0] d_pair [1:READ_LATENCY];
    reg [2:0] d_query [1:READ_LATENCY];
    reg [32*VLANES-1:0] d_kv [1:READ_LATENCY];
    wire [KINDS-1:0] c_kind = d_kind[READ_LATENCY];
    wire [15:0] c_index = d_index[READ_LATENCY];
    wire [15:0] c_lane_offset = {{(16-LANE_BITS){1'b0}}, d_lane[READ_LATENCY]};
    wire [1:0] c_pair = d_pair[READ_LATENCY];
    wire [2:0] c_query = d_query[READ_LATENCY];
    wire c_odd = {c_pair, 1'b1} <= last_q;
    // Elements issued but not yet consumed; `waiting` excludes the consume cycle.
    reg [KINDS-1:0] waiting;
    integer wk;
    always @* begin
        waiting = 0;
        for (wk = 1; wk < READ_LATENCY; wk = wk + 1) waiting = waiting | d_kind[wk];
    end
    wire [KINDS-1:0] pending = waiting | c_kind;
    // Keys and values from the stream or the scratch, chosen a cycle early.
    reg [32*VLANES-1:0] b_lanes;
    always @(posedge clk)
        b_lanes <= streaming && (d_kind[READ_LATENCY-1][K_DOT] || d_kind[READ_LATENCY-1][K_ACCUM]) ?
                   d_kv[READ_LATENCY-1] : data_b_in;

    // The current index and lane are the ones whose reads are issued this cycle.
    wire last = index == length - 1'b1;
    wire vector_last = {16'd0, index} + VLANES >= {16'd0, length};
    wire last_lane = {16'd0, lane_offset} + ATT_LANES >= HEAD_DIM;
    wire attention_last_lane = last_lane;
    wire issue_done = index == elem_count;

    // ----- Per-lane views for the vectorised states -----
    // `invalid` is the fault of this cycle's write. It only gates that write; the
    // registered copy ends the command, empties the pipelines and blocks the
    // writes of the cycle in between, so no write data reaches a control register.
    reg invalid, fault, done_q, error_q;
    wire flush = fault;
    assign done = done_q || fault;
    assign error = error_q || fault;
    integer vl;
    integer add_lane;
    reg [VLANES-1:0] lane_valid;
    reg signed [95:0] lane_sum [0:VLANES-1];
    reg signed [31:0] lane_a, lane_b;
    always @* begin
        lane_a = 0;
        lane_b = 0;
        for (vl = 0; vl < VLANES; vl = vl + 1) begin
            lane_a = data_a_lanes[32*vl +: 32];
            lane_b = b_lanes[32*vl +: 32];
            lane_valid[vl] = {16'd0, c_index} + vl < {16'd0, length};
            lane_sum[vl] = {{64{lane_a[31]}}, lane_a} + {{64{lane_b[31]}}, lane_b};
        end
    end

    // ----- Multiply-accumulate pipeline (RMS_SUM, RMS_WRITE, ATT_DOT, QMAX) -----
    // Four stages after the consume cycle: operands and magnitudes (m1), lane
    // products and the maximum of each quarter of the lanes (m2),
    // the lane sums and the overall maximum (m3), then the accumulators. SPLIT adds
    // a stage (mh) with the sum of each quarter and the maximum of each half. ATT_SCORE
    // events travel through the same stages, so every accumulator sees its
    // additions, its read for the score and its clear in the order the state
    // machine issued them and a key costs no extra cycle. The *_DRAIN states
    // empty the pipeline before a result is used.
    reg m1_dot, m1_rms, m1_max, m1_score, m2_dot, m2_rms, m2_max, m2_score;
    reg [1:0] m1_pair, m2_pair;
    reg m1_odd, m2_odd, m1_first, m2_first;
    reg [SCORE_BITS+1:0] m1_address, m2_address;
    reg [VLANES-1:0] m1_valid;
    reg signed [31:0] m1_a [0:VLANES-1], m1_b [0:VLANES-1], m1_b2 [0:VLANES-1];
    reg [31:0] m1_abs [0:VLANES-1];
    reg signed [63:0] m2_p [0:VLANES-1], m2_p2 [0:VLANES-1];
    reg [31:0] m1_tree [0:VLANES-1];
    reg [31:0] m1_quarter [0:3], m2_quarter [0:3], m2_half [0:1], mh_half [0:1], m3_abs_max;
    wire [31:0] e_half [0:1];
    reg m3_max;
    // The sum of each quarter of the lanes. Four products need 66 bits; more lanes a few more.
    localparam integer SUM = 64 + $clog2(VLANES) + 1;
    reg signed [SUM-1:0] m2_sum [0:3], m2_sum2 [0:3], mh_sum [0:3], mh_sum2 [0:3];
    reg mh_dot, mh_rms, mh_max, mh_score, mh_odd, mh_first;
    reg [1:0] mh_pair;
    reg [SCORE_BITS+1:0] mh_address;
    // The stage before m3.
    wire e_dot, e_rms, e_max, e_score, e_odd, e_first;
    wire [1:0] e_pair;
    wire [SCORE_BITS+1:0] e_address;
    wire signed [95:0] e_sum [0:3], e_sum2 [0:3];
    genvar he;
    generate if (SPLIT != 0) begin : split_stage
        assign {e_dot, e_rms, e_max, e_score, e_odd, e_first, e_pair, e_address} =
               {mh_dot, mh_rms, mh_max, mh_score, mh_odd, mh_first, mh_pair, mh_address};
        for (he = 0; he < 4; he = he + 1) begin : quarter
            assign e_sum[he] = 96'(mh_sum[he]);
            assign e_sum2[he] = 96'(mh_sum2[he]);
        end
        assign e_half[0] = mh_half[0];
        assign e_half[1] = mh_half[1];
    end else begin : no_split_stage
        assign {e_dot, e_rms, e_max, e_score, e_odd, e_first, e_pair, e_address} =
               {m2_dot, m2_rms, m2_max, m2_score, m2_odd, m2_first, m2_pair, m2_address};
        for (he = 0; he < 4; he = he + 1) begin : quarter
            assign e_sum[he] = 96'(m2_sum[he]);
            assign e_sum2[he] = 96'(m2_sum2[he]);
        end
        assign e_half[0] = m2_half[0];
        assign e_half[1] = m2_half[1];
    end endgenerate
    // HEAD_RMS: the last beat of a vector, alongside its products.
    reg heads_mode, m1_end, m2_end, mh_end, m3_end;
    always @(posedge clk) begin
        m1_end <= (32'(c_index) % HEAD_DIM) + VLANES >= HEAD_DIM;
        {m2_end, mh_end} <= {m1_end, m2_end};
        m3_end <= heads_mode && (SPLIT != 0 ? mh_end : m2_end);
    end
    // Work in the stages between m1 and m3.
    wire late_max = m2_max || (SPLIT != 0 && mh_max);
    wire late_rms = m2_rms || (SPLIT != 0 && mh_rms);
    wire late_score = m2_score || (SPLIT != 0 && mh_score);
    // Stage three: the lane sums, one accumulator addition from their register.
    reg m3_dot, m3_rms, m3_score, m3_odd, m3_first;
    reg [1:0] m3_pair;
    reg [SCORE_BITS+1:0] m3_address;
    reg signed [95:0] m3_sum, m3_sum2;
    integer ml, mc, mw;
    always @* begin
        // The largest value of each quarter, as a tree: comparing the lanes one after the
        // other was the deepest logic of the design.
        for (mc = 0; mc < VLANES; mc = mc + 1) begin
            m1_tree[mc] = 32'd0;
            if (m1_valid[mc]) m1_tree[mc] = m1_abs[mc];
        end
        for (mw = VLANES / 2; mw >= 4; mw = mw / 2)
            for (mc = 0; mc < mw; mc = mc + 1)
                m1_tree[mc] = m1_tree[2*mc] > m1_tree[2*mc+1] ? m1_tree[2*mc] : m1_tree[2*mc+1];
        for (mc = 0; mc < 4; mc = mc + 1) m1_quarter[mc] = 0;
        for (mc = 0; mc < 4 && mc < VLANES; mc = mc + 1) m1_quarter[VLANES < 4 ? 4*mc/VLANES : mc] = m1_tree[mc];
        for (mc = 0; mc < 4; mc = mc + 1) begin
            m2_sum[mc] = 0;
            m2_sum2[mc] = 0;
        end
        for (mc = 0; mc < 2; mc = mc + 1) begin
            m2_half[mc] = m2_quarter[2*mc] > m2_quarter[2*mc+1] ? m2_quarter[2*mc] : m2_quarter[2*mc+1];
        end
        for (mc = 0; mc < VLANES; mc = mc + 1) begin
            m2_sum[4*mc/VLANES] = m2_sum[4*mc/VLANES] + SUM'(m2_p[mc]);
            m2_sum2[4*mc/VLANES] = m2_sum2[4*mc/VLANES] + SUM'(m2_p2[mc]);
        end
    end
    wire pipe_kill = reset || fault || (abort && state != IDLE);
    integer dl;
    always @(posedge clk) begin
        for (dl = 1; dl <= READ_LATENCY; dl = dl + 1) begin
            d_kind[dl] <= pipe_kill ? KINDS'(0) : dl == 1 ? issue_kind : d_kind[dl-1];
            d_index[dl] <= dl == 1 ? index : d_index[dl-1];
            d_lane[dl] <= dl == 1 ? lane : d_lane[dl-1];
            d_pair[dl] <= dl == 1 ? pair_index : d_pair[dl-1];
            d_query[dl] <= dl == 1 ? x3_q : d_query[dl-1];
            d_kv[dl] <= dl == 1 ? kv_lanes : d_kv[dl-1];
        end
        x1_valid <= !pipe_kill && ATTENTION != 0 && state == ATT_LOAD;
        x2_valid <= !pipe_kill && x1_valid;
        x1_q <= q_cursor;
        x2_q <= x1_q;
        x3_valid <= !pipe_kill && x2_valid;
        x3_q <= x2_q;
        x3_index <= exponential_index(x2_distance);
        x2_distance <= peak[x1_q] - score_hold;
    end
    always @(posedge clk) begin
        m1_dot <= !pipe_kill && c_kind[K_DOT];
        m1_rms <= !pipe_kill && c_kind[K_RMS];
        m1_max <= !pipe_kill && c_kind[K_MAX];
        m1_score <= !pipe_kill && c_kind[K_SCORE];
        m2_dot <= !pipe_kill && m1_dot;
        m2_rms <= !pipe_kill && m1_rms;
        m2_max <= !pipe_kill && m1_max;
        m2_score <= !pipe_kill && m1_score;
        mh_dot <= !pipe_kill && m2_dot;
        mh_rms <= !pipe_kill && m2_rms;
        mh_max <= !pipe_kill && m2_max;
        mh_score <= !pipe_kill && m2_score;
        {mh_pair, mh_odd, mh_first, mh_address} <= {m2_pair, m2_odd, m2_first, m2_address};
        for (ml = 0; ml < 4; ml = ml + 1) begin
            mh_sum[ml] <= m2_sum[ml];
            mh_sum2[ml] <= m2_sum2[ml];
        end
        mh_half[0] <= m2_half[0];
        mh_half[1] <= m2_half[1];
        m3_dot <= !pipe_kill && e_dot;
        m3_rms <= !pipe_kill && e_rms;
        m3_score <= !pipe_kill && e_score;
        m3_sum <= (e_sum[0] + e_sum[1]) + (e_sum[2] + e_sum[3]);
        m3_sum2 <= (e_sum2[0] + e_sum2[1]) + (e_sum2[2] + e_sum2[3]);
        {m3_pair, m3_odd, m3_first, m3_address} <= {e_pair, e_odd, e_first, e_address};
        m1_pair <= c_pair;
        m1_odd <= c_odd;
        m1_first <= c_index == 0;
        m1_address <= {c_pair, c_index[SCORE_BITS-1:0]};
        {m2_pair, m2_odd, m2_first, m2_address} <= {m1_pair, m1_odd, m1_first, m1_address};
        m1_valid <= lane_valid;
        for (ml = 0; ml < 4; ml = ml + 1) m2_quarter[ml] <= m1_quarter[ml];
        m3_abs_max <= e_half[0] > e_half[1] ? e_half[0] : e_half[1];
        m3_max <= !pipe_kill && e_max;
        for (ml = 0; ml < VLANES; ml = ml + 1) begin
            m1_a[ml] <= data_a_lanes[32*ml +: 32];
            m1_abs[ml] <= data_a_lanes[32*ml+31] ? -data_a_lanes[32*ml +: 32] : data_a_lanes[32*ml +: 32];
            m1_b[ml] <= c_kind[K_RMS] ? data_a_lanes[32*ml +: 32] : b_lanes[32*ml +: 32];
            m1_b2[ml] <= data_b_lanes[32*ml +: 32];
            // Lanes past the vector end (RMS) or the head lanes (dot) add zero.
            if (m1_dot ? ml < ATT_LANES : m1_valid[ml]) begin
                m2_p[ml] <= m1_a[ml] * m1_b[ml];
                m2_p2[ml] <= m1_b2[ml] * m1_b[ml];
            end else begin
                m2_p[ml] <= 64'sd0;
                m2_p2[ml] <= 64'sd0;
            end
        end
    end
    wire [2:0] m3_even = {m3_pair, 1'b0};
    wire [2:0] m3_oddq = {m3_pair, 1'b1};
    integer dq;
    always @(posedge clk)
        if (state == IDLE) begin
            if (start) for (dq = 0; dq < 8; dq = dq + 1) dot_sum[dq] <= 0;
        end else if (m3_dot) begin
            dot_sum[m3_even] <= dot_sum[m3_even] + m3_sum[71:0];
            if (m3_odd) dot_sum[m3_oddq] <= dot_sum[m3_oddq] + m3_sum2[71:0];
        end else if (m3_score) begin
            dot_sum[m3_even] <= 0;
            if (m3_odd) dot_sum[m3_oddq] <= 0;
        end

    wire signed [31:0] sa = data_a;
    wire signed [31:0] sb = data_b;
    wire signed [31:0] sc = data_c;
    wire signed [63:0] lane_ropeproduct = sa * sc;
    // floor(sqrt(mean_square)), one result bit per cycle by subtraction: root_bit
    // walks from 2^31 to 1, root_part is (2 * root) * root_bit scaled so that a
    // trial subtracts (root + root_bit)^2 - root^2 from what is left.
    reg [63:0] root_left, root_part, root_step;     // root_step == root_bit^2
    wire [63:0] root_trial = root_part | root_step;
    wire root_fits = root_left >= root_trial;
    wire [31:0] accepted_root = root_fits ? root | root_bit : root;

    // floor((maximum + 126) / 127), exact by multiplication.
    // Three register stages; QSTEP waits for them (step_ready).
    reg [1:0] step_wait;
    wire step_ready = step_wait == 2'd3;
    reg [31:0] step_numerator;
    reg [64:0] step_product_m, step_product;
    always @(posedge clk) begin
        step_numerator <= maximum + 32'd126;
        step_product_m <= step_numerator * RECIP127;
        step_product <= step_product_m;
    end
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

    // Attention score: round(round(dot / 2^16) * scale / 2^30). |dot| <= 2^70
    // for head dimensions up to 256, so the first shift fits 72 bits.
    //
    // Fed by m3_score, once every product of the key is in dot_sum.
    // Three register stages: the selected pair's Q16 scores, their products
    // with the scale, then the rounded scores, which are written to the score
    // banks and compared with the running peak. Stage three handles scores in
    // the order ATT_SCORE produced them, so each peak sees the same sequence as
    // an unpipelined unit. Nothing reads the banks or the peaks before
    // ATT_LOAD, and ATT_DRAIN empties the pipeline before it.
    wire signed [71:0] score_q16 = rshift_round72(dot_sum[m3_even], 16);
    wire signed [71:0] score_q16_2 = rshift_round72(dot_sum[m3_oddq], 16);
    reg [2:0] sc_valid;
    reg signed [71:0] sc1_even, sc1_odd;
    reg signed [95:0] sc2_even, sc2_odd;
    reg [SCORE_BITS+1:0] sc1_address, sc2_address, sc3_address;
    reg [2:0] sc1_q, sc2_q, sc3_q;
    reg sc1_odd_ok, sc2_odd_ok, sc3_odd_ok, sc1_first, sc2_first, sc3_first;
    reg signed [95:0] normalized_score, normalized_score2;
    wire score_busy = pending[K_SCORE] || m1_score || late_score || m3_score || |sc_valid[1:0];
    always @(posedge clk) begin
        if (reset || (abort && state != IDLE))
            sc_valid <= 0;
        else
            sc_valid <= {sc_valid[1:0], m3_score};
        sc1_even <= score_q16;
        sc1_odd <= score_q16_2;
        sc1_address <= m3_address;
        sc1_q <= m3_even;
        sc1_odd_ok <= m3_odd;
        sc1_first <= m3_first;
        sc2_even <= sc1_even * ATT_SCALE;
        sc2_odd <= sc1_odd * ATT_SCALE;
        {sc2_address, sc2_q, sc2_odd_ok, sc2_first} <= {sc1_address, sc1_q, sc1_odd_ok, sc1_first};
        normalized_score <= rshift_round(sc2_even, 30);
        normalized_score2 <= rshift_round(sc2_odd, 30);
        {sc3_address, sc3_q, sc3_odd_ok, sc3_first} <= {sc2_address, sc2_q, sc2_odd_ok, sc2_first};
        if (sc_valid[2]) begin
            score_even[sc3_address] <= normalized_score[71:0];
            if (sc3_first || normalized_score > peak[sc3_q]) peak[sc3_q] <= normalized_score;
            if (sc3_odd_ok) begin
                score_odd[sc3_address] <= normalized_score2[71:0];
                if (sc3_first || normalized_score2 > peak[sc3_q + 3'd1]) peak[sc3_q + 3'd1] <= normalized_score2;
            end
        end
    end
    wire signed [63:0] rope_product = sb * sc;
    wire signed [71:0] rope_term = {{8{rope_product[63]}}, rope_product};
    wire signed [71:0] rope_value = c_index[0] ? sum[71:0] + rope_term : sum[71:0] - rope_term;

    // ----- Pipelined dividers (one per divisor kind) -----

    // One register stage after the consume cycle for the operations that would
    // otherwise chain it into wide arithmetic and the fault check:
    //   UNPACK  value * scale, then the residual and the range check;
    //   ADD     lane sums, then the range check.
    // The *_DRAIN states empty the stage. A fault still writes every element
    // (UNPACK) or group (ADD) before the failing one and nothing after it.
    reg late_valid;
    reg [15:0] late_address;
    reg signed [40:0] unpack_product;
    reg signed [7:0] unpack_residual;
    reg unpack_negative;
    // UNPACK's own sum and range check: the shared 96-bit check behind the result select was the slowest path of side B.
    wire signed [41:0] unpack_sum = 42'(unpack_product) + 42'(unpack_residual);
    wire unpack_overflow = unpack_sum[41:31] != {11{unpack_sum[41]}};
    reg [VLANES-1:0] add_mask;
    reg signed [32:0] add_sum [0:VLANES-1];
    integer al;
    always @(posedge clk) begin
        late_valid <= !reset && !fault && !abort &&
                      (c_kind[K_UNPACK] || c_kind[K_ADD]);
        late_address <= dst + c_index;
        unpack_product <= $signed(data_a[8*c_index[1:0] +: 8]) * $signed({1'b0, data_c});
        unpack_residual <= data_b[8*c_index[1:0] +: 8];
        unpack_negative <= data_c[31];
        add_mask <= lane_valid;
        for (al = 0; al < VLANES; al = al + 1)
            add_sum[al] <= lane_sum[al][32:0];
    end
    reg add_overflow;
    integer ao;
    always @* begin
        add_overflow = 0;
        for (ao = 0; ao < VLANES; ao = ao + 1)
            if (add_mask[ao] && add_sum[ao][32] != add_sum[ao][31])
                add_overflow = 1;
    end

    // Quantise: round(|a| / step), quotient 0..127.
    // The divider inputs come from registered operands: one stage for the
    // quantiser, two (operands, product) for the RMS scale.
    reg qd_valid, rd_operands, rd_valid;
    wire [32*VLANES-1:0] qd_words;
    always @(posedge clk) begin
        qd_valid <= !reset && !flush && c_kind[K_PACK];
        rd_operands <= !reset && !flush && c_kind[K_SCALE];
        rd_valid <= !reset && !flush && rd_operands;
    end
    reg emit_remainder;
    wire [VLANES-1:0] rd_negative;
    wire [32*VLANES-1:0] qd_num;
    wire qd_raw_valid;
    wire [VLANES-1:0] qd_raw_ovf;
    wire [32*VLANES-1:0] qd_raw_source;
    wire [7*VLANES-1:0] qd_raw_q;
    wire [64*VLANES-1:0] rd_num;
    // The root is final at least READ_LATENCY cycles before its first division.
    reg [31:0] rd_divisor;
    wire [31:0] head_divisor;
    always @(posedge clk) rd_divisor <= heads_mode ? head_divisor : root == 0 ? 32'd1 : root;
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && !heads_mode && rd_valid && rd_divisor !== (root == 0 ? 32'd1 : root))
            $fatal(1, "RMS divisor changed at its first division");
`endif
    genvar v;
    generate for (v=0; v<VLANES; v=v+1) begin: scale_inputs
        wire signed [63:0] product=m2_p[v];     // RMS_WRITE: value * scale
        wire [63:0] magnitude=product[63] ? -product : product;
        assign qd_num[32*v +: 32]=m1_abs[v]+(step_size>>1);
        assign qd_words[32*v +: 32]=m1_a[v];
        assign rd_negative[v]=product[63];
        assign rd_num[64*v +: 64]=magnitude+{32'd0,rd_divisor>>1};
    end endgenerate
    reciprocal_pipe #(.NW(32), .DW(32), .QB(7), .SIDE(32*VLANES), .LANES(VLANES)) quantise_div (
        .clk(clk), .reset(reset), .flush(flush), .in_valid(qd_valid), .num(qd_num),
        .den(step_size), .in_side(qd_words), .out_valid(qd_raw_valid), .quotient(qd_raw_q),
        .overflow(qd_raw_ovf), .out_side(qd_raw_source));
    // Two stages after the divider: the signed quotient, then value * step. The
    // remainder is one subtraction away from registers.
    reg qd_mid_valid, qd_out_valid;
    reg [VLANES-1:0] qd_mid_ovf, qd_ovf;
    reg [32*VLANES-1:0] qd_mid_source, qd_source;
    reg signed [7:0] qd_mid_value [0:VLANES-1], qd_value [0:VLANES-1];
    reg signed [40:0] qd_product [0:VLANES-1];
    integer qv;
    always @(posedge clk) begin
        qd_mid_valid <= !reset && !flush && qd_raw_valid;
        qd_out_valid <= !reset && !flush && qd_mid_valid;
        {qd_mid_ovf, qd_mid_source} <= {qd_raw_ovf, qd_raw_source};
        {qd_ovf, qd_source} <= {qd_mid_ovf, qd_mid_source};
        for (qv = 0; qv < VLANES; qv = qv + 1) begin
            qd_mid_value[qv] <= qd_raw_source[32*qv+31] ? -{1'b0, qd_raw_q[7*qv +: 7]} : {1'b0, qd_raw_q[7*qv +: 7]};
            qd_value[qv] <= qd_mid_value[qv];
            qd_product[qv] <= qd_mid_value[qv] * $signed({1'b0, step_size});
        end
    end

    // Independent table reads keep changing sigmoid divisors aligned with
    // their gate and up values. All lanes use the same valid pipeline.
    wire c_glu = c_kind[K_GLU];
    wire [VLANES-1:0] glu_done, glu_bad;
    wire [32*VLANES-1:0] glu_result;
    reg [15:0] base_read_c;
    // The table word arrives GLU_WAIT cycles after the gate value. With the slower
    // scratch the table index gets a register of its own.
    localparam integer GLU_INDEX = SCRATCH_LATENCY > 1;
    localparam integer GLU_WAIT = 2 + SCRATCH_LATENCY + GLU_INDEX;
    wire [16*VLANES-1:0] glu_lookup;
    generate for (v=GLU_LANES; v<VLANES; v=v+1) begin: no_sigmoid
        // The same table row in the other half of the banks, so that a shared
        // scratch copy still serves the first GLU_LANES lookups.
        assign glu_lookup[16*v +: 16]=glu_lookup[16*(v%GLU_LANES) +: 16]^16'(GLU_LANES);
        assign glu_done[v]=1'b0;
        assign glu_bad[v]=1'b0;
        assign glu_result[32*v +: 32]=32'd0;
    end
    for (v=0; v<GLU_LANES; v=v+1) begin: sigmoid
        wire [31:0] a=data_a_lanes[32*v +: 32];
        wire [31:0] absolute=a[31] ? -a : a;
        wire [31:0] exponent=data_c_lanes[32*v +: 32];
        wire bad=exponent>Q30_U;
        wire [31:0] divisor=bad ? Q30_U : Q30_U+exponent;
        reg [63:0] inputs [1:GLU_WAIT+1];
        integer gs;
        reg [31:0] divisor_q;
        reg bad_q;
        reg [GLU_WAIT+1:1] in_flight;
        reg p1,p2,p3,p4,p5,p6;
        wire dv,ovf;
        wire [64:0] side;
        wire [16:0] q;
        wire signed [17:0] factor=side[63] ? 18'sd65536-$signed({1'b0,q}) : $signed({1'b0,q});
        reg signed [49:0] product;
        // Factor, product, gated up, value, rounded magnitude, then sign and range.
        reg signed [17:0] factor_q;
        reg signed [31:0] gate_q;
        reg signed [31:0] up0,up1,up2;
        reg signed [33:0] gated;
        reg signed [71:0] value;
        reg bad1,bad2,bad3,bad4,bad5,bad6;
        wire [71:0] value_half=(value[71] ? ~value : value)+(value[71] ? 72'd32769 : 72'd32768);
        reg [55:0] rounded;
        reg rounded_negative;
        reg [31:0] rounded_q;
        // Registered in read_c_lanes; the table word arrives with inputs[GLU_WAIT].
        wire [15:0] table_index=exponential_index({64'd0,absolute});
        reg [15:0] table_index_q;
        always @(posedge clk) table_index_q<=table_index;
        assign glu_lookup[16*v +: 16]=spare+(GLU_INDEX!=0 ? table_index_q : table_index);
        reciprocal_pipe #(.NW(48),.DW(32),.QB(17),.SIDE(65)) divide (
            .clk(clk),.reset(reset),.flush(flush),.in_valid(in_flight[GLU_WAIT+1]),
            .num(48'd70368744177664+{16'd0,divisor_q>>1}),.den(divisor_q),
            .in_side({bad_q,inputs[GLU_WAIT+1]}),.out_valid(dv),.quotient(q),
            .overflow(ovf),.out_side(side));
        always @(posedge clk) begin
            inputs[1]<={a,data_b_lanes[32*v +: 32]};
            for (gs=2; gs<=GLU_WAIT+1; gs=gs+1) inputs[gs]<=inputs[gs-1];
            divisor_q<=divisor;
            bad_q<=bad;
            factor_q<=factor;
            gate_q<=side[63:32];
            up0<=side[31:0];
            product<=gate_q*factor_q;
            up1<=up0;
            gated<=34'(rshift_round72({{22{product[49]}},product},16));
            up2<=up1;
            value<=gated*up2;
            bad1<=side[64] || ovf;
            bad2<=bad1;
            bad3<=bad2;
            bad4<=bad3;
            bad5<=bad4;
            rounded<=value_half[71:16];
            rounded_negative<=value[71];
            rounded_q<=rounded_negative ? -rounded[31:0] : rounded[31:0];
            bad6<=bad5 || rounded[55:32]!=0 || (rounded[31] && (!rounded_negative || rounded[30:0]!=0));
            if (reset || flush) begin
                in_flight<=0; p1<=0; p2<=0; p3<=0; p4<=0; p5<=0; p6<=0;
            end else begin
                in_flight<={in_flight[GLU_WAIT:1],c_glu}; p1<=dv; p2<=p1; p3<=p2; p4<=p3; p5<=p4; p6<=p5;
            end
        end
        assign glu_done[v]=p6;
        assign glu_bad[v]=bad6;
        assign glu_result[32*v +: 32]=rounded_q;
    end endgenerate

    // Rotate complete adjacent pairs. Scalar builds retain the two-cycle
    // coefficient sequence. A group never straddles a head boundary.
    //
    // Vector builds (ROT > 1) pipeline the rotation in four register stages:
    // operands, products, their sum, then the rounded value and its overflow flag.
    // Stage four drives the write port, so a group is written four cycles after it is
    // consumed and ROPE_DRAIN empties the pipeline before `done`.
    // The decoder runs RoPE in place (destination == source) or into a disjoint
    // range, so no later group reads a word an earlier group writes and the
    // delay cannot change a value (checked in simulation below). A fault in
    // stage four ends the command exactly as before: lanes before it are
    // written, the faulting lane, the rest of its group and every younger group
    // are not.
    localparam integer ROT = ATT_LANES%2==0 && HEAD_DIM%ATT_LANES==0 ? ATT_LANES : 1;
    reg [3:0] rope_valid;
    reg [15:0] rope_address1, rope_address2, rope_address3, rope_address4;
    wire rotate_group=ROT>1 && rope_valid[3];
    wire rope_busy=pending[K_ROPE] || waiting[K_ROPE1] || |rope_valid[2:0];
    wire [VLANES-1:0] rope_bad;
    wire [32*VLANES-1:0] rope_result;
    always @(posedge clk) begin
        if (reset || (abort && state != IDLE) || fault)
            rope_valid <= 0;
        else
            rope_valid <= {rope_valid[2:0], c_kind[K_ROPE]};
        rope_address1 <= dst + c_index;
        rope_address2 <= rope_address1;
        rope_address3 <= rope_address2;
        rope_address4 <= rope_address3;
    end
`ifndef SYNTHESIS
    // The pipelined rotation must not read a word an earlier group writes.
    always @(posedge clk)
        if (!reset && ROT>1 && state==IDLE && start && operation==ROPE && destination!=source &&
            {16'd0,destination} < {16'd0,source}+{16'd0,count} &&
            {16'd0,source} < {16'd0,destination}+{16'd0,count})
            $fatal(1, "scaled RoPE destination %0d partially overlaps source %0d (count %0d)",
                   destination, source, count);
`endif
    generate for (v=0;v<VLANES;v=v+1) begin: rotation
        if (ROT>1 && v<ROT) begin
            reg signed [31:0] a, b, coeff_a, coeff_b;
            reg signed [63:0] u, t;
            reg signed [31:0] value;
            reg bad;
            wire signed [31:0] cosine=data_b_lanes[32*(v/2) +: 32];
            wire signed [31:0] sine=data_c_lanes[32*(v/2) +: 32];
            wire signed [71:0] lhs={{8{u[63]}},u};
            wire signed [71:0] rhs={{8{t[63]}},t};
            reg signed [71:0] total;
            wire signed [71:0] rounded=rshift_round72(total,30);
            always @(posedge clk) begin
                a <= data_a_lanes[32*(v/2*2) +: 32];
                b <= data_a_lanes[32*(v/2*2+1) +: 32];
                coeff_a <= v%2==0 ? cosine : sine;
                coeff_b <= v%2==0 ? sine : cosine;
                u <= a*coeff_a;
                t <= b*coeff_b;
                total <= v%2==0 ? lhs-rhs : lhs+rhs;
                value <= rounded[31:0];
                bad <= rounded>72'sd2147483647 || rounded< -72'sd2147483648;
            end
            assign rope_result[32*v +: 32]=value;
            assign rope_bad[v]=bad;
        end else begin
            assign rope_result[32*v +: 32]=0;
            assign rope_bad[v]=0;
        end
    end endgenerate

    // ----- Weighted value sums -----
    // One bank per value lane and query parity, WROWS rows of {pair, group},
    // each with one registered read and one write port. ATT_ACCUM registers the
    // products and reads the old sums; the next cycle writes the new ones. The
    // same row returns only after ATT_LOAD and ATT_EXP for the next key, so no forwarding is needed. ATT_WRITE waits for the last write
    // (accum_busy), then reads one group per cycle for the divider.
    localparam integer GROUPS = HEAD_DIM / ATT_LANES;
    localparam integer WROWS = 4 * GROUPS;
    localparam integer WROW_BITS = $clog2(WROWS);
    initial if (GROUPS * ATT_LANES != HEAD_DIM)
        $fatal(1, "the vector lanes must divide HEAD_DIM");
    // accum_pre holds a consumed beat's operands, accum_busy its products.
    reg accum_pre, pre_first, pre_odd;
    reg [WROW_BITS-1:0] pre_row;
    reg [31:0] pre_even_prob, pre_odd_prob;
    reg accum_busy, accum_first, accum_odd;
    reg [WROW_BITS-1:0] accum_row;
    wire [WROW_BITS-1:0] weighted_row = accum_pre ? pre_row :
        WROW_BITS'(32'(q_cursor[2:1]) * GROUPS + 32'(index) / ATT_LANES);
    wire [VALUE_BITS*ATT_LANES-1:0] weighted_even, weighted_odd;
    always @(posedge clk) begin
        accum_pre <= !reset && !abort && !fault && c_kind[K_ACCUM];
        pre_first <= c_index == 0;
        pre_odd <= c_odd;
        pre_row <= WROW_BITS'(32'(c_pair) * GROUPS + 32'(c_lane_offset) / ATT_LANES);
        pre_even_prob <= prob[{c_pair,1'b0}];
        pre_odd_prob <= prob[{c_pair,1'b1}];
        accum_busy <= !reset && !abort && !fault && accum_pre;
        accum_first <= pre_first;
        accum_odd <= pre_odd;
        accum_row <= weighted_row;
    end
    generate for (v=0; v<ATT_LANES; v=v+1) begin: weighted_bank
        (* ram_style = "distributed" *) reg [VALUE_BITS-1:0] even [0:WROWS-1];
        (* ram_style = "distributed" *) reg [VALUE_BITS-1:0] odd [0:WROWS-1];
        reg signed [VALUE_BITS-1:0] even_q_sum, odd_q_sum, even_term, odd_term;
        reg signed [31:0] value;
        always @(posedge clk) begin
            value <= b_lanes[32*v +: 32];
            even_q_sum <= even[weighted_row];
            odd_q_sum <= odd[weighted_row];
            even_term <= VALUE_BITS'(value * $signed({1'b0,pre_even_prob}));
            odd_term <= VALUE_BITS'(value * $signed({1'b0,pre_odd_prob}));
            if (accum_busy)
                even[accum_row] <= (accum_first ? VALUE_BITS'(0) : even_q_sum) + even_term;
            if (accum_busy && accum_odd)
                odd[accum_row] <= (accum_first ? VALUE_BITS'(0) : odd_q_sum) + odd_term;
        end
        assign weighted_even[VALUE_BITS*v +: VALUE_BITS] = ATTENTION != 0 ? even_q_sum : '0;
        assign weighted_odd[VALUE_BITS*v +: VALUE_BITS] = ATTENTION != 0 ? odd_q_sum : '0;
    end endgenerate

    // Share one reciprocal across all output components of the current beat.
    // Registered with the sums it divides (ad_valid follows ad_issue by a cycle).
    wire [MASS_BITS-1:0] selected_total = mass[q_cursor];
    reg [MASS_BITS-1:0] ad_divisor;
    always @(posedge clk) ad_divisor <= selected_total | MASS_BITS'(selected_total == 0);
    wire ad_issue = ATTENTION != 0 && state == ATT_WRITE && !issue_done && !accum_busy && !accum_pre && !pending[K_ACCUM];
    reg ad_valid;       // the sums read for ad_issue are at the divider input
    always @(posedge clk) ad_valid <= !reset && !flush && ad_issue;
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && !flush && ad_valid && ad_divisor !== (selected_total == 0 ? MASS_BITS'(1) : selected_total))
            $fatal(1, "attention divisor changed after its sums were read");
`endif
    wire [VLANES-1:0] ad_negative;
    wire [(VALUE_BITS+1)*VLANES-1:0] ad_num;
    generate for (v=0; v<VLANES; v=v+1) begin: attention_inputs
        wire signed [VALUE_BITS-1:0] weight;
        if (v < ATT_LANES) begin: used
            assign weight = q_cursor[0] ? weighted_odd[VALUE_BITS*v +: VALUE_BITS] :
                                          weighted_even[VALUE_BITS*v +: VALUE_BITS];
        end else begin: unused
            assign weight = 0;
        end
        wire [VALUE_BITS-1:0] magnitude=weight[VALUE_BITS-1] ? -weight : weight;
        assign ad_negative[v]=weight[VALUE_BITS-1];
        assign ad_num[(VALUE_BITS+1)*v +: VALUE_BITS+1]={1'b0,magnitude}+{33'd0,ad_divisor>>1};
    end endgenerate
    // RMS_WRITE and ATT_WRITE never overlap, so one divider, wide enough for either,
    // serves both. A normalised value that needs 33 bits fails the range check below,
    // as an overflow of a 32-bit quotient would.
    localparam integer DIV_NW = VALUE_BITS + 1 > 64 ? VALUE_BITS + 1 : 64;
    localparam integer DIV_DW = MASS_BITS > 32 ? MASS_BITS : 32;
    reg div_valid;
    reg [DIV_NW*VLANES-1:0] div_num;
    reg [DIV_DW-1:0] div_den;
    reg [VLANES-1:0] div_negative;
    wire div_out_valid;
    wire [VLANES-1:0] div_bad, div_side;
    wire [33*VLANES-1:0] div_q;
    integer dn;
    always @(posedge clk) begin
        div_valid <= !reset && !flush && (ad_valid || rd_valid);
        div_den <= ad_valid ? DIV_DW'(ad_divisor) : DIV_DW'(rd_divisor);
        div_negative <= ad_valid ? ad_negative : rd_negative;
        for (dn = 0; dn < VLANES; dn = dn + 1)
            div_num[DIV_NW*dn +: DIV_NW] <= ad_valid ? DIV_NW'(ad_num[(VALUE_BITS+1)*dn +: VALUE_BITS+1]) :
                                                       DIV_NW'(rd_num[64*dn +: 64]);
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && !flush && ad_valid && rd_valid)
            $fatal(1, "attention and normalisation need the divider in the same cycle");
`endif
    reciprocal_pipe #(.NW(DIV_NW), .DW(DIV_DW), .QB(33), .SIDE(VLANES), .LANES(VLANES)) shared_div (
        .clk(clk), .reset(reset), .flush(flush), .in_valid(div_valid), .num(div_num), .den(div_den),
        .in_side(div_negative), .out_valid(div_out_valid), .quotient(div_q),
        .overflow(), .past_word(div_bad), .out_side(div_side));

    // RMS_MEAN: floor(sum of squares / length), once per vector.
    wire ds_done, ds_overflow, ds_busy;
    wire [63:0] ds_quotient;
    // A power-of-two length needs only a shift, which gives the same floor.
    reg mean_shift, mean_shifted;
    reg [3:0] length_log2;
    reg [63:0] mean_value;
    integer lb;
    always @(posedge clk) begin
        mean_shift <= length != 0 && (length & (length - 1'b1)) == 0;
        for (lb = 0; lb < 16; lb = lb + 1) if (length[lb]) length_log2 <= 4'(lb);
        mean_value <= 64'(sum[79:0] >> length_log2);
        mean_shifted <= state == RMS_MEAN && mean_shift;
    end
    wire mean_done = mean_shifted || ds_done;
    wire [63:0] mean_square = mean_shift ? mean_value : ds_quotient;
    div_seq #(.NW(80), .DW(16), .QB(64)) mean_div (
        .clk(clk), .reset(reset), .start(state == RMS_MEAN && !mean_shift), .num(sum[79:0]), .den(length),
        .busy(ds_busy), .done(ds_done), .quotient(ds_quotient), .overflow(ds_overflow));

    // ----- HEAD_RMS: mean, epsilon and root of each vector, in a unit a vector -----
    wire head_hold;                                // the root of the next vector to scale is not ready
    generate if (BATCHED != 0) begin : head_roots
        localparam integer UNITS = 16;
        reg sum_valid, mean_valid;
        reg [79:0] sum_q;
        reg [63:0] mean_q;
        reg [4:0] next_unit;
        reg [UNITS-1:0] ready;
        reg [3:0] scaled_unit;
        wire [31:0] unit_root [0:UNITS-1];
        wire [UNITS-1:0] unit_zero;
        always @(posedge clk) begin
            sum_valid <= !pipe_kill && m3_rms && m3_end;
            sum_q <= 80'(sum + m3_sum);
            mean_valid <= !pipe_kill && sum_valid;
            mean_q <= 64'(sum_q >> LANE_BITS) + {32'd0, data_c};
            if (state == IDLE) next_unit <= 0;
            else if (mean_valid) next_unit <= next_unit + 1'b1;
            scaled_unit <= 4'(c_index >> LANE_BITS);
        end
        genvar hu;
        for (hu = 0; hu < UNITS; hu = hu + 1) begin : unit
            reg [63:0] left, part, step;
            reg [31:0] value;
            reg busy, finished, zero;
            wire [63:0] trial = part | step;
            wire fits = left >= trial;
            always @(posedge clk) begin
                if (pipe_kill || state == IDLE) begin
                    busy <= 0;
                    finished <= 0;
                    ready[hu] <= 0;
                end else if (mean_valid && next_unit == 5'(hu)) begin
                    busy <= 1;
                end else begin
                    if (busy && step[0]) begin
                        busy <= 0;
                        finished <= 1;
                    end
                    if (finished) ready[hu] <= 1;
                end
                zero <= value == 0;
                if (mean_valid && next_unit == 5'(hu)) begin
                    left <= mean_q;
                    part <= 0;
                    step <= 64'd1 << 62;
                    value <= 0;
                end else if (busy) begin
                    // As RMS_ROOT: one result bit a cycle, from the top.
                    left <= fits ? left - trial : left;
                    part <= (part >> 1) | (fits ? step : 64'd0);
                    step <= step >> 2;
                    value <= {value[30:0], fits};
                end
            end
            assign unit_root[hu] = value;
            assign unit_zero[hu] = zero;
        end
        assign head_divisor = unit_zero[scaled_unit] ? 32'd1 : unit_root[scaled_unit];
        assign head_hold = heads_mode && !ready[4'(index >> LANE_BITS)];
    end else begin : no_head_roots
        assign head_divisor = 32'd1;
        assign head_hold = 1'b0;
    end endgenerate

    // ----- Quantised output packing -----
    wire vector_output = state==QPACK || state==RMS_WRITE || state==ATT_WRITE || state==GLU_WRITE || rotate_group;
    // A beat must end on a packed word boundary or fit within one word.
    localparam integer PACK_LANES = VLANES<2 ? 1 : VLANES<4 ? 2 : (VLANES/4)*4;
    wire [15:0] stride = state==QPACK && !emit_remainder ? PACK_LANES[15:0] :
                         state==GLU_WRITE ? GLU_LANES[15:0] : VLANES[15:0];
    wire [16:0] issue_next = {1'b0,index}+{1'b0,stride};
    wire out_last = {1'b0,out_index}+{1'b0,stride} >= {1'b0,elem_count};
    wire [VLANES-1:0] result_bad, active_result;
    wire [32*VLANES-1:0] result_vector;
    wire [8*VLANES-1:0] bytes_out;
    generate for (v=0;v<VLANES;v=v+1) begin: scale_outputs
        wire [31:0] source_word=qd_source[32*v +: 32];
        wire signed [7:0] value=qd_value[v];
        wire signed [40:0] residual=$signed({{9{source_word[31]}},source_word})-qd_product[v];
        wire negative=div_side[v];
        wire [32:0] magnitude=div_q[33*v +: 33];
        wire bad=div_bad[v];                       // past a signed 32-bit word
        assign active_result[v]=rotate_group ? v<ROT : v<stride && {16'd0,out_index}+v < {16'd0,elem_count};
        assign result_bad[v]=rotate_group ? rope_bad[v] : state==GLU_WRITE ? glu_bad[v] : state==QPACK ? qd_ovf[v] : bad;
        assign bytes_out[8*v +: 8]=active_result[v] ? value : 8'd0;
        assign result_vector[32*v +: 32]=rotate_group ? rope_result[32*v +: 32] :
                                          state==GLU_WRITE ? glu_result[32*v +: 32] : state==QPACK ? residual[31:0] :
                                          negative ? -magnitude[31:0] : magnitude[31:0];
    end endgenerate
    wire [31:0] packed_next=packed_word | (32'(bytes_out) << (8*out_index[1:0]));
    wire pack_ready=out_last || (32'(out_index[1:0])+PACK_LANES>=4);
    // A beat is written up to its first fault. Lanes are active from 0 up without gaps, so lane 0
    // alone says whether anything is written. Each lane looks at all before it at once.
    wire [VLANES-1:0] lane_fault = active_result & result_bad;
    wire [VLANES-1:0] lane_good;
    generate for (v=0;v<VLANES;v=v+1) begin: prefix
        assign lane_good[v] = active_result[v] && !(|lane_fault[v:0]);
    end endgenerate
    integer wlane;
    reg signed [95:0] result;

    // ----- HIGHLOW: the remainder of the first pass and its largest magnitude -----
    reg split_mode, second_pass;
    assign low_pass = BATCHED != 0 && second_pass;
    wire low_settled;
    wire [31:0] low_maximum;
    generate if (BATCHED != 0) begin : low_part
        localparam integer ROWS = 4096 / VLANES, LB = $clog2(ROWS), VB = $clog2(VLANES);
        initial if (VLANES < 4 || VLANES % 4 != 0 || VLANES > HEAD_DIM)
            $fatal(1, "batched commands need a multiple of four lanes, no more than a head");
        (* ram_style = "block" *) reg [32*VLANES-1:0] buffer [0:ROWS-1];
        reg put;
        reg [LB-1:0] put_row, get_row;
        reg [32*VLANES-1:0] put_words, got [1:SCRATCH_LATENCY];   // as late as the scratch
        integer lg;
        reg [2:0] settling;
        reg [31:0] magnitude [0:VLANES-1], quarter [0:3], best, highest;
        reg [31:0] largest;
        integer lw, lq;
        always @(posedge clk) begin
            put <= !pipe_kill && state == QPACK && split_mode && !second_pass && qd_out_valid;
            put_row <= LB'(out_index >> VB);
            for (lw = 0; lw < VLANES; lw = lw + 1) begin
                put_words[32*lw +: 32] <= active_result[lw] ? result_vector[32*lw +: 32] : 32'd0;
                magnitude[lw] <= put_words[32*lw+31] ? -put_words[32*lw +: 32] : put_words[32*lw +: 32];
            end
            if (put) buffer[put_row] <= put_words;
            get_row <= LB'(index >> VB);
            got[1] <= buffer[get_row];
            for (lg = 2; lg <= SCRATCH_LATENCY; lg = lg + 1) got[lg] <= got[lg-1];
            settling <= pipe_kill ? 3'd0 : {settling[1:0], put};
            for (lq = 0; lq < 4; lq = lq + 1) begin
                largest = 0;
                for (lw = 0; lw < VLANES / 4; lw = lw + 1)
                    if (magnitude[lq*(VLANES/4) + lw] > largest) largest = magnitude[lq*(VLANES/4) + lw];
                quarter[lq] <= largest;
            end
            largest = 0;
            for (lq = 0; lq < 4; lq = lq + 1) if (quarter[lq] > largest) largest = quarter[lq];
            best <= largest;
            if (state == IDLE) highest <= 0;
            else if (settling[2] && best > highest) highest <= best;
        end
        // put, magnitude, quarter, best: `highest` holds everything one cycle later.
        reg settled_q;
        always @(posedge clk) settled_q <= state == QLOW && !put && settling == 0;
        assign low_settled = settled_q;
        assign low_maximum = highest;
        assign low_words = got[SCRATCH_LATENCY];
    end else begin : no_low_part
        assign low_settled = 1'b1;
        assign low_maximum = 32'd0;
        assign low_words = '0;
    end endgenerate

    // ----- Next state (ignores `invalid`) -----
    // The state, index and lane name the element whose reads are issued.
    wire output_fire = rotate_group || (state == QPACK && qd_out_valid) || (state == RMS_WRITE && div_out_valid) ||
                       (state == GLU_WRITE && glu_done[0]) || (state == ATT_WRITE && div_out_valid);
    always @* begin
        n_state = state;
        n_index = index;
        n_lane = lane;
        case (state)
            IDLE: if (start) begin
                n_index = 0;
                n_lane = 0;
                case (operation)
                    QUANTIZE, REMAINDER: n_state = QMAX;
                    HIGHLOW: n_state = BATCHED != 0 ? QMAX : IDLE;
                    RMS: n_state = RMS_SUM;
                    HEAD_RMS: n_state = BATCHED != 0 ? RMS_SUM : IDLE;
                    ROPE: n_state = ROT>1 ? ROPE_WRITE : ROPE_FIRST;
                    RESTORE: n_state = UNPACK;
                    RESIDUAL: n_state = ADD_WRITE;
                    SWIGLU: n_state = GLU_WRITE;
                    default: n_state = ATTENTION != 0 ? ATT_DOT : IDLE;
                endcase
            end
            QMAX: if (vector_last) begin
                n_index = 0;
                n_state = QMAX_DRAIN;
            end else
                n_index = index + VLANES[15:0];
            QMAX_DRAIN: if (!pending[K_MAX] && !m1_max && !late_max) n_state = QSTEP;
            QSTEP: if (step_ready) n_state = QPACK;
            QPACK: begin
                if (!issue_done) n_index = issue_next >= {1'b0,elem_count} ? elem_count : issue_next[15:0];
                if (qd_out_valid && out_last) begin
                    n_state = split_mode && !second_pass ? QLOW : IDLE;
                    n_index = 0;
                end
            end
            QLOW: if (low_settled) n_state = QSTEP;
            RMS_SUM: if (vector_last) begin
                n_index = 0;
                n_state = RMS_DRAIN;
            end else
                n_index = index + VLANES[15:0];
            RMS_DRAIN: if (!pending[K_RMS] && !m1_rms && !late_rms) n_state = heads_mode ? RMS_WRITE : RMS_MEAN;
            RMS_MEAN: n_state = RMS_MEAN_WAIT;
            RMS_MEAN_WAIT: if (mean_done) n_state = RMS_ROOT;
            RMS_ROOT: if (root_bit == 1) n_state = RMS_WRITE;
            ROPE_FIRST: n_state = ROPE_WRITE;
            ROPE_DRAIN: if (!rope_busy) n_state = IDLE;
            ROPE_WRITE: if (ROT>1) begin
                    if ({16'd0,index}+ROT >= {16'd0,length}) n_state=ROPE_DRAIN;
                    else n_index=index+16'(ROT);
                end else if (last) n_state = ROPE_DRAIN;
                else begin
                    n_index = index + 1'b1;
                    n_state = ROPE_FIRST;
                end
            UNPACK: if (last) n_state = UNPACK_DRAIN;
                    else n_index = index + 1'b1;
            UNPACK_DRAIN, ADD_DRAIN: if (!pending[K_UNPACK] && !pending[K_ADD]) n_state = IDLE;
            ADD_WRITE: if (vector_last) n_state = ADD_DRAIN;
                else n_index = index + VLANES[15:0];
            RMS_WRITE, GLU_WRITE: begin
                if (!issue_done && !head_hold) n_index = issue_next >= {1'b0,elem_count} ? elem_count : issue_next[15:0];
                if (output_fire && out_last) n_state = IDLE;
            end
            ATT_DOT: if (!final_pair) n_lane=lane;
            else if (attention_last_lane) begin
                n_lane = 0;
                n_state = ATT_SCORE;
            end else
                n_lane = lane + LANE_BITS'(ATT_LANES);
            ATT_SCORE: if (!final_pair) n_state=ATT_SCORE;
            else if (last) begin
                n_index = 0;
                n_state = ATT_DRAIN;
            end else begin
                n_index = index + 1'b1;
                n_lane = 0;
                n_state = ATT_DOT;
            end
            ATT_DRAIN: if (!score_busy) n_state = ATT_LOAD;
            ATT_LOAD: if (q_cursor == last_q) n_state = ATT_EXP;
            ATT_EXP: if (exp_wait == 2'd2) begin
                n_lane = 0;
                n_state = ATT_ACCUM;
            end
            ATT_ACCUM: if (!final_pair) n_lane=lane;
            else if (attention_last_lane) begin
                n_lane = 0;
                if (last) begin
                    n_index = 0;
                    n_state = ATT_WRITE;
                end else begin
                    n_index = index + 1'b1;
                    n_state = ATT_LOAD;
                end
            end else
                n_lane = lane + LANE_BITS'(ATT_LANES);
            ATT_WRITE: begin
                if (ad_issue) n_index = issue_next >= {1'b0,elem_count} ? elem_count : issue_next[15:0];
                if (output_fire && out_last) begin
                    n_index = 0;
                    if (q_cursor==last_q) n_state = IDLE;
                end
            end
            default: n_state = IDLE;
        endcase
        // A stalled stream cycle repeats the current element.
        if (stall) begin
            n_state = state;
            n_index = index;
            n_lane = lane;
        end
    end

    assign issue_kind[K_MAX] = state == QMAX;
    assign issue_kind[K_RMS] = state == RMS_SUM;
    assign issue_kind[K_DOT] = ATTENTION != 0 && state == ATT_DOT && !stall;
    assign issue_kind[K_SCORE] = ATTENTION != 0 && state == ATT_SCORE;
    assign issue_kind[K_PACK] = state == QPACK && !issue_done;
    assign issue_kind[K_SCALE] = state == RMS_WRITE && !issue_done && !head_hold;
    assign issue_kind[K_GLU] = state == GLU_WRITE && !issue_done;
    assign issue_kind[K_ROPE] = ROT > 1 && state == ROPE_WRITE;
    assign issue_kind[K_UNPACK] = state == UNPACK;
    assign issue_kind[K_ADD] = state == ADD_WRITE;
    assign issue_kind[K_ACCUM] = ATTENTION != 0 && state == ATT_ACCUM && !stall;
    assign issue_kind[K_ROPE1] = ROT == 1 && (state == ROPE_FIRST || state == ROPE_WRITE);
    assign issue_kind[K_PROB] = x3_valid;
    // The scalar rotation issues two reads per element; the second one writes.
    reg [READ_LATENCY:1] d_second;
    always @(posedge clk) d_second <= {d_second[READ_LATENCY-1:1], state == ROPE_WRITE};
    // Vector builds never issue K_ROPE1; the constant removes the scalar products.
    wire c_rope_first = ROT == 1 && c_kind[K_ROPE1] && !d_second[READ_LATENCY];
    wire c_rope_write = ROT == 1 && c_kind[K_ROPE1] && d_second[READ_LATENCY];

    // ----- Read addresses, registered per lane -----
    wire [15:0] rope_pair = (index % HEAD_SIZE) >> 1;
    reg [15:0] request_a, request_b;
    integer ra;
    always @* begin
        request_a = src + index;
        request_b = aux + index;
        base_read_c = spare;
        case (state)
            UNPACK: begin
                request_a = src + (index >> 2);
                request_b = aux + (index >> 2);
            end
            ROPE_FIRST, ROPE_WRITE: begin
                request_a = src + (index & 16'hfffe);
                request_b = ROT>1 ? aux+rope_pair : request_a + 1'b1;
                base_read_c = aux + rope_pair +
                         ((ROT>1 || index[0] == (state == ROPE_FIRST)) ? PAIRS : 16'd0);
            end
            ATT_DOT: begin
                request_a = src + lane_offset + 16'(pair_index)*2*HEAD_SIZE;
                request_b = last_q!=0 ? request_a + HEAD_SIZE :
                            aux + index * HEAD_SIZE + lane_offset;
            end
            RMS_WRITE: if (heads_mode) request_b = aux + index % HEAD_SIZE;
            ATT_ACCUM: request_b = spare + index * HEAD_SIZE + lane_offset;
            default: begin end
        endcase
        if (x3_valid) base_read_c = table_addr + x3_index;
    end
    always @(posedge clk)
        for (ra = 0; ra < VLANES; ra = ra + 1) begin
            read_a_lanes[16*ra +: 16] <= request_a + 16'(ra);
            read_b_lanes[16*ra +: 16] <= request_b + 16'(ra);
            read_c_lanes[16*ra +: 16] <= state == GLU_WRITE ? glu_lookup[16*ra +: 16] : base_read_c + 16'(ra);
        end

    always @* begin
        wlane = 0;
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
                write_enable = !emit_remainder && step_ready;
            end
            QPACK, RMS_WRITE, ATT_WRITE, GLU_WRITE, ROPE_FIRST, ROPE_WRITE, ROPE_DRAIN: begin
                if (state==ROPE_FIRST || state==ROPE_WRITE || state==ROPE_DRAIN) write_address=ROT>1 ? rope_address4 : dst+c_index;
                if (state==ATT_WRITE) write_address=dst+16'(q_cursor)*HEAD_SIZE+out_index;
                // Complete the prefix before the first fault, even mid-beat.
                invalid = output_fire && |lane_fault;
                write_mask = output_fire ? lane_good : '0;
                write_enable = output_fire && lane_good[0];
                write_data_lanes=result_vector;
                if (state==QPACK && !emit_remainder) begin
                    write_address=dst+(out_index>>2);
                    write_mask=0;
                    write_data_lanes=0;
                    if (PACK_LANES<4) write_data_lanes[31:0]=packed_next;
                    else write_data_lanes=(32*VLANES)'(bytes_out);
                    for (wlane=0;wlane<(VLANES+3)/4;wlane=wlane+1)
                        write_mask[wlane]=output_fire && pack_ready && !invalid && active_result[4*wlane];
                    write_enable = output_fire && pack_ready && !invalid && active_result[0];
                end
                if (c_rope_write) begin
                    result=96'(rshift_round72(rope_value,30));
                    write_enable=1;
                    write_mask=1;
                end
            end
            UNPACK, UNPACK_DRAIN: begin
                write_address = late_address;
                result = 96'(unpack_sum);
                invalid = late_valid && (unpack_negative || unpack_overflow);
                write_enable = late_valid;
            end
            ADD_WRITE, ADD_DRAIN: begin
                write_address = late_address;
                write_enable = late_valid;
                write_mask = add_mask;
                invalid = late_valid && add_overflow;
            end
            default: begin end
        endcase
        if (c_kind[K_PROB]) invalid = data_c == 0 || data_c > Q30_U;
        write_data = result[31:0];
        if (write_enable && state != ADD_WRITE && state != ADD_DRAIN && state != UNPACK && state != UNPACK_DRAIN &&
            (result > 96'sd2147483647 || result < -96'sd2147483648))
            invalid = 1;
        add_lane = 0;
        if (state == ADD_WRITE || state == ADD_DRAIN)
            for (add_lane = 0; add_lane < VLANES; add_lane = add_lane + 1)
                write_data_lanes[32*add_lane +: 32] = add_sum[add_lane][31:0];
        else if (!vector_output)
            write_data_lanes[31:0] = write_data;
        if (invalid && !vector_output)
            write_enable = 0;
        if (fault) begin
            write_enable = 0;
            write_mask = 0;
            invalid = 0;
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            done_q <= 0;
            error_q <= 0;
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
            last_q<=0;
            q_cursor<=0;
            pair_index<=0;
            emit_remainder <= 0;
            heads_mode <= 0;
            split_mode <= 0;
            second_pass <= 0;
            packed_word <= 0;
            root <= 0;
            root_bit <= 0;
            sum <= 0;
            attention_second_pass <= 0;
            streaming <= 0;
            exp_wait <= 0;
            fault <= 0;
            step_wait <= 0;
        end else begin
            done_q <= 0;
            fault <= invalid && !(abort && state != IDLE);
            if (fault) begin
                error_q <= 1;
                state <= IDLE;
                streaming <= 0;
            end else if (abort && state != IDLE) begin
                error_q <= 1;
                done_q <= 1;
                state <= IDLE;
                streaming <= 0;
            end else begin
                state <= n_state;
                index <= n_index;
                lane <= n_lane;
                step_wait <= state == QSTEP ? step_wait + 1'b1 : 2'd0;
                exp_wait <= state == ATT_EXP ? exp_wait + 1'b1 : 2'd0;
                if (c_rope_first) sum <= {{32{lane_ropeproduct[63]}}, lane_ropeproduct};
                if (c_kind[K_PROB]) begin
                    prob[c_query]<=data_c;
                    mass[c_query]<=mass[c_query]+MASS_BITS'(data_c);
                end
                if (!stall) case (state)
                    IDLE: if (start) begin
                        error_q <= 0;
                        emit_remainder <= operation == REMAINDER;
                        heads_mode <= BATCHED != 0 && operation == HEAD_RMS;
                        split_mode <= BATCHED != 0 && operation == HIGHLOW;
                        second_pass <= 0;
                        src <= source;
                        dst <= destination;
                        aux <= auxiliary;
                        spare <= extra;
                        table_addr <= table_base;
                        length <= count;
                        out_index <= 0;
                        elem_count <= count;
                        last_q<=last_query;
                        q_cursor<=0;
                        pair_index<=0;
                        streaming <= ATTENTION != 0 && stream_mode;
                        sum <= 0;
                        root <= 0;
                        root_bit <= 0;
                        case (operation)
                            QUANTIZE, REMAINDER, HIGHLOW: begin
                                maximum <= 0;
                                packed_word <= 0;
                            end
                            RMS, HEAD_RMS, ROPE, RESIDUAL, SWIGLU, RESTORE: begin end
                            default: begin
                                attention_second_pass <= 0;
                                for (q=0;q<8;q=q+1)
                                    mass[q]<=0;
                            end
                        endcase
                    end
                    QMAX, QMAX_DRAIN: begin
                        if (m3_max && m3_abs_max > maximum)
                            maximum <= m3_abs_max;
                    end
                    QSTEP: if (step_ready) step_size <= next_step == 0 ? 32'd1 : next_step;
                    QPACK: begin
                        if (qd_out_valid) begin
                            packed_word <= write_enable ? 32'd0 : packed_next;
                            out_index <= out_index + stride;
                            if (out_last) begin
                                if (split_mode && !second_pass) begin
                                    second_pass <= 1;
                                    dst <= spare;
                                    aux <= table_addr;
                                    out_index <= 0;
                                    packed_word <= 0;
                                end else
                                    done_q <= 1;
                            end
                        end
                    end
                    QLOW: maximum <= low_maximum;
                    RMS_SUM, RMS_DRAIN: if (m3_rms) sum <= m3_end ? 96'sd0 : sum + m3_sum;
                    RMS_MEAN_WAIT: if (mean_done) begin
                        root_left <= mean_square + {32'd0, data_c};
                        root_part <= 0;
                        root_step <= 64'd1 << 62;
                        root_bit <= 32'h80000000;
                    end
                    RMS_ROOT: begin
                        root <= accepted_root;
                        root_left <= root_fits ? root_left - root_trial : root_left;
                        root_part <= (root_part >> 1) | (root_fits ? root_step : 64'd0);
                        root_step <= root_step >> 2;
                        root_bit <= root_bit >> 1;
                    end
                    ROPE_WRITE, ROPE_DRAIN: if (n_state==IDLE) done_q<=1;
                    UNPACK_DRAIN, ADD_DRAIN: if (n_state==IDLE) done_q <= 1;
                    RMS_WRITE, GLU_WRITE: begin
                        if (output_fire) begin
                            out_index <= out_index + stride;
                            if (out_last)
                                done_q <= 1;
                        end
                    end
                    ATT_DOT: pair_index<=next_pair;
                    ATT_SCORE: begin
                        pair_index<=next_pair;
                        if (last && final_pair) attention_second_pass<=1;
                    end
                    ATT_LOAD: q_cursor<=q_cursor==last_q ? 0 : q_cursor+1'b1;
                    ATT_ACCUM: begin
                        pair_index<=next_pair;
                        if (final_pair && attention_last_lane && last) begin
                            out_index <= 0;
                            elem_count <= HEAD_DIM[15:0];
                        end
                    end
                    ATT_WRITE: begin
                        if (output_fire) begin
                            out_index <= out_index + stride;
                            if (out_last && q_cursor!=last_q) begin
                                out_index <= 0;
                                q_cursor<=q_cursor+1'b1;
                            end else if (out_last)
                                done_q <= 1;
                        end
                    end
                    default: begin end
                endcase
            end
        end
    end
endmodule
