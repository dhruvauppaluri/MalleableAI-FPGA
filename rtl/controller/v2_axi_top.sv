`timescale 1ns/1ps

// Hardware command transport v1. A PREFETCH may overlap independent GEMV or
// STREAM_GEMV. Tagged completion remains valid until accepted. Reset after a
// failed descriptor.
//
// AXI paths: the 32-bit m_axi port serves descriptors, activations and
// gathers. HBM_LANES wide lanes (one per HBM pseudo-channel) carry the weight
// stream, which goes straight into the stream_gemv lanes without touching
// scratch, and the sequence state engine (SEQ_CFG / SEQ_APPEND / SEQ_ATTEND,
// ADR-0014), which keeps KV in external memory and streams it into the
// attention unit. Both are striped over every lane; hbm_lane_fabric arbitrates
// each lane, critical (consumer-blocked) requests first.
module v2_axi_top #(
    parameter integer LANES = 4,
    parameter integer MATRIX_COLUMNS = 1,
    parameter integer LOCAL_WORDS = 256,
    parameter integer HEAD_DIM = 4,
    parameter integer STREAM_BYTES = 32,
    parameter integer STREAM_TOKENS = 4,
    parameter integer STREAM_MAX_COLUMNS = 4096,
    parameter integer STREAM_OUTSTANDING = 4,
    // 0 streams weights over the lanes, STREAM_BYTES a cycle. Otherwise weights use
    // this many 32-byte ports of their own and wide_gemv (ADR-0018), and matrix
    // addresses count wide beats of 32 * WIDE_PORTS bytes.
    parameter integer WIDE_PORTS = 0,
    parameter integer WIDE_PORT_BITS = WIDE_PORTS == 0 ? 1 : WIDE_PORTS,
    parameter integer VECTOR_LANES = 4,
    // 1 keeps the original column GEMV/GEMM, legacy vector/attention operations
    // and their opcodes (used by the regression suites). 0 is the product build:
    // weight streaming, gather, scaled vector operations and telemetry only.
    parameter integer LEGACY_OPS = 0,
    parameter integer SCRATCH_BANKS = 8,
    // 1 maps the product scratch to UltraRAM instead of block RAM.
    parameter integer SCRATCH_ULTRA = 0,
    // Sequence state engine: address width of the s_axi port, layers with a
    // descriptor, position width of SEQ commands, attention score buffer.
    parameter integer ADDR_BITS = 34,
    parameter integer SEQ_LAYERS = 32,
    parameter integer SEQ_TAIL_WORDS=1024,
    parameter integer SEQ_BLOCK_TOKENS = 32, SEQ_PID_BITS = 7, SEQ_SID_BITS = 2,
    parameter integer SEQ_POS_BITS = 24,
    parameter integer SCORE_WORDS = 4096,
    // 1 keeps keys and values as bytes (ADR-0019): kv8_unit attends, the state engine
    // stores HEAD_DIM / 4 packed words an entry, and its addresses rotate over the lanes
    // every 512 bytes, so that a short history already reads from all of them.
    parameter integer KV8 = 0,
    // 2 adds side B, a second scratch memory, vector unit and attention unit, for a
    // second position in the same step (ADR-0021, LANE_MODE). 3 adds side C (ADR-0027).
    parameter integer SIDES = 1,
    // 1 adds the commands that do the work of several (ADR-0022): HEAD_RMS, HIGHLOW and the
    // merging weight pass.
    parameter integer BATCHED = 0,
    // 1 adds the pick (ADR-0024): the row of the output head with the largest result.
    parameter integer PICK = 0,
    // HBM lanes (ADR-0014): weights and sequence state are striped over
    // HBM_LANES ports in LANE_STRIPE-byte chunks; bursts are at most
    // LANE_MAX_BURST beats (16 for native AXI3 pseudo-channel ports).
    parameter integer HBM_LANES = 1,
    parameter integer LANE_STRIPE = 4096,
    parameter integer LANE_MAX_BURST = 128,
    parameter integer LANE_LOCAL_ADDRESSING = 0,
    // Write data leaves in 32-byte pieces, STREAM_BYTES/32 for each beat of the address, in
    // the low bits of hbm_wdata and hbm_wstrb.
    parameter integer NARROW_WRITES = 0
) (
    input wire clk,
    input wire reset,
    input wire command_valid,
    output wire command_ready,
    input wire [127:0] command,
    output wire completion_valid,
    input wire completion_ready,
    output wire completion_error,
    output wire [7:0] completion_tag,

    output wire [31:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen,
    output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,
    output wire m_axi_arvalid,
    input wire m_axi_arready,
    input wire [31:0] m_axi_rdata,
    input wire [1:0] m_axi_rresp,
    input wire m_axi_rlast,
    input wire m_axi_rvalid,
    output wire m_axi_rready,

    output wire [31:0] m_axi_awaddr,
    output wire [7:0] m_axi_awlen,
    output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,
    output wire m_axi_awvalid,
    input wire m_axi_awready,
    output wire [31:0] m_axi_wdata,
    output wire [3:0] m_axi_wstrb,
    output wire m_axi_wlast,
    output wire m_axi_wvalid,
    input wire m_axi_wready,
    input wire [1:0] m_axi_bresp,
    input wire m_axi_bvalid,
    output wire m_axi_bready,

    // HBM lanes (lane-major buses): striped weight and sequence-state reads,
    // sequence-state writes.
    output wire [HBM_LANES*ADDR_BITS-1:0] hbm_araddr,
    output wire [HBM_LANES*8-1:0] hbm_arlen,
    output wire [HBM_LANES*3-1:0] hbm_arsize,
    output wire [HBM_LANES*2-1:0] hbm_arburst,
    output wire [HBM_LANES-1:0] hbm_arvalid,
    input wire [HBM_LANES-1:0] hbm_arready,
    // Weight ports (WIDE_PORTS != 0): addresses in 32-byte beats, data always taken.
    output wire [WIDE_PORT_BITS*29-1:0] wide_araddr,
    output wire [WIDE_PORT_BITS*4-1:0] wide_arlen,
    output wire [WIDE_PORT_BITS-1:0] wide_arvalid,
    input wire [WIDE_PORT_BITS-1:0] wide_arready,
    input wire [WIDE_PORT_BITS*256-1:0] wide_rdata,
    input wire [WIDE_PORT_BITS-1:0] wide_rerror, wide_rlast, wide_rvalid,
    input wire [HBM_LANES*8*STREAM_BYTES-1:0] hbm_rdata,
    input wire [HBM_LANES*2-1:0] hbm_rresp,
    input wire [HBM_LANES-1:0] hbm_rlast,
    input wire [HBM_LANES-1:0] hbm_rvalid,
    output wire [HBM_LANES-1:0] hbm_rready,
    output wire [HBM_LANES*ADDR_BITS-1:0] hbm_awaddr,
    output wire [HBM_LANES*8-1:0] hbm_awlen,
    output wire [HBM_LANES*3-1:0] hbm_awsize,
    output wire [HBM_LANES*2-1:0] hbm_awburst,
    output wire [HBM_LANES-1:0] hbm_awvalid,
    input wire [HBM_LANES-1:0] hbm_awready,
    output wire [HBM_LANES*8*STREAM_BYTES-1:0] hbm_wdata,
    output wire [HBM_LANES*STREAM_BYTES-1:0] hbm_wstrb,
    output wire [HBM_LANES-1:0] hbm_wlast,
    output wire [HBM_LANES-1:0] hbm_wvalid,
    input wire [HBM_LANES-1:0] hbm_wready,
    input wire [HBM_LANES*2-1:0] hbm_bresp,
    input wire [HBM_LANES-1:0] hbm_bvalid,
    output wire [HBM_LANES-1:0] hbm_bready
);
    localparam integer HEAD_WORDS = HEAD_DIM / 4;
    localparam [7:0] CONFIG_UPDATE = 1, DMA_LOAD = 2, GEMV = 3,
                     DMA_STORE = 4, SYNC = 5, PREFETCH = 6, VECTOR_OP = 7, ATTENTION = 8, CACHE_WRITE = 9, CACHE_READ = 10, GEMM = 11;
    localparam [7:0] STREAM_GEMV = 12, DMA_GATHER = 13, COUNTER_SNAPSHOT = 14, STREAM_GEMV_Q16 = 15;
    localparam [7:0] SEQ_SEED=25, SEQ_OPEN=26, SEQ_CLOSE=27, SEQ_COPY=28, SEQ_SPILL=29, SEQ_RESTORE=30, LANE_MODE=31;
    localparam [7:0] SEQ_CFG = 16, SEQ_ATTEND = 17, SEQ_APPEND = 18, HEAD_GATHER = 19;
    localparam integer COUNTERS = 15;
    localparam [7:0] ARGMAX = 1, REQUANTIZE = 2, EMBED = 3, RMS = 4, ROPE = 5,
                     RESIDUAL = 6, SWIGLU = 7, COPY = 8, ATTEND = 9;
    localparam [7:0] SCALED_QUANTIZE = 11, SCALED_RMS = 12, SCALED_ROPE = 13,
                     SCALED_RESIDUAL = 14, SCALED_SWIGLU = 15, SCALED_ATTEND = 16, SCALED_REMAINDER = 17, RESTORE_EMBED = 18,
                     KV_PACK = 19, HEAD_RMS = 20, HIGHLOW = 21;
    localparam [7:0] SEQ_READ = 20, SEQ_WRITE = 21, SEQ_COMMIT = 22, SEQ_ROLLBACK = 23, SEQ_PREFETCH = 24;
    localparam [4:0] IDLE = 0, DMA_WAIT = 1, DOT_START = 2,
                     DOT_TILE = 3, DOT_WAIT = 4, VECTOR_ARGMAX = 5, VECTOR_REQUANTIZE = 6, TRANSFORMER_WAIT = 7,
                     STREAM_WAIT = 8, COUNTER_WRITE = 9, GATHER_INDEX = 10,
                     SEQ_WAIT = 11, SEQ_ATTEND_WAIT = 12, SLOT_READ = 13, SLOT_WRITE = 14,
                     GATHER_ADDRESS = 15, GATHER_ISSUE = 16;

    // ----- Registered command decode -----
    // Three register stages separate the command port from every side effect:
    //   cmd       copy of the port, taken in the first cycle the command waits;
    //   *_r       end addresses, sizes and table entries that cmd selects;
    //   *_q       legality and derived operands, evaluated from cmd, *_r and
    //             the settled descriptor, bounds and running-maximum state.
    // command_ready is raised only once both hold the waiting command, so the
    // handshake, dispatch and all side effects still happen in one cycle and
    // completion order, halting and prefetch overlap are unchanged. A command
    // must stay stable while command_valid is high and command_ready is low.
    //
    // State that legality reads changes only while a command runs or a warm
    // prefetch is pending, and both end in a visible completion. decode_open is
    // low then, which discards the evaluation, so a stale one cannot dispatch.
    reg [127:0] cmd;
    reg cmd_held, decoded;
    (* keep = "true" *) reg decoded_port;       // copy of `decoded` for the port alone
    (* keep = "true" *) reg decoded_seq;        // copy for the sequence engine
    wire prefetch_finishing;
    // Every command is held one cycle for *_r. A sequence command takes one more to
    // reach the engine (seq_cmd), a paged query or page command another, an append
    // or attend another again, and a SEQ_PREFETCH hint four in all. seq_age counts
    // the evaluation cycles of the waiting command; seq_settled gates `decoded`.
    reg [2:0] seq_age;
    wire seq_settled;
    wire decode_open;
    wire can_start;
    wire dispatch;
    always @(posedge clk) begin
        if (reset) begin
            cmd <= 128'd0;
            cmd_held <= 1'b0;
            decoded <= 1'b0;
            decoded_port <= 1'b0;
            decoded_seq <= 1'b0;
            seq_age <= 3'd0;
        end else begin
            if (command_valid) cmd <= command;
            cmd_held <= command_valid && !dispatch;
            decoded <= command_valid && cmd_held && decode_open && !dispatch && seq_settled && can_start &&
                       !prefetch_finishing;
            decoded_port <= command_valid && cmd_held && decode_open && !dispatch && seq_settled && can_start &&
                            !prefetch_finishing;
            decoded_seq <= command_valid && cmd_held && decode_open && !dispatch && seq_settled && can_start &&
                           !prefetch_finishing;
            seq_age <= !(command_valid && cmd_held && decode_open && !dispatch) ? 3'd0 :
                        seq_age == 3'd7 ? 3'd7 : seq_age + 1'b1;
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && command_valid && cmd_held && command !== cmd)
            $fatal(1, "command changed from %h to %h while waiting for command_ready", cmd, command);
`endif

    // One-hot: the decoded state drives address multiplexers in other dies.
    (* fsm_encoding = "one_hot" *) reg [4:0] state;
    reg halted;
    // Which sides the commands use: 0 A, writes to all; 1 A; 2 B; 3 A and B, in step; 4 C; 5 all three, in
    // step, each position after the one before; 6 the same, with B and C after A and apart from each other.
    reg [2:0] lane_mode;
    wire three = lane_mode == 3'd5 || lane_mode == 3'd6;
    initial if (SIDES != 1 && (SIDES > 3 || (SIDES == 3) != (STREAM_TOKENS == 6) || KV8 == 0 || WIDE_PORTS == 0 || LEGACY_OPS != 0))
        $fatal(1, "a second side needs KV8, WIDE_PORTS and the product build");
    reg foreground_valid, foreground_error;
    reg [7:0] foreground_tag;
    reg seq_warming;
    reg prefetch_pending, prefetch_valid, prefetch_error;
    reg [7:0] prefetch_tag;
    reg [16:0] prefetch_start, prefetch_end;
    wire prefetch_visible = prefetch_valid && state == IDLE && !foreground_valid;
    // Completions leave through a register slice. No command is accepted while one
    // is waiting for the host: decode_open covers both `finished` and the port.
    wire finished = foreground_valid || prefetch_visible;
    wire finished_ready;
    axi_slice #(.W(9)) completion_port (.clk(clk), .reset(reset), .s_valid(finished), .s_ready(finished_ready),
        .s_data({prefetch_visible ? prefetch_error : foreground_error, prefetch_visible ? prefetch_tag : foreground_tag}),
        .m_valid(completion_valid), .m_ready(completion_ready), .m_data({completion_error, completion_tag}));
    reg [15:0] active_lanes;
    reg [7:0] active_columns;
    // Scratch is a banked memory with replicated combinational read ports.
    // Port A0 is shared (by address mux) by every reader that is never active
    // together with another: argmax, the gather index, DMA store, the stream
    // engine's loads and the legacy vector operations. A1.. and B0.. carry the
    // scaled unit's vector lanes, and C its third operand.
    // Each lane reads gate, up and an independently indexed exponential.
    // RoPE reuses the same ports for input, cosine and sine.
    localparam integer RPORTS = 3 * VECTOR_LANES;
    // With one lane a bank, a group of lanes that reads consecutive words needs one
    // copy of the scratch. Only the sigmoid table lookups (port C) need more.
    localparam integer SCRATCH_SHARE = WIDE_PORTS != 0 && VECTOR_LANES == SCRATCH_BANKS ? VECTOR_LANES : 1;
    // Such a scratch registers the row beside every bank, and each bank's word before the
    // lanes pick theirs, so read data comes two cycles later (SCRATCH_LATENCY from address to rq_*).
    localparam integer SCRATCH_PIPE = SCRATCH_SHARE > 1 ? 2 : 0;
    localparam integer SCRATCH_LATENCY = 1 + SCRATCH_PIPE;
    // The matrix engine, the KV append and the argmax read at most eight words a cycle.
    localparam integer READ_LANES = VECTOR_LANES > 8 ? 8 : VECTOR_LANES;
    wire [16*RPORTS-1:0] scratch_raddr;
    wire [32*RPORTS-1:0] scratch_rdata;
    wire [31:0] rd_a0 = scratch_rdata[0 +: 32];
    wire [31:0] rd_b0 = scratch_rdata[32*VECTOR_LANES +: 32];
    wire [31:0] rd_c = scratch_rdata[32*2*VECTOR_LANES +: 32];
    // Registered view of every read port: data for the address presented in
    // the previous cycle (read-first). Every product reader uses it. The
    // product build (LEGACY_OPS=0) reads block RAM directly; the regression
    // build keeps combinational LUTRAM for the legacy operations (the
    // `rd_*` view) and registers it here for everyone else.
    localparam integer SCRATCH_SYNC = LEGACY_OPS == 0;
    wire [32*RPORTS-1:0] scratch_rdata_q;
    wire [32*3*VECTOR_LANES-1:0] second_rdata;
    // The controller's own readers (argmax, gather, DMA, append) use side B in mode 2, C in mode 4.
    wire [32*3*VECTOR_LANES-1:0] third_rdata;
    wire [32*READ_LANES-1:0] side_rdata = SIDES > 1 && lane_mode == 3'd2 ? second_rdata[0 +: 32*READ_LANES] :
                                          SIDES > 2 && lane_mode == 3'd4 ? third_rdata[0 +: 32*READ_LANES] :
                                                                           scratch_rdata_q[0 +: 32*READ_LANES];
    wire [31:0] rq_a0 = side_rdata[0 +: 32];
    wire [31:0] rq_b0 = scratch_rdata_q[32*VECTOR_LANES +: 32];
    generate if (SCRATCH_SYNC) begin : block_read
        assign scratch_rdata_q = scratch_rdata;
    end else begin : registered_read
        reg [32*RPORTS-1:0] held;
        always @(posedge clk) held <= scratch_rdata;
        assign scratch_rdata_q = held;
    end endgenerate
    wire [SCRATCH_BANKS-1:0] bank_we;
    wire [16*SCRATCH_BANKS-1:0] bank_waddr;
    wire [32*SCRATCH_BANKS-1:0] bank_wdata;
    wire dma_write_ok;
    reg [31:0] mirror [0:LOCAL_WORDS-1];   // multi-port view for the legacy column GEMV only
    reg [15:0] activation_base, weight_base, output_base;
    reg [15:0] rows, columns, row, column;
    reg [15:0] weight_stride, matrix_weight_base, activations_remaining;
    // One running maximum per prefill token. A zero offset starts a
    // fresh reduction. Continuations must cover consecutive vocabulary rows.
    reg signed [31:0] best_value [0:3];
    reg [31:0] next_offset [0:3];
    reg [31:0] tile_offset;
    reg [1:0] tile_slot;
    wire [1:0] arg_slot = cmd[105:104];
    wire [31:0] arg_offset = cmd[103:72];
    reg [31:0] best_index [0:3];
    reg [30:0] requant_multiplier;
    reg [5:0] requant_shift;
    reg [31:0] packed_word;
    wire signed [31:0] vector_value = rd_a0;          // legacy requantize (combinational read)
    // Argmax: VECTOR_LANES words a cycle. Read issue (row), registered words, three
    // rounds of pairwise maxima that keep the lower index on a tie, then one
    // compare per cycle with the running maximum, which feeds only itself.
    reg arg_issued;
    reg [SCRATCH_PIPE+1:0] arg_asked;              // a row on its way through the scratch, by age
    reg [15:0] arg_asked_row [0:SCRATCH_PIPE+1];
    wire arg_read = arg_asked[SCRATCH_PIPE+1];
    wire [15:0] arg_read_row = arg_asked_row[SCRATCH_PIPE+1];
    reg [15:0] arg_address;                        // of that row, a cycle before the scratch takes it
    reg [4:0] arg_flow;                            // valid, by stage
    reg [3:0] arg_final;
    reg [15:0] arg_rows [0:3];
    reg signed [31:0] arg_word [0:7], arg_four [0:3], arg_two [0:1], argmax_value;
    reg [7:0] arg_on;                              // lanes inside the vector
    reg [3:0] arg_four_on;
    reg [1:0] arg_two_on;
    reg [2:0] arg_four_lane [0:3], arg_two_lane [0:1];
    reg [31:0] arg_index, arg_base;
    wire arg_valid = arg_flow[3];
    wire arg_last = arg_final[3];
    reg arg_start;
    integer ag, aa;
    reg arg_upper;
    always @(posedge clk) begin
        arg_asked <= reset ? '0 : (SCRATCH_PIPE+2)'({arg_asked, state == VECTOR_ARGMAX && !arg_issued});
        arg_address <= activation_base + row;
        for (aa = 0; aa <= SCRATCH_PIPE + 1; aa = aa + 1) arg_asked_row[aa] <= aa == 0 ? row : arg_asked_row[aa-1];
        arg_flow <= reset ? 5'd0 : {arg_flow[3:0], arg_read};
        arg_rows[0] <= arg_read_row;
        arg_rows[1] <= arg_rows[0];
        arg_rows[2] <= arg_rows[1];
        arg_final <= {arg_final[2:0], {1'b0, arg_read_row} + 17'(READ_LANES) >= {1'b0, rows}};
        for (ag = 0; ag < 8; ag = ag + 1) begin
            arg_word[ag] <= side_rdata[32*(ag % READ_LANES) +: 32];
            arg_on[ag] <= ag < READ_LANES && {1'b0, arg_read_row} + 17'(ag) < {1'b0, rows};
        end
        for (ag = 0; ag < 4; ag = ag + 1) begin
            arg_upper = arg_on[2*ag+1] && arg_word[2*ag+1] > arg_word[2*ag];
            arg_four[ag] <= arg_upper ? arg_word[2*ag+1] : arg_word[2*ag];
            arg_four_lane[ag] <= 3'(2*ag) + 3'(arg_upper);
            arg_four_on[ag] <= arg_on[2*ag];
        end
        for (ag = 0; ag < 2; ag = ag + 1) begin
            arg_upper = arg_four_on[2*ag+1] && arg_four[2*ag+1] > arg_four[2*ag];
            arg_two[ag] <= arg_upper ? arg_four[2*ag+1] : arg_four[2*ag];
            arg_two_lane[ag] <= arg_upper ? arg_four_lane[2*ag+1] : arg_four_lane[2*ag];
            arg_two_on[ag] <= arg_four_on[2*ag];
        end
        arg_upper = arg_two_on[1] && arg_two[1] > arg_two[0];
        argmax_value <= arg_upper ? arg_two[1] : arg_two[0];
        arg_base <= tile_offset + 32'(arg_rows[1]);
        arg_index <= arg_upper ? arg_base + 32'(arg_two_lane[1]) : arg_base + 32'(arg_two_lane[0]);
        arg_start <= tile_offset == 0 && arg_rows[2] == 0;
    end
    // The slot's maximum so far is copied here until the first value arrives, and the
    // result is written back to the slot a cycle after the last, from these registers.
    reg arg_done;
    always @(posedge clk) arg_done <= !reset && arg_valid && arg_last;
    reg signed [31:0] run_value;
    reg [31:0] run_index;
    wire argmax_update = arg_start || argmax_value > run_value;
    always @(posedge clk)
        if (!arg_valid) begin
            run_value <= best_value[tile_slot];
            run_index <= best_index[tile_slot];
        end else if (argmax_update) begin
            run_value <= argmax_value;
            run_index <= arg_index;
        end
    // With three sides an argmax can give the best two words of every side, and the first's lead over the
    // second: three words a side, written to all sides after the last row.
    reg arg_top, top_writing;
    reg [3:0] top_word;
    wire top_done;
    wire [31:0] top_results [0:8];
    generate if (SIDES > 2) begin : tops
        wire [2:0] each_done;
        reg [7:0] words_on;
        integer won;
        always @* for (won = 0; won < 8; won = won + 1)
            words_on[won] = won < READ_LANES && {1'b0, arg_read_row} + 17'(won) < {1'b0, rows};
        genvar ts;
        for (ts = 0; ts < 3; ts = ts + 1) begin : side
            wire [15:0] best, second;
            wire [255:0] side_words = ts == 0 ? scratch_rdata_q[0 +: 256] : ts == 1 ? second_rdata[0 +: 256] : third_rdata[0 +: 256];
            top_two unit (.clk(clk), .reset(reset), .valid(arg_read && arg_top),
                          .last({1'b0, arg_read_row} + 17'd8 >= {1'b0, rows}), .row(arg_read_row), .on(words_on),
                          .words(side_words), .done(each_done[ts]), .best(best), .second(second), .lead(top_results[3*ts+2]));
            assign top_results[3*ts] = {16'd0, best};
            assign top_results[3*ts+1] = {16'd0, second};
        end
        assign top_done = each_done[0];
    end else begin : no_tops
        genvar tn;
        for (tn = 0; tn < 9; tn = tn + 1) begin : none
            assign top_results[tn] = 32'd0;
        end
        assign top_done = 1'b0;
    end endgenerate
    wire signed [7:0] quantized;
    wire [31:0] packed_next = packed_word | ({24'b0, quantized} << (8 * row[1:0]));
    generate if (LEGACY_OPS != 0) begin : legacy_requantize
        int8_postprocess requantize (
            .accumulator(vector_value), .bias(32'sd0), .multiplier(requant_multiplier),
            .shift(requant_shift), .relu_enable(1'b0), .result(quantized)
        );
    end else begin : no_requantize
        assign quantized = 8'sd0;
    end endgenerate

    wire [7:0] opcode = cmd[7:0];
    wire [31:0] external_address = cmd[47:16];
    wire [15:0] local_base = cmd[63:48];
    wire [15:0] word_count = cmd[79:64];
    wire [15:0] gemv_a = cmd[31:16];
    wire [15:0] gemv_w = cmd[47:32];
    wire [15:0] gemv_y = cmd[63:48];
    wire [15:0] gemv_rows = cmd[79:64];
    wire [15:0] gemv_columns = cmd[95:80];
    wire [15:0] stride = ({2'b0, gemv_columns} + 18'd3) >> 2;
    wire [15:0] matrix_batch = opcode == GEMM ? cmd[111:96] : 16'd1;
    wire [31:0] activation_end = {16'b0, gemv_a} + matrix_batch * {16'b0, stride};
    wire [31:0] weight_end = {16'b0, gemv_w} + gemv_rows * {16'b0, stride};
    wire [31:0] output_end = {16'b0, gemv_y} + matrix_batch * {16'b0, gemv_rows};

    wire config_legal;
    wire [15:0] requested_lanes;
    wire [3:0] requested_tile, requested_mode;
    wire [7:0] requested_columns;
    fabric_config_decode #(.LANES(LANES), .MATRIX_COLUMNS(MATRIX_COLUMNS)) decode (
        .cfg_kind(3'd7), .cfg_addr(16'd0), .cfg_data(external_address),
        .fabric_kind(), .request_legal(config_legal), .lanes(requested_lanes),
        .tile_log2(requested_tile), .exec_mode(requested_mode),
        .columns(requested_columns)
    );

    wire is_prefetch = opcode == PREFETCH;
    wire is_gather = opcode == DMA_GATHER || opcode == HEAD_GATHER;
    wire is_dma = opcode == DMA_LOAD || opcode == DMA_STORE || is_prefetch || is_gather;
    wire [16:0] dma_end = {1'b0, local_base} + {1'b0, word_count};
    wire dma_bounds = dma_end <= LOCAL_WORDS
                      && cmd[127:80] == 0;

    // DMA_GATHER: copy row scratch[index] of an external table. The index word
    // is read during dispatch (one-cycle read latency). GATHER_INDEX registers
    // it, GATHER_ADDRESS (two cycles) registers its row offset, then its address, and
    // GATHER_ISSUE checks the end address and issues the DMA request.
    wire [15:0] gather_index_address = cmd[95:80];
    wire [31:0] gather_limit = cmd[127:96];
    wire gather_index_in_range = gather_index_address < LOCAL_WORDS;
    wire gather_shape = gather_limit != 0 && word_count != 0 &&
                        gather_index_in_range && dma_end <= LOCAL_WORDS;
    reg [31:0] gather_table;
    reg [15:0] gather_local, gather_words;
    reg [31:0] gather_bound;
    reg gather_shape_ok, gather_head;
    // Stays a plain register beside the multiplier.
    (* keep = "true" *) reg [31:0] gather_index;
    reg [63:0] gather_address, gather_start, gather_offset;
    reg gather_row_ok, gather_second;
    reg [1:0] gather_wait;                         // cycles in GATHER_INDEX
    wire [63:0] header_bytes = ({32'b0, gather_index} / (STREAM_BYTES/4) + 1) * STREAM_BYTES;
    always @(posedge clk) begin
        gather_index <= rq_a0;
        gather_second <= !reset && state == GATHER_ADDRESS && !gather_second;
        gather_wait <= state == GATHER_INDEX ? gather_wait + 1'b1 : 2'd0;   // the index stays addressed
        gather_start <= {32'b0, gather_table} + (gather_head ? header_bytes : 64'd0);
        gather_offset <= {32'b0, gather_index} * {46'b0, gather_words, 2'b00};
        gather_address <= gather_start + gather_offset;
        gather_row_ok <= gather_shape_ok && gather_index < gather_bound;
    end
    wire [63:0] gather_end = gather_address + {46'b0, gather_words, 2'b00};
    wire gather_legal = gather_row_ok &&
                        gather_end <= 64'h1_0000_0000;
    wire gather_issue = state == GATHER_ISSUE && gather_legal;
    wire dma_legal = dma_bounds;

    // STREAM_GEMV (12): INT32 results. STREAM_GEMV_Q16 (15): fused scale
    // restoration; the weight address is 8-byte aligned, so its low three
    // bits carry tokens-1 and bits [127:112] give the per-token step words.
    wire is_stream = opcode == STREAM_GEMV || opcode == STREAM_GEMV_Q16;
    wire stream_scaled = opcode == STREAM_GEMV_Q16;
    // Bit 3 of a wide engine's address merges the results of inputs 0 and 1, and 2 and 3.
    wire stream_merge = BATCHED != 0 && WIDE_PORTS != 0 && stream_scaled && external_address[3];
    // Bit 4 asks for a pick: rows counts groups of 64, columns is the scratch address of the quick inputs.
    wire stream_pick = PICK != 0 && WIDE_PORTS != 0 && stream_scaled && external_address[4];
    wire [31:0] stream_address = stream_scaled ? {external_address[31:5], external_address[4] && !stream_pick,
                                                  external_address[3] && !stream_merge, 3'b000} : external_address;
    wire [15:0] stream_act = cmd[63:48];
    wire [15:0] stream_out = cmd[79:64];
    wire [15:0] stream_rows = cmd[95:80];
    wire [15:0] stream_columns = cmd[111:96];
    wire [7:0] stream_tokens = stream_scaled ? {5'd0, external_address[2:0]} + 8'd1 : cmd[119:112];
    wire [15:0] stream_step = cmd[127:112];
    // Inputs that lie behind each other on one side.
    wire stream_twin = SIDES > 1 && lane_mode == 3'd3;
    wire stream_triple = SIDES > 2 && three;
    wire [7:0] stream_inputs = stream_twin ? stream_tokens >> 1 : stream_triple ? (stream_tokens == 8'd6 ? 8'd2 : 8'd1) : stream_tokens;
    localparam integer WEIGHT_BYTES = WIDE_PORTS == 0 ? STREAM_BYTES : 32 * WIDE_PORTS;
    wire [31:0] stream_stride = stream_pick ? 32'(WEIGHT_BYTES / 4) : ({16'b0, stream_columns} + 32'd3) >> 2;
    wire [31:0] stream_row_beats = stream_pick ? 32'd144 : ({16'b0, stream_columns} + WEIGHT_BYTES - 1) / WEIGHT_BYTES;
    wire [31:0] stream_scale_beats = stream_scaled && !stream_pick ?
        ({16'b0, stream_rows} + WEIGHT_BYTES / 4 - 1) / (WEIGHT_BYTES / 4) : 32'd0;
    wire [31:0] stream_beats = {16'b0, stream_rows} * stream_row_beats + stream_scale_beats;
    wire [31:0] stream_act_end = {16'b0, stream_act} + {24'b0, stream_inputs} * stream_stride;
    // Results of a stream: counted in one cycle and added to its output in the next, so a
    // stream's checks take one cycle more than the others' (seq_settled, can_start).
    reg [31:0] stream_results;
    // Legal stream_inputs never exceed STREAM_TOKENS, so the product takes only their bits.
    localparam integer COUNT_LG = $clog2(STREAM_TOKENS + 1);
    wire [31:0] stream_out_end = {16'b0, stream_out} + stream_results;
    reg [31:0] stream_beats_r, stream_act_end_r, stream_out_end_r;
    reg [31:0] pick_end_r;                         // after the quick inputs of a pick
    wire pick_legal = !stream_pick || (stream_rows <= 16'd4095 && stream_tokens <= (SIDES > 2 ? 8'd3 : 8'd2) && !stream_merge &&
                                       stream_address % (2 * WEIGHT_BYTES) == 0 && pick_end_r <= LOCAL_WORDS &&
                                       (stream_out_end_r <= {16'b0, stream_columns} || {16'b0, stream_out} >= pick_end_r));
    always @(posedge clk) begin
        pick_end_r <= {16'b0, stream_columns} + {18'b0, stream_inputs, 6'b0};
        stream_beats_r <= stream_beats;
        stream_act_end_r <= stream_act_end;
        stream_results <= stream_pick ? {24'b0, stream_tokens} :
            {{(32-COUNT_LG){1'b0}}, stream_merge ? COUNT_LG'(1) : stream_inputs[COUNT_LG-1:0]} * {16'b0, stream_rows};
        stream_out_end_r <= stream_out_end;
    end
    wire [31:0] stream_step_end = {16'b0, stream_step} + {24'b0, stream_inputs};
    wire [63:0] stream_byte_end = {32'b0, stream_address} + {32'b0, stream_beats_r} * WEIGHT_BYTES;
    wire stream_step_legal = !stream_scaled || (stream_step_end <= LOCAL_WORDS &&
                        (stream_out_end_r <= {16'b0, stream_step} || {16'b0, stream_out} >= stream_step_end));
    wire stream_legal = (stream_scaled || (WIDE_PORTS == 0 && cmd[127:120] == 0)) && stream_rows != 0 &&
                        (stream_pick || stream_columns != 0 && stream_columns <= STREAM_MAX_COLUMNS) && pick_legal &&
                        stream_tokens != 0 && stream_tokens <= STREAM_TOKENS && !(stream_twin && stream_tokens[0]) &&
                        !(stream_triple && stream_tokens != 8'd3 && stream_tokens != 8'd6) && !(stream_tokens > 8'd4 && !stream_merge) &&
                        !(stream_merge && stream_inputs != 8'd2) &&
                        stream_address % WEIGHT_BYTES == 0 &&
                        stream_act_end_r <= LOCAL_WORDS && stream_out_end_r <= LOCAL_WORDS &&
                        (stream_out_end_r <= stream_act || stream_out >= stream_act_end_r) &&
                        stream_step_legal && stream_byte_end <= 64'h1_0000_0000;
    wire stream_conflicts = (stream_pick && {16'b0, stream_columns} < prefetch_end && pick_end_r > prefetch_start) ||
                            ({16'b0, stream_act} < prefetch_end && stream_act_end_r > prefetch_start) ||
                            ({16'b0, stream_out} < prefetch_end && stream_out_end_r > prefetch_start) ||
                            (stream_scaled && {16'b0, stream_step} < prefetch_end &&
                             stream_step_end > prefetch_start);

    // Registered legality (two evaluation cycles after cmd is captured).
    reg config_ok_q, dma_ok_q, gather_shape_q, stream_ok_q, snapshot_ok_q,
        gemv_ok_q, argmax_ok_q, requant_ok_q, transform_ok_q, seq_cfg_ok_q, seq_append_ok_q,
        seq_attend_ok_q, seq_hint_ok_q, slot_transfer_q, slot_control_q, page_ok_q;
    reg [31:0] stream_beats_q;
    reg [15:0] requested_lanes_q, stride_q, seq_count_q;
    reg [7:0] requested_columns_q;
    reg [16:0] dma_end_q;

    wire dma_ready, dma_done, dma_error, local_write;
    wire [15:0] dma_local, dma_read_local;
    wire [31:0] local_write_data;
    wire [31:0] local_read_data = rq_a0;
    wire prefetch_conflicts = (gemv_a < prefetch_end && activation_end > prefetch_start) ||
                              (gemv_w < prefetch_end && weight_end > prefetch_start) ||
                              (gemv_y < prefetch_end && output_end > prefetch_start);
    // A background load owns its target range until the AXI read retires.
    // Only an independent GEMV or STREAM_GEMV may bypass it.
    // prefetch_start and prefetch_end change only when a PREFETCH dispatches,
    // before the next command is evaluated.
    //
    // `decoded` already covers every condition that only a dispatch can take away
    // again: an idle controller, an idle engine for the command, and a prefetch
    // that is finished or may be bypassed. A finishing prefetch raises `finished`
    // (and halted) a cycle later, so prefetch_finishing holds `decoded` low then.
    wire stream_reader_ready;
    reg bypass_q;
    always @(posedge clk)
        bypass_q <= (LEGACY_OPS != 0 && opcode == GEMV && !prefetch_conflicts) || (is_stream && !stream_conflicts);
    assign can_start = (!prefetch_pending || (bypass_q && seq_age >= (is_stream ? 3'd3 : 3'd2))) && (!is_dma || dma_ready) &&
                       (!is_stream || stream_reader_ready);
    wire seq_cfg_settling;
    assign decode_open = state == IDLE && !finished && !(completion_valid && !completion_ready) && !halted &&
                         !seq_cfg_settling;
    assign command_ready = decoded_port;
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && command_ready && (completion_valid || finished || halted))
            $fatal(1, "command_ready high with a completion waiting or the controller halted");
    always @(posedge clk)
        if (!reset && dispatch && !(decode_open && (!is_dma || dma_ready) && (!is_stream || stream_reader_ready) &&
                                    (!prefetch_pending || bypass_q)))
            $fatal(1, "command %h dispatched before the controller was ready", cmd);
`endif
    // decoded implies command_valid: the port holds the command until command_ready (= decoded_port).
    assign dispatch = decoded;
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && decoded && !command_valid)
            $fatal(1, "a command left before it was taken");
`endif

    // The narrow port is registered in both directions.
    wire [31:0] dma_araddr, dma_awaddr, dma_rdata, dma_wdata;
    wire [7:0] dma_arlen, dma_awlen;
    wire [2:0] dma_arsize, dma_awsize;
    wire [1:0] dma_arburst, dma_awburst, dma_rresp, dma_bresp;
    wire [3:0] dma_wstrb;
    wire dma_arvalid, dma_arready, dma_rvalid, dma_rready, dma_rlast, dma_awvalid, dma_awready,
         dma_wvalid, dma_wready, dma_wlast, dma_bvalid, dma_bready;
    axi_slice #(.W(45)) dma_ar (.clk(clk), .reset(reset), .s_valid(dma_arvalid), .s_ready(dma_arready),
        .s_data({dma_araddr, dma_arlen, dma_arsize, dma_arburst}), .m_valid(m_axi_arvalid), .m_ready(m_axi_arready),
        .m_data({m_axi_araddr, m_axi_arlen, m_axi_arsize, m_axi_arburst}));
    axi_slice #(.W(45)) dma_aw (.clk(clk), .reset(reset), .s_valid(dma_awvalid), .s_ready(dma_awready),
        .s_data({dma_awaddr, dma_awlen, dma_awsize, dma_awburst}), .m_valid(m_axi_awvalid), .m_ready(m_axi_awready),
        .m_data({m_axi_awaddr, m_axi_awlen, m_axi_awsize, m_axi_awburst}));
    axi_slice #(.W(37)) dma_w (.clk(clk), .reset(reset), .s_valid(dma_wvalid), .s_ready(dma_wready),
        .s_data({dma_wdata, dma_wstrb, dma_wlast}), .m_valid(m_axi_wvalid), .m_ready(m_axi_wready),
        .m_data({m_axi_wdata, m_axi_wstrb, m_axi_wlast}));
    axi_slice #(.W(35)) dma_r (.clk(clk), .reset(reset), .s_valid(m_axi_rvalid), .s_ready(m_axi_rready),
        .s_data({m_axi_rdata, m_axi_rresp, m_axi_rlast}), .m_valid(dma_rvalid), .m_ready(dma_rready),
        .m_data({dma_rdata, dma_rresp, dma_rlast}));
    axi_slice #(.W(2)) dma_b (.clk(clk), .reset(reset), .s_valid(m_axi_bvalid), .s_ready(m_axi_bready),
        .s_data(m_axi_bresp), .m_valid(dma_bvalid), .m_ready(dma_bready), .m_data(dma_bresp));

    axi_word_dma #(.LOCAL_LATENCY(SCRATCH_LATENCY)) dma (
        .clk(clk), .reset(reset),
        .request_valid((dispatch && is_dma && !is_gather && dma_ok_q) || gather_issue),
        .request_ready(dma_ready), .request_write(state != GATHER_ISSUE && opcode == DMA_STORE),
        .request_address(state == GATHER_ISSUE ? gather_address[31:0] : external_address),
        .request_local(state == GATHER_ISSUE ? gather_local : local_base),
        .request_words(state == GATHER_ISSUE ? gather_words : word_count), .completion_valid(dma_done),
        .completion_error(dma_error), .local_address(dma_local),
        .local_write(local_write), .local_write_data(local_write_data),
        .local_read_address(dma_read_local), .local_read_data(local_read_data),
        .local_write_ready(dma_write_ok),
        .m_axi_araddr(dma_araddr),
        .m_axi_arlen(dma_arlen),
        .m_axi_arsize(dma_arsize),
        .m_axi_arburst(dma_arburst),
        .m_axi_arvalid(dma_arvalid),
        .m_axi_arready(dma_arready),
        .m_axi_rdata(dma_rdata),
        .m_axi_rresp(dma_rresp),
        .m_axi_rlast(dma_rlast),
        .m_axi_rvalid(dma_rvalid),
        .m_axi_rready(dma_rready),
        .m_axi_awaddr(dma_awaddr),
        .m_axi_awlen(dma_awlen),
        .m_axi_awsize(dma_awsize),
        .m_axi_awburst(dma_awburst),
        .m_axi_awvalid(dma_awvalid),
        .m_axi_awready(dma_awready),
        .m_axi_wdata(dma_wdata),
        .m_axi_wstrb(dma_wstrb),
        .m_axi_wlast(dma_wlast),
        .m_axi_wvalid(dma_wvalid),
        .m_axi_wready(dma_wready),
        .m_axi_bresp(dma_bresp),
        .m_axi_bvalid(dma_bvalid),
        .m_axi_bready(dma_bready)
    );

    wire [MATRIX_COLUMNS-1:0] enabled, tile_ready, dot_done, dot_overflow;
    wire signed [31:0] dot_result [0:MATRIX_COLUMNS-1];
    wire [16:0] next_column = {1'b0, column} + {1'b0, active_lanes};
    wire tile_last = next_column >= {1'b0, columns};
    wire [16:0] next_row = {1'b0, row} + {9'b0, active_columns};
    wire last_row_group = next_row >= {1'b0, rows};
    wire tile_accept = &(tile_ready | ~enabled);
    wire group_done = &(dot_done | ~enabled);
    wire group_overflow = |(dot_overflow & enabled);
    // Each packed word is fetched once for a tile. One extra word covers
    // an activation setting that advances by a non-multiple of four lanes.
    localparam integer TILE_WORDS = (LANES + 6) / 4;
    wire [15:0] first_tile_word = column >> 2;
    reg [32*TILE_WORDS-1:0] activation_words;
    reg [8*LANES-1:0] activations;
    integer word_index, lane;
    genvar matrix_column;
    generate if (LEGACY_OPS != 0) begin : legacy_gemv
        always @* begin
            word_index = 0;
            lane = 0;
            activation_words = 0;
            activations = 0;
            if (state == DOT_TILE) begin
                for (word_index = 0; word_index < TILE_WORDS; word_index = word_index + 1)
                    if (first_tile_word + word_index < weight_stride)
                        activation_words[32*word_index +: 32] =
                            mirror[activation_base + first_tile_word + word_index];
                for (lane = 0; lane < LANES; lane = lane + 1)
                    if (lane < active_lanes && column + lane < columns)
                        activations[8*lane +: 8] =
                            activation_words[8*(column[1:0] + lane) +: 8];
            end
        end

        for (matrix_column = 0; matrix_column < MATRIX_COLUMNS; matrix_column = matrix_column + 1) begin : compute_column
            reg [32*TILE_WORDS-1:0] weight_words;
            reg [8*LANES-1:0] weights;
            integer word_index, lane;
            wire [16:0] output_row = {1'b0, row} + matrix_column;
            wire [31:0] row_weights = {16'b0, weight_base} + matrix_column * {16'b0, weight_stride};
            assign enabled[matrix_column] = matrix_column < active_columns &&
                                            output_row < {1'b0, rows};
            always @* begin
                word_index = 0;
                lane = 0;
                weight_words = 0;
                weights = 0;
                if (state == DOT_TILE && enabled[matrix_column]) begin
                    for (word_index = 0; word_index < TILE_WORDS; word_index = word_index + 1)
                        if (first_tile_word + word_index < weight_stride)
                            weight_words[32*word_index +: 32] =
                                mirror[row_weights + first_tile_word + word_index];
                    for (lane = 0; lane < LANES; lane = lane + 1)
                        if (lane < active_lanes && column + lane < columns)
                            weights[8*lane +: 8] =
                                weight_words[8*(column[1:0] + lane) +: 8];
                end
            end

            int8_tiled_accumulator #(.LANES(LANES)) dot (
                .clk(clk), .reset(reset), .start(state == DOT_START && enabled[matrix_column]),
                .tile_valid(state == DOT_TILE && enabled[matrix_column] && tile_accept),
                .tile_ready(tile_ready[matrix_column]), .tile_last(tile_last),
                .activations(enabled[matrix_column] ? activations : {8*LANES{1'b0}}),
                .weights(weights), .result(dot_result[matrix_column]), .busy(),
                .done(dot_done[matrix_column]), .overflow(dot_overflow[matrix_column])
            );
        end
    end else begin : no_gemv
        always @* begin
            activation_words = 0;
            activations = 0;
        end
        for (matrix_column = 0; matrix_column < MATRIX_COLUMNS; matrix_column = matrix_column + 1) begin : tie
            assign enabled[matrix_column] = 1'b0;
            assign tile_ready[matrix_column] = 1'b0;
            assign dot_done[matrix_column] = 1'b0;
            assign dot_overflow[matrix_column] = 1'b0;
            assign dot_result[matrix_column] = 32'sd0;
        end
    end endgenerate

    wire gemv_legal = LEGACY_OPS != 0 && cmd[127:112] == 0 && (opcode == GEMM || cmd[111:96] == 0) &&
                      gemv_rows != 0 && gemv_columns != 0 && matrix_batch != 0 &&
                      activation_end <= LOCAL_WORDS && weight_end <= LOCAL_WORDS &&
                      output_end <= LOCAL_WORDS &&
                      (output_end <= gemv_a || gemv_y >= activation_end) &&
                      (output_end <= gemv_w || gemv_y >= weight_end);

    wire [15:0] vector_input = cmd[39:24];
    wire [15:0] vector_output = cmd[55:40];
    wire [15:0] vector_count = cmd[71:56];
    wire [16:0] vector_end = {1'b0, vector_input} + {1'b0, vector_count};
    wire [16:0] packed_end = {1'b0, vector_output} +
                             (({1'b0, vector_count} + 17'd3) >> 2);
    wire requant_legal = LEGACY_OPS != 0 && cmd[127:109] == 0 && cmd[23:16] == REQUANTIZE &&
                        cmd[102:72] != 0 && vector_count != 0 &&
                        vector_end <= LOCAL_WORDS && packed_end <= LOCAL_WORDS &&
                        (packed_end <= vector_input || vector_output >= vector_end);
    wire argmax_two = SIDES > 2 && cmd[106];
    wire [16:0] argmax_end = {1'b0, vector_output} + (argmax_two ? 17'd9 : 17'd1);
    wire argmax_legal = cmd[127:107] == 0 && (cmd[106] == 0 || argmax_two && arg_offset == 0 && vector_count > 16'd1) && cmd[23:16] == ARGMAX &&
                        (arg_offset == 0 || arg_offset == next_offset[arg_slot]) &&
                        arg_offset <= 32'hffffffff - {16'b0, vector_count} &&
                        vector_count != 0 && vector_end <= LOCAL_WORDS &&
                        argmax_end <= LOCAL_WORDS &&
                        (argmax_end <= {1'b0, vector_input} || vector_output >= vector_end);

    wire [7:0] transform_op = cmd[23:16];
    wire [15:0] auxiliary = cmd[87:72];
    wire [15:0] extra = cmd[103:88];
    wire [15:0] exp_table = cmd[119:104];
    wire is_scaled_attention = opcode == ATTENTION && transform_op == SCALED_ATTEND;
    wire is_kv_pack = KV8 != 0 && opcode == VECTOR_OP && transform_op == KV_PACK;
    wire is_scaled = (transform_op >= SCALED_QUANTIZE && transform_op <= RESTORE_EMBED) || is_kv_pack ||
                     (BATCHED != 0 && opcode == VECTOR_OP && (transform_op == HEAD_RMS || transform_op == HIGHLOW));
    wire is_highlow = BATCHED != 0 && opcode == VECTOR_OP && transform_op == HIGHLOW;
    wire is_scaled_quantize = opcode == VECTOR_OP && (transform_op == SCALED_QUANTIZE || is_highlow);
    reg [31:0] source_words, destination_words, auxiliary_words, extra_words;
    reg transform_shape;
    always @* begin
        source_words = vector_count;
        destination_words = vector_count;
        auxiliary_words = 0;
        extra_words = 0;
        transform_shape = 0;
        case (opcode)
            VECTOR_OP: case (transform_op)
                8'd10: begin
                    auxiliary_words = vector_count;
                    extra_words = 1;
                    transform_shape = 1;
                end
                RESTORE_EMBED: begin
                    source_words = {16'd0, vector_count} >> 2;
                    auxiliary_words = source_words;
                    extra_words = 1;
                    transform_shape = vector_count[1:0] == 0;
                end
                SCALED_REMAINDER: transform_shape = auxiliary == 0 && extra == 0;
                KV_PACK: begin
                    destination_words = {16'd0, vector_count} >> 2;
                    auxiliary_words = destination_words;
                    transform_shape = KV8 != 0 && vector_count[1:0] == 0 && extra == 0;
                end
                SCALED_QUANTIZE: begin
                    destination_words = ({16'b0, vector_count} + 32'd3) >> 2;
                    transform_shape = extra == 0;
                end
                HIGHLOW: begin                     // extra and exp_table: the low parts and their step
                    destination_words = ({16'b0, vector_count} + 32'd3) >> 2;
                    transform_shape = BATCHED != 0 && vector_count <= 4096;
                end
                HEAD_RMS: begin
                    auxiliary_words = HEAD_DIM;
                    extra_words = 1;
                    transform_shape = BATCHED != 0 && vector_count % HEAD_DIM == 0 && 32'(vector_count) <= 16 * HEAD_DIM;
                end
                SCALED_RMS: begin
                    auxiliary_words = vector_count;
                    extra_words = 1;
                    transform_shape = 1;
                end
                SCALED_ROPE: begin
                    auxiliary_words = HEAD_DIM;
                    transform_shape = extra == 0 && vector_count % HEAD_DIM == 0;
                end
                SCALED_RESIDUAL, SCALED_SWIGLU: begin
                    auxiliary_words = vector_count;
                    if (transform_op == SCALED_SWIGLU)
                        extra_words = 4097;
                    transform_shape = transform_op == SCALED_SWIGLU || extra == 0;
                end
                EMBED: begin
                    source_words = vector_count * {16'b0, extra};
                    auxiliary_words = 1;
                    transform_shape = extra != 0;
                end
                RMS: begin
                    auxiliary_words = {16'b0, vector_count} << 1;
                    transform_shape = extra == 0;
                end
                ROPE: begin
                    auxiliary_words = 2 * HEAD_WORDS;
                    transform_shape = extra == 0 && vector_count % HEAD_WORDS == 0;
                end
                RESIDUAL, SWIGLU: begin
                    auxiliary_words = vector_count;
                    transform_shape = extra == 0;
                end
                default: transform_shape = 0;
            endcase
            CACHE_WRITE, CACHE_READ: transform_shape = transform_op == COPY && auxiliary == 0 && extra == 0;
            ATTENTION: begin
                source_words = HEAD_WORDS;
                destination_words = HEAD_WORDS;
                auxiliary_words = HEAD_WORDS * vector_count;
                extra_words = HEAD_WORDS * vector_count;
                transform_shape = transform_op == ATTEND && vector_count <= 4096;
                if (is_scaled_attention) begin
                    source_words = HEAD_DIM;
                    destination_words = HEAD_DIM;
                    auxiliary_words = HEAD_DIM * vector_count;
                    extra_words = HEAD_DIM * vector_count;
                    transform_shape = vector_count <= SCORE_WORDS;
                end
            end
            default: transform_shape = 0;
        endcase
    end

    reg [31:0] low_end, transform_end, source_words_r, auxiliary_words_r, extra_words_r;
    reg transform_shape_r;
    always @(posedge clk) begin
        transform_end <= {16'b0, vector_output} + destination_words;
        low_end <= {16'b0, extra} + destination_words;
        source_words_r <= source_words;
        auxiliary_words_r <= auxiliary_words;
        extra_words_r <= extra_words;
        transform_shape_r <= transform_shape;
    end
    function automatic legal_source;
        input [15:0] address;
        input [31:0] words;
        input [15:0] target;
        input [31:0] target_end;
        reg [31:0] endpoint;
        begin
            endpoint = {16'b0, address} + words;
            legal_source = words == 0 || (endpoint <= LOCAL_WORDS &&
                           (endpoint <= target || address >= target_end));
        end
    endfunction
    wire step_legal = !is_scaled_quantize ||
                      (auxiliary < LOCAL_WORDS &&
                       (auxiliary < vector_output || auxiliary >= transform_end) &&
                       (auxiliary < vector_input || auxiliary >= vector_end));
    // HIGHLOW writes four regions that keep clear of the source and of each other.
    wire highlow_legal = !is_highlow ||
                         (low_end <= LOCAL_WORDS && exp_table < LOCAL_WORDS && exp_table != auxiliary &&
                          (low_end <= vector_input || extra >= vector_end) &&
                          (low_end <= vector_output || extra >= transform_end) &&
                          (auxiliary < extra || auxiliary >= low_end) && (exp_table < extra || exp_table >= low_end) &&
                          (exp_table < vector_output || exp_table >= transform_end) &&
                          (exp_table < vector_input || exp_table >= vector_end));
    wire transform_legal = highlow_legal && (LEGACY_OPS != 0 || is_scaled) && !(KV8 != 0 && is_scaled_attention) && cmd[127:120] == 0 && (is_scaled_attention || is_highlow || exp_table == 0) &&
                           transform_shape_r && vector_count != 0 && step_legal &&
                           transform_end <= LOCAL_WORDS &&
                           // A residual consumes each lane before replacing that exact lane.
                           ((opcode == VECTOR_OP && transform_op == SCALED_RESIDUAL && vector_input == vector_output) ||
                            legal_source(vector_input, source_words_r, vector_output, transform_end)) &&
                           legal_source(auxiliary, auxiliary_words_r, vector_output, transform_end) &&
                           legal_source(extra, extra_words_r, vector_output, transform_end) &&
                           legal_source(exp_table, is_scaled_attention ? 32'd4097 : 32'd0, vector_output, transform_end);

    reg scaled_active;
    wire [15:0] legacy_read_a, legacy_read_b, legacy_read_c, legacy_write_address;
    wire [15:0] scaled_write_address;
    wire [16*VECTOR_LANES-1:0] scaled_a_addresses, scaled_b_addresses, scaled_c_addresses;
    wire [15:0] scaled_read_a=scaled_a_addresses[15:0];
    wire [15:0] scaled_read_b=scaled_b_addresses[15:0];
    wire [15:0] scaled_read_c=scaled_c_addresses[15:0];
    wire [31:0] legacy_write_data;
    wire legacy_done, legacy_error, legacy_write_enable;
    reg scaled_done, scaled_error;
    wire scaled_write_enable;
    wire [15:0] transform_read_a = scaled_active ? scaled_read_a : legacy_read_a;
    wire [15:0] transform_read_b = scaled_active ? scaled_read_b : legacy_read_b;
    wire [15:0] transform_read_c = scaled_active ? scaled_read_c : legacy_read_c;
    wire transform_done = scaled_active ? scaled_done : legacy_done;
    wire transform_error = scaled_active ? scaled_error : legacy_error;
    wire [32*VECTOR_LANES-1:0] scaled_write_lanes;
    wire [VECTOR_LANES-1:0] scaled_write_mask;
    // The scaled unit reads VECTOR_LANES consecutive words per port.
    wire [32*VECTOR_LANES-1:0] scaled_data_a_lanes = scratch_rdata_q[0 +: 32*VECTOR_LANES];
    wire [32*VECTOR_LANES-1:0] scaled_data_b_lanes = scratch_rdata_q[32*VECTOR_LANES +: 32*VECTOR_LANES];
    wire [31:0] transform_data_a = rd_a0;
    wire [31:0] transform_data_b = rd_b0;
    wire [31:0] transform_data_c = rd_c;
    wire transform_start = dispatch && transform_ok_q;

    // ----- Lane fabric master side: [0] weight stream, [1] sequence state -----
    wire [2*HBM_LANES*ADDR_BITS-1:0] fab_araddr;
    wire [2*HBM_LANES*8-1:0] fab_arlen;
    wire [2*HBM_LANES*3-1:0] fab_arsize;
    wire [2*HBM_LANES*2-1:0] fab_arburst;
    wire [2*HBM_LANES-1:0] fab_arvalid, fab_arready, fab_rlast, fab_rvalid;
    wire [2*HBM_LANES*8*STREAM_BYTES-1:0] fab_rdata;
    wire [2*HBM_LANES*2-1:0] fab_rresp;
    wire [ADDR_BITS-1:0] seq_awaddr;
    wire [7:0] seq_awlen;
    wire [2:0] seq_awsize;
    wire [1:0] seq_awburst;
    wire seq_awvalid, seq_awready, seq_wlast, seq_wvalid, seq_wready, seq_bvalid, seq_bready;
    wire [8*STREAM_BYTES-1:0] seq_wdata;
    wire [STREAM_BYTES-1:0] seq_wstrb;
    wire [1:0] seq_bresp;

    // ----- Sequence state engine (SEQ_CFG = 16, SEQ_ATTEND = 17, SEQ_APPEND = 18) -----
    // SEQ_CFG:    [23:16] layer, [31:24] field, [95:32] value.
    // SEQ_ATTEND: [23:16] layer, [31:24] KV head, [47:32] query, [63:48] output,
    //             [79:64] exponential table, [103:80] positions so far,
    //             [111:104] sequence ID, [114:112] queries less one, [119:116] heads less one.
    // SEQ_APPEND: [23:16] layer, [47:24] position, [63:48] key words,
    //             [79:64] value words (every KV head of the layer), [87:80] sequence ID.
    // With KV8 the engine's words are four packed bytes, and it delivers an entry a beat.
    localparam integer SEQ_DIM = KV8 != 0 ? HEAD_DIM / 4 : HEAD_DIM;
    localparam integer SEQ_VLANES = KV8 != 0 ? SEQ_DIM : VECTOR_LANES;
    localparam integer ATT_LANES = SEQ_VLANES < SEQ_DIM ? SEQ_VLANES : SEQ_DIM;
    localparam integer LANE_LOG2 = $clog2(HBM_LANES), STRIPE_LOG2 = $clog2(LANE_STRIPE);
    localparam integer SEQ_TURN = KV8 != 0 && HBM_LANES > 1 && 9 + LANE_LOG2 <= STRIPE_LOG2;
    initial if (KV8 != 0 && (HEAD_DIM > STREAM_BYTES || LEGACY_OPS != 0))
        $fatal(1, "KV8 needs a beat an entry and the product build");
    // Exchanges address bits [9 +: LANE_LOG2] with the lane number.
    function automatic [ADDR_BITS-1:0] seq_turned(input [ADDR_BITS-1:0] address);
        integer tb;
        begin
            seq_turned = address;
            if (SEQ_TURN) for (tb = 0; tb < LANE_LOG2; tb = tb + 1) begin
                seq_turned[STRIPE_LOG2 + tb] = address[9 + tb];
                seq_turned[9 + tb] = address[STRIPE_LOG2 + tb];
            end
        end
    endfunction
    wire tail_op=(opcode==SEQ_COMMIT || opcode==SEQ_ROLLBACK) && cmd[31:24]!=0;
    wire migration_op=opcode==SEQ_SPILL || opcode==SEQ_RESTORE;
    wire page_op = migration_op || tail_op || opcode==SEQ_SEED || opcode==SEQ_OPEN || opcode==SEQ_CLOSE || opcode==SEQ_COPY;
    wire page_legal;
    wire is_seq_cfg = opcode == SEQ_CFG;
    wire is_seq_attend = opcode == SEQ_ATTEND;
    wire is_seq_append = opcode == SEQ_APPEND;
    wire [15:0] seq_query = cmd[47:32];
    wire [15:0] seq_output = cmd[63:48];
    wire [15:0] seq_table = cmd[79:64];
    wire [15:0] seq_key_source = cmd[63:48];
    wire [15:0] seq_value_source = cmd[79:64];
    wire [SEQ_POS_BITS-1:0] seq_position = is_seq_append ? cmd[47:24] : cmd[103:80];
    wire seq_cfg_legal, seq_append_ok, seq_attend_ok, seq_busy, seq_done, seq_error;
    assign prefetch_finishing = (seq_warming && seq_done) || (prefetch_pending && dma_done);
    wire [SEQ_POS_BITS-1:0] seq_positions;
    wire [15:0] seq_kv_words;
    wire [8:0] seq_head_dim;
    localparam integer SEQ_READ_WORDS = WIDE_PORTS == 0 ? 1 : READ_LANES;
    wire [16*SEQ_READ_WORDS-1:0] seq_scratch_address;
    wire hint_ok;
    wire seq_hint_legal = cmd[127:40] == 0 && hint_ok;
    wire seq_att_valid, seq_att_ready, attention_ready;
    wire slot_ok, slot_ready;
    wire [SEQ_POS_BITS-1:0] slot_words;
    wire [15:0] slot_base = cmd[39:24];
    wire [15:0] slot_count = cmd[55:40];
    wire slot_transfer_ok = KV8 == 0 && slot_ok && cmd[127:56] == 0 && 32'(slot_words) == {16'd0,slot_count} &&
                            {1'b0,slot_base} + {1'b0,slot_count} <= LOCAL_WORDS;
    wire slot_control_ok = slot_ok && cmd[127:24] == 0;
    reg [15:0] slot_cursor;
    wire [15:0] slot_next = slot_cursor + 16'(ATT_LANES);
    // SEQ_WRITE moves one group every SLOT_AGE + 1 cycles: the scratch read, the
    // registered words, then the transfer that advances slot_cursor.
    localparam [2:0] SLOT_AGE = 3'(1 + SCRATCH_LATENCY);
    reg [2:0] slot_age;
    reg [32*VECTOR_LANES-1:0] slot_words_q;
    always @(posedge clk) begin
        slot_words_q <= scaled_data_a_lanes;
        slot_age <= reset || state != SLOT_WRITE || (slot_age == SLOT_AGE && slot_ready) ? 3'd0 :
                    slot_age == SLOT_AGE ? SLOT_AGE : slot_age + 1'b1;
    end
    assign seq_att_ready = state == SLOT_READ || attention_ready;
    wire [32*SEQ_VLANES-1:0] seq_att_data;
    wire [HBM_LANES*ADDR_BITS-1:0] seq_araddr;
    wire [ADDR_BITS-1:0] seq_awaddr_plain;
    genvar gt;
    generate for (gt = 0; gt < HBM_LANES; gt = gt + 1) begin : seq_address
        assign fab_araddr[(HBM_LANES+gt)*ADDR_BITS +: ADDR_BITS] = seq_turned(seq_araddr[gt*ADDR_BITS +: ADDR_BITS]);
    end endgenerate
    assign seq_awaddr = seq_turned(seq_awaddr_plain);
    // Bits 114:112 encode the number of contiguous queries minus one.
    // Bits 119:116 encode the number of heads minus one (ADR-0025); more than one needs KV8.
    wire [3:0] seq_more = cmd[119:116];
    reg [31:0] seq_width;                         // cmd is still for several cycles before a dispatch
    always @(posedge clk) seq_width <= (32'(cmd[114:112])+1)*(32'(seq_more)+1)*HEAD_DIM;
    wire [31:0] seq_output_end = {16'b0, seq_output} + seq_width;
    // Append and attend legality takes one evaluation cycle more than the engine's
    // own (seq_settled): its answers are registered here, then combined.
    reg seq_append_ok_r, seq_attend_ok_r;
    reg [SEQ_POS_BITS-1:0] seq_positions_r;
    reg [15:0] seq_kv_words_r;
    reg [8:0] seq_head_dim_r;
    always @(posedge clk) begin
        seq_append_ok_r <= seq_append_ok;
        seq_attend_ok_r <= seq_attend_ok;
        seq_positions_r <= seq_positions;
        seq_kv_words_r <= seq_kv_words;
        seq_head_dim_r <= seq_head_dim;
    end
    wire seq_attend_legal = seq_attend_ok_r && cmd[127:120] == 0 && cmd[115] == 0 && (KV8 == 0 || cmd[114:113] == 0) &&
        32'(seq_head_dim_r) == SEQ_DIM && seq_positions_r <= SCORE_WORDS &&
        seq_output_end <= LOCAL_WORDS &&
        legal_source(seq_query, seq_width, seq_output, seq_output_end) &&
        legal_source(seq_table, KV8 != 0 ? {16'd0, seq_kv_words_r} + (32'(seq_more)+1) * (HEAD_DIM / 4) : 32'd4097, seq_output, seq_output_end);
    wire seq_append_legal = seq_append_ok_r && cmd[127:89] == 0 &&
        {16'b0, seq_key_source} + {16'b0, seq_kv_words_r} <= LOCAL_WORDS &&
        {16'b0, seq_value_source} + {16'b0, seq_kv_words_r} <= LOCAL_WORDS;
    reg seq_go_attend, seq_go_append;
    // The sides keep dispatch; the sequence engine takes its starts from decoded_seq.
    wire seq_attend_start = dispatch && seq_go_attend && seq_attend_ok_q;
    wire seq_engine_attend_start = decoded_seq && seq_go_attend && seq_attend_ok_q;
    wire seq_append_start = decoded_seq && seq_go_append && seq_append_ok_q;
    wire scaled_stalled;
    reg seq_attending, seq_engine_finished, seq_unit_finished, seq_failed;

    wire [7:0] seq_query_id = opcode==SEQ_PREFETCH ? cmd[39:32] :
        (migration_op || tail_op || opcode==SEQ_COPY) ? cmd[31:24] : is_seq_append ? cmd[87:80] : cmd[111:104];
    wire seq_paged_query = (migration_op || tail_op || opcode==SEQ_COPY || is_seq_append || is_seq_attend) &&
                           seq_query_id != 0;
    wire is_seq_op = opcode == SEQ_CFG || is_seq_attend || is_seq_append || (opcode >= SEQ_READ && opcode <= SEQ_RESTORE);
    assign seq_settled = opcode == SEQ_PREFETCH ? seq_age >= 3'd4 :
        is_seq_append || is_seq_attend ? seq_age >= (seq_query_id != 0 ? 3'd4 : 3'd3) :
        seq_paged_query || page_op ? seq_age >= (opcode == SEQ_COPY ? 3'd4 : 3'd3) :
        seq_age >= (is_seq_op || is_stream ? 3'd2 : 3'd1);

    // The engine sees its own registered copy of the command, so neither the
    // opcode decode nor the distance from cmd is part of its paths. cmd is still
    // for several cycles before a dispatch, so the copy equals it then.
    reg [127:0] seq_cmd;
    reg [7:0] seq_query_id_q;
    reg [SEQ_POS_BITS-1:0] seq_position_q;
    reg seq_go_cfg, seq_go_page, seq_go_hint, seq_go_read, seq_go_write,
        seq_go_commit, seq_go_rollback;
    always @(posedge clk) begin
        seq_cmd <= cmd;
        seq_query_id_q <= seq_query_id;
        seq_position_q <= seq_position;
        seq_go_cfg <= is_seq_cfg;
        seq_go_page <= page_op;
        seq_go_hint <= opcode == SEQ_PREFETCH;
        seq_go_append <= is_seq_append;
        seq_go_attend <= is_seq_attend;
        seq_go_read <= opcode == SEQ_READ;
        seq_go_write <= opcode == SEQ_WRITE;
        seq_go_commit <= opcode == SEQ_COMMIT;
        seq_go_rollback <= opcode == SEQ_ROLLBACK;
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && dispatch && is_seq_op && seq_cmd !== cmd)
            $fatal(1, "sequence command copy %h differs from %h", seq_cmd, cmd);
`endif

    seq_state_engine #(.DATA_BYTES(STREAM_BYTES), .ADDR_BITS(ADDR_BITS), .POS_BITS(SEQ_POS_BITS),
                       .TAIL_WORDS(KV8 != 0 ? SEQ_TAIL_WORDS / 4 : SEQ_TAIL_WORDS), .TAIL_ULTRA(SCRATCH_ULTRA), .BLOCK_TOKENS(SEQ_BLOCK_TOKENS), .PID(SEQ_PID_BITS), .SID(SEQ_SID_BITS),
                       .LAYERS(SEQ_LAYERS), .MAX_HEAD_DIM(SEQ_DIM), .VLANES(SEQ_VLANES),
                       .ATT_LANES(ATT_LANES), .OUTSTANDING(SEQ_TURN ? 2 * STREAM_OUTSTANDING : STREAM_OUTSTANDING),
                       .LANES(HBM_LANES), .STRIPE_BYTES(SEQ_TURN ? 512 : LANE_STRIPE), .MAX_BURST(LANE_MAX_BURST),
                       .LOCAL_ADDRESSING(LANE_LOCAL_ADDRESSING), .CHAINED(KV8), .OPEN_WRITES(KV8 != 0 ? 15 : 1), .READ_WORDS(SEQ_READ_WORDS), .SCRATCH_LATENCY(SCRATCH_LATENCY),
                       .WRITE_BURST_BYTES(WIDE_PORTS == 0 ? STREAM_BYTES : 512)) sequence_state (
        .clk(clk), .reset(reset),
        .cfg_write(decoded_seq && seq_go_cfg && seq_cfg_ok_q), .cfg_layer(seq_cmd[23:16]),
        .cfg_field(seq_cmd[31:24]), .cfg_value(seq_cmd[95:32]), .cfg_legal(seq_cfg_legal),
        .cfg_settling(seq_cfg_settling),
        .page_command(seq_cmd), .page_start(decoded_seq && seq_go_page && page_ok_q), .page_legal(page_legal),
        .query_sequence(seq_query_id_q),
        .query_layer(seq_cmd[23:16]), .query_head(seq_cmd[31:24]), .query_position(seq_position_q),
        .append_legal(seq_append_ok), .attend_legal(seq_attend_ok),
        .attend_positions(seq_positions), .layer_kv_words(seq_kv_words), .layer_head_dim(seq_head_dim),
        .prefetch_start(decoded_seq && seq_go_hint && seq_hint_ok_q),
        .prefetch_legal(hint_ok),
        .invalidate_start(decoded_seq && opcode == DMA_STORE),
        .invalidate_address(external_address), .invalidate_words(word_count),
        .append_start(seq_append_start), .append_key_source(seq_cmd[63:48]),
        .append_value_source(seq_cmd[79:64]), .attend_start(seq_engine_attend_start), .attend_more(seq_more),
        .state_legal(slot_ok), .state_words(slot_words),
        .state_read_start(decoded_seq && seq_go_read && slot_transfer_q),
        .state_write_start(decoded_seq && seq_go_write && slot_transfer_q),
        .state_commit(decoded_seq && seq_go_commit && slot_control_q),
        .state_rollback(decoded_seq && seq_go_rollback && slot_control_q),
        .state_in_valid(slot_age == SLOT_AGE), .state_in_data((32*SEQ_VLANES)'(slot_words_q)),
        .state_in_ready(slot_ready),
        .busy(seq_busy), .done(seq_done), .error(seq_error),
        .scratch_address(seq_scratch_address), .scratch_data(side_rdata[32*SEQ_READ_WORDS-1:0]),
        .att_valid(seq_att_valid), .att_data(seq_att_data), .att_ready(seq_att_ready),
        .m_axi_araddr(seq_araddr),
        .m_axi_arlen(fab_arlen[HBM_LANES*8 +: HBM_LANES*8]),
        .m_axi_arsize(fab_arsize[HBM_LANES*3 +: HBM_LANES*3]),
        .m_axi_arburst(fab_arburst[HBM_LANES*2 +: HBM_LANES*2]),
        .m_axi_arvalid(fab_arvalid[HBM_LANES +: HBM_LANES]),
        .m_axi_arready(fab_arready[HBM_LANES +: HBM_LANES]),
        .m_axi_rdata(fab_rdata[HBM_LANES*8*STREAM_BYTES +: HBM_LANES*8*STREAM_BYTES]),
        .m_axi_rresp(fab_rresp[HBM_LANES*2 +: HBM_LANES*2]),
        .m_axi_rlast(fab_rlast[HBM_LANES +: HBM_LANES]),
        .m_axi_rvalid(fab_rvalid[HBM_LANES +: HBM_LANES]),
        .m_axi_rready(),
        .m_axi_awaddr(seq_awaddr_plain), .m_axi_awlen(seq_awlen), .m_axi_awsize(seq_awsize),
        .m_axi_awburst(seq_awburst), .m_axi_awvalid(seq_awvalid), .m_axi_awready(seq_awready),
        .m_axi_wdata(seq_wdata), .m_axi_wstrb(seq_wstrb), .m_axi_wlast(seq_wlast),
        .m_axi_wvalid(seq_wvalid), .m_axi_wready(seq_wready),
        .m_axi_bresp(seq_bresp), .m_axi_bvalid(seq_bvalid), .m_axi_bready(seq_bready)
    );


    always @(posedge clk) begin
        if (reset)
            scaled_active <= 0;
        else if (seq_attend_start)
            scaled_active <= 1'b1;
        else if (transform_start)
            scaled_active <= is_scaled;
    end

    generate if (LEGACY_OPS != 0) begin : legacy_transform
        v2_transformer_ops #(.HEAD_DIM(HEAD_DIM)) transform (
            .clk(clk), .reset(reset), .start(transform_start && !is_scaled), .operation(transform_op),
            .source(vector_input), .destination(vector_output), .auxiliary(auxiliary),
            .extra(extra), .count(vector_count), .done(legacy_done), .error(legacy_error),
            .read_a(legacy_read_a), .read_b(legacy_read_b), .read_c(legacy_read_c),
            .data_a(transform_data_a), .data_b(transform_data_b),
            .data_c(transform_data_c), .write_enable(legacy_write_enable),
            .write_address(legacy_write_address), .write_data(legacy_write_data)
        );
    end else begin : no_transform
        assign legacy_done = 1'b0;
        assign legacy_error = 1'b0;
        assign legacy_read_a = 16'd0;
        assign legacy_read_b = 16'd0;
        assign legacy_read_c = 16'd0;
        assign legacy_write_enable = 1'b0;
        assign legacy_write_address = 16'd0;
        assign legacy_write_data = 32'd0;
    end endgenerate

    // ----- The compute units, once a side (ADR-0021) -----
    // Modes 3, 5 and 6 start theirs in the same cycle; they finish in the same cycle unless one fails.
    wire side_a_on = lane_mode != 3'd2 && lane_mode != 3'd4, side_b_on = lane_mode == 3'd2 || lane_mode == 3'd3 || three;
    wire side_c_on = lane_mode == 3'd4 || three;
    wire side_a_done, side_a_error, side_a_ready, side_a_stalled;
    wire side_b_done, side_b_error, side_b_ready, side_b_stalled;
    wire side_c_done, side_c_error, side_c_ready, side_c_stalled;
    // Registered copies of reset for the sides: their fan-out is thousands of flops across
    // dies. All three are one cycle late and stay in step.
    (* keep = "true" *) reg side_a_reset;
    always @(posedge clk) side_a_reset <= reset;
    wire attend_cancel = seq_attending && seq_done && seq_error;
    vector_side #(.HEAD_DIM(HEAD_DIM), .LANES(VECTOR_LANES), .SCORE_WORDS(SCORE_WORDS), .KV8(KV8), .BATCHED(BATCHED),
                  .SCRATCH_LATENCY(SCRATCH_LATENCY), .STREAM_LANES(SEQ_VLANES)) side_a (
        .clk(clk), .reset(side_a_reset), .transform_start(transform_start && is_scaled && side_a_on), .transform_pack(is_kv_pack),
        .attend_start(seq_attend_start && side_a_on), .attend_command(is_seq_attend),
        .skip_tail({three, three || lane_mode == 3'd3}), .cancel(attend_cancel), .operation(transform_op),
        .source(vector_input), .destination(vector_output), .auxiliary(auxiliary), .extra(extra),
        .count(vector_count), .table_base(exp_table),
        .query(seq_query), .context_base(seq_output), .attend_table(seq_table), .positions(seq_count_q),
        .value_offset(seq_kv_words_r), .last_query(cmd[114:112]), .more_heads(seq_more),
        .beat_valid(seq_att_valid && side_a_on), .beat(seq_att_data), .beat_ready(side_a_ready), .stalled(side_a_stalled),
        .done(side_a_done), .error(side_a_error),
        .read_a(scaled_a_addresses), .read_b(scaled_b_addresses), .read_c(scaled_c_addresses),
        .data_a(scaled_data_a_lanes), .data_b(scaled_data_b_lanes),
        .data_c(scratch_rdata_q[32*2*VECTOR_LANES +: 32*VECTOR_LANES]), .write_enable(scaled_write_enable),
        .write_address(scaled_write_address), .write_data(scaled_write_lanes), .write_mask(scaled_write_mask));
    wire second_write_enable;
    wire [15:0] second_write_address;
    wire [32*VECTOR_LANES-1:0] second_write_lanes;
    wire [VECTOR_LANES-1:0] second_write_mask;
    wire [16*VECTOR_LANES-1:0] second_a, second_b, second_c;
    generate if (SIDES > 1) begin : second_side
        (* keep = "true" *) reg side_b_reset;
        always @(posedge clk) side_b_reset <= reset;
        vector_side #(.HEAD_DIM(HEAD_DIM), .LANES(VECTOR_LANES), .SCORE_WORDS(SCORE_WORDS), .KV8(KV8), .BATCHED(BATCHED),
                      .SCRATCH_LATENCY(SCRATCH_LATENCY), .STREAM_LANES(SEQ_VLANES), .TAG(1)) side_b (
            .clk(clk), .reset(side_b_reset), .transform_start(transform_start && is_scaled && side_b_on), .transform_pack(is_kv_pack),
            .attend_start(seq_attend_start && side_b_on), .attend_command(is_seq_attend),
            .skip_tail({1'b0, three}), .cancel(attend_cancel), .operation(transform_op),
            .source(vector_input), .destination(vector_output), .auxiliary(auxiliary), .extra(extra),
            .count(vector_count), .table_base(exp_table),
            .query(seq_query), .context_base(seq_output), .attend_table(seq_table), .positions(seq_count_q),
            .value_offset(seq_kv_words_r), .last_query(cmd[114:112]), .more_heads(seq_more),
            .beat_valid(seq_att_valid && side_b_on), .beat(seq_att_data), .beat_ready(side_b_ready), .stalled(side_b_stalled),
            .done(side_b_done), .error(side_b_error),
            .read_a(second_a), .read_b(second_b), .read_c(second_c),
            .data_a(second_rdata[0 +: 32*VECTOR_LANES]), .data_b(second_rdata[32*VECTOR_LANES +: 32*VECTOR_LANES]),
            .data_c(second_rdata[32*2*VECTOR_LANES +: 32*VECTOR_LANES]), .write_enable(second_write_enable),
            .write_address(second_write_address), .write_data(second_write_lanes), .write_mask(second_write_mask));
`ifndef SYNTHESIS
        always @(posedge clk)
            if (!reset && (lane_mode == 3'd3 || three) && (side_a_ready != side_b_ready ||
                (side_a_done != side_b_done && !side_a_error && !side_b_error)))
                $fatal(1, "the two sides are out of step");
`endif
    end else begin : one_side
        assign {side_b_done, side_b_error, side_b_ready, side_b_stalled} = 4'd0;
        assign {second_a, second_b, second_c} = '0;
        assign {second_write_enable, second_write_address, second_write_lanes, second_write_mask} = '0;
    end endgenerate
    wire third_write_enable;
    wire [15:0] third_write_address;
    wire [32*VECTOR_LANES-1:0] third_write_lanes;
    wire [VECTOR_LANES-1:0] third_write_mask;
    wire [16*VECTOR_LANES-1:0] third_a, third_b, third_c;
    generate if (SIDES > 2) begin : third_side
        (* keep = "true" *) reg side_c_reset;
        always @(posedge clk) side_c_reset <= reset;
        vector_side #(.HEAD_DIM(HEAD_DIM), .LANES(VECTOR_LANES), .SCORE_WORDS(SCORE_WORDS), .KV8(KV8), .BATCHED(BATCHED),
                      .SCRATCH_LATENCY(SCRATCH_LATENCY), .STREAM_LANES(SEQ_VLANES), .TAG(2)) side_c (
            .clk(clk), .reset(side_c_reset), .transform_start(transform_start && is_scaled && side_c_on), .transform_pack(is_kv_pack),
            .attend_start(seq_attend_start && side_c_on), .attend_command(is_seq_attend),
            .skip_tail({lane_mode == 3'd6, 1'b0}), .cancel(attend_cancel), .operation(transform_op),
            .source(vector_input), .destination(vector_output), .auxiliary(auxiliary), .extra(extra),
            .count(vector_count), .table_base(exp_table),
            .query(seq_query), .context_base(seq_output), .attend_table(seq_table), .positions(seq_count_q),
            .value_offset(seq_kv_words_r), .last_query(cmd[114:112]), .more_heads(seq_more),
            .beat_valid(seq_att_valid && side_c_on), .beat(seq_att_data), .beat_ready(side_c_ready), .stalled(side_c_stalled),
            .done(side_c_done), .error(side_c_error),
            .read_a(third_a), .read_b(third_b), .read_c(third_c),
            .data_a(third_rdata[0 +: 32*VECTOR_LANES]), .data_b(third_rdata[32*VECTOR_LANES +: 32*VECTOR_LANES]),
            .data_c(third_rdata[32*2*VECTOR_LANES +: 32*VECTOR_LANES]), .write_enable(third_write_enable),
            .write_address(third_write_address), .write_data(third_write_lanes), .write_mask(third_write_mask));
`ifndef SYNTHESIS
        always @(posedge clk)
            if (!reset && three && (side_a_ready != side_c_ready ||
                (side_a_done != side_c_done && !side_a_error && !side_b_error && !side_c_error)))
                $fatal(1, "the third side is out of step");
`endif
    end else begin : two_sides
        assign {side_c_done, side_c_error, side_c_ready, side_c_stalled} = 4'd0;
        assign {third_a, third_b, third_c} = '0;
        assign {third_write_enable, third_write_address, third_write_lanes, third_write_mask} = '0;
    end endgenerate
    // An error on one side ends the command at once, and the controller then stays halted.
    // Registered: the sides are on another die. A side's done is a one-cycle pulse, and the
    // controller waits in its wait state for it, so one cycle late is safe.
    always @(posedge clk) begin
        scaled_done <= !reset && (side_a_done || side_b_done || side_c_done);
        scaled_error <= !reset && ((side_a_done && side_a_error) || (side_b_done && side_b_error) || (side_c_done && side_c_error));
    end
    assign scaled_stalled = side_a_stalled || side_b_stalled || side_c_stalled;
    assign attention_ready = side_a_on ? side_a_ready : side_b_on ? side_b_ready : side_c_ready;

    // Weight streaming: wide reader -> stream_gemv lanes -> INT32 to scratch.
    wire stream_start = dispatch && is_stream && stream_ok_q;
    wire stream_out_valid, stream_out_ready, stream_reader_done, stream_reader_error;
    wire [8*STREAM_BYTES-1:0] stream_out_data;
    wire stream_engine_done, stream_engine_error, stream_engine_busy, stream_engine_stalled;
    wire [16*READ_LANES-1:0] stream_read_addresses;
    wire [15:0] stream_read_address = stream_read_addresses[15:0];
    wire [15:0] stream_write_address;
    wire [127:0] stream_write_data;
    wire [3:0] stream_write_mask;
    wire stream_write_enable, stream_beat, stream_write_second, stream_write_third, stream_write_both;
    reg stream_engine_finished, stream_reader_finished, stream_failed;
    wire stream_abort = stream_reader_done && stream_reader_error;

    // Lane ports: AR, AW, W and B pass a register slice per lane; the fabric
    // registers R itself (RREADY is always high).
    wire [HBM_LANES*ADDR_BITS-1:0] lane_araddr, lane_awaddr;
    wire [HBM_LANES*8-1:0] lane_arlen, lane_awlen;
    wire [HBM_LANES*3-1:0] lane_arsize, lane_awsize;
    wire [HBM_LANES*2-1:0] lane_arburst, lane_awburst, lane_bresp;
    wire [HBM_LANES*8*STREAM_BYTES-1:0] lane_wdata;
    wire [HBM_LANES*STREAM_BYTES-1:0] lane_wstrb;
    wire [HBM_LANES-1:0] lane_arvalid, lane_arready, lane_awvalid, lane_awready, lane_wlast, lane_wvalid,
                         lane_wready, lane_bvalid, lane_bready;
    // The engine writes one beat at a time, to one lane. With NARROW_WRITES the beat is cut
    // into pieces of 32 bytes here and one narrow bus goes to all lanes; the HBM port takes
    // 32 bytes a cycle in any case. The engine holds its address until the response.
    localparam integer WRITE_BYTES = 32, PIECES = STREAM_BYTES / WRITE_BYTES;
    localparam integer PIECE_LG = PIECES > 1 ? $clog2(PIECES) : 1, LANE_LG = HBM_LANES > 1 ? $clog2(HBM_LANES) : 1;
    localparam integer NW = 9*WRITE_BYTES + 1;
    wire cut_valid, fabric_wready, fabric_awready;
    localparam integer AWW = ADDR_BITS + 13;
    wire cut_aw_valid;
    wire [LANE_LG-1:0] cut_aw_lane;
    wire [AWW-1:0] cut_aw;
    wire [HBM_LANES-1:0] cut_aw_ready;
    wire [LANE_LG-1:0] cut_lane;
    wire [NW-1:0] cut_data;
    wire [HBM_LANES-1:0] cut_ready;
    generate if (NARROW_WRITES != 0) begin : cut
        initial if (STREAM_BYTES % WRITE_BYTES != 0) $fatal(1, "NARROW_WRITES needs whole 32-byte pieces");
        reg [PIECE_LG-1:0] piece;
        wire taken;
        wire last_piece = piece == PIECE_LG'(PIECES - 1);
        wire [LANE_LG-1:0] lane = HBM_LANES > 1 ? seq_awaddr[$clog2(LANE_STRIPE) +: LANE_LG] : 1'b0;
        assign seq_wready = taken && last_piece;
        always @(posedge clk)
            if (reset) piece <= 0;
            else if (seq_wvalid && taken) piece <= last_piece ? '0 : piece + 1'b1;
        // One stage a die, and one more beside the lanes' ports. Data and address take the same
        // stages, so they keep their order.
        axi_slices #(.W(LANE_LG+NW), .STAGES(4)) bus (.clk(clk), .reset(reset),
            .s_valid(seq_wvalid), .s_ready(taken),
            .s_data({lane, seq_wlast && last_piece, seq_wstrb[piece*WRITE_BYTES +: WRITE_BYTES],
                     seq_wdata[piece*8*WRITE_BYTES +: 8*WRITE_BYTES]}),
            .m_valid(cut_valid), .m_ready(cut_ready[cut_lane]), .m_data({cut_lane, cut_data}));
        // The address goes the same way, so the engine sees one slice's ready beside it.
        localparam integer STRIPE_LG = $clog2(LANE_STRIPE);
        wire [ADDR_BITS-1:0] port_address = LANE_LOCAL_ADDRESSING != 0 && HBM_LANES > 1 ?
            ((seq_awaddr >> (STRIPE_LG + LANE_LG)) << STRIPE_LG) | (seq_awaddr & ADDR_BITS'(LANE_STRIPE - 1)) : seq_awaddr;
        axi_slices #(.W(LANE_LG+AWW), .STAGES(4)) address_bus (.clk(clk), .reset(reset),
            .s_valid(seq_awvalid), .s_ready(seq_awready), .s_data({lane, port_address, seq_awlen, seq_awsize, seq_awburst}),
            .m_valid(cut_aw_valid), .m_ready(cut_aw_ready[cut_aw_lane]), .m_data({cut_aw_lane, cut_aw}));
    end else begin : no_cut
        assign seq_wready = fabric_wready;
        assign seq_awready = fabric_awready;
        assign cut_aw_valid = 1'b0;
        assign cut_aw_lane = '0;
        assign cut_aw = '0;
        assign cut_aw_ready = '0;
        assign cut_valid = 1'b0;
        assign cut_lane = '0;
        assign cut_data = '0;
        assign cut_ready = '0;
    end endgenerate
    genvar pl;
    generate for (pl = 0; pl < HBM_LANES; pl = pl + 1) begin : lane_port
        axi_slice #(.W(ADDR_BITS+13)) ar (.clk(clk), .reset(reset),
            .s_valid(lane_arvalid[pl]), .s_ready(lane_arready[pl]),
            .s_data({lane_araddr[pl*ADDR_BITS +: ADDR_BITS], lane_arlen[8*pl +: 8], lane_arsize[3*pl +: 3], lane_arburst[2*pl +: 2]}),
            .m_valid(hbm_arvalid[pl]), .m_ready(hbm_arready[pl]),
            .m_data({hbm_araddr[pl*ADDR_BITS +: ADDR_BITS], hbm_arlen[8*pl +: 8], hbm_arsize[3*pl +: 3], hbm_arburst[2*pl +: 2]}));
        wire aw_ready;
        if (NARROW_WRITES != 0) begin : aw_from
            assign cut_aw_ready[pl] = aw_ready;
            assign lane_awready[pl] = 1'b0;
        end else begin : aw_wide
            assign lane_awready[pl] = aw_ready;
        end
        axi_slices #(.W(AWW), .STAGES(NARROW_WRITES != 0 ? 1 : 3)) aw (.clk(clk), .reset(reset),
            .s_valid(NARROW_WRITES != 0 ? cut_aw_valid && cut_aw_lane == LANE_LG'(pl) : lane_awvalid[pl]), .s_ready(aw_ready),
            .s_data(NARROW_WRITES != 0 ? cut_aw :
                {lane_awaddr[pl*ADDR_BITS +: ADDR_BITS], lane_awlen[8*pl +: 8], lane_awsize[3*pl +: 3], lane_awburst[2*pl +: 2]}),
            .m_valid(hbm_awvalid[pl]), .m_ready(hbm_awready[pl]),
            .m_data({hbm_awaddr[pl*ADDR_BITS +: ADDR_BITS], hbm_awlen[8*pl +: 8], hbm_awsize[3*pl +: 3], hbm_awburst[2*pl +: 2]}));
        if (NARROW_WRITES == 0) begin : wide_w
            axi_slices #(.W(9*STREAM_BYTES+1), .STAGES(3)) w (.clk(clk), .reset(reset),
                .s_valid(lane_wvalid[pl]), .s_ready(lane_wready[pl]),
                .s_data({lane_wdata[pl*8*STREAM_BYTES +: 8*STREAM_BYTES], lane_wstrb[pl*STREAM_BYTES +: STREAM_BYTES], lane_wlast[pl]}),
                .m_valid(hbm_wvalid[pl]), .m_ready(hbm_wready[pl]),
                .m_data({hbm_wdata[pl*8*STREAM_BYTES +: 8*STREAM_BYTES], hbm_wstrb[pl*STREAM_BYTES +: STREAM_BYTES], hbm_wlast[pl]}));
        end else begin : narrow_w
            axi_slices #(.W(NW), .STAGES(2)) w (.clk(clk), .reset(reset),
                .s_valid(cut_valid && cut_lane == LANE_LG'(pl)), .s_ready(cut_ready[pl]), .s_data(cut_data),
                .m_valid(hbm_wvalid[pl]), .m_ready(hbm_wready[pl]),
                .m_data({hbm_wlast[pl], hbm_wstrb[pl*STREAM_BYTES +: WRITE_BYTES],
                         hbm_wdata[pl*8*STREAM_BYTES +: 8*WRITE_BYTES]}));
            if (STREAM_BYTES > WRITE_BYTES) begin : unused
                assign hbm_wdata[pl*8*STREAM_BYTES + 8*WRITE_BYTES +: 8*(STREAM_BYTES-WRITE_BYTES)] = '0;
                assign hbm_wstrb[pl*STREAM_BYTES + WRITE_BYTES +: STREAM_BYTES-WRITE_BYTES] = '0;
            end
            assign lane_wready[pl] = 1'b0;         // the fabric's own path is not used
        end
        axi_slice #(.W(2)) b (.clk(clk), .reset(reset),
            .s_valid(hbm_bvalid[pl]), .s_ready(hbm_bready[pl]), .s_data(hbm_bresp[2*pl +: 2]),
            .m_valid(lane_bvalid[pl]), .m_ready(lane_bready[pl]), .m_data(lane_bresp[2*pl +: 2]));
    end endgenerate

    // Only an arbitration preference, so it can arrive a cycle late.
    reg [1:0] critical_q;
    always @(posedge clk) critical_q <= reset ? 2'b00 : {scaled_stalled, stream_engine_stalled};
    hbm_lane_fabric #(.OPEN_WRITES(KV8 != 0 ? 15 : 1), .LANES(HBM_LANES), .DATA_BYTES(STREAM_BYTES), .ADDR_BITS(ADDR_BITS),
                      .STRIPE_BYTES(LANE_STRIPE), .LOCAL_ADDRESSING(LANE_LOCAL_ADDRESSING),
                      .GRANTS((SEQ_TURN ? 8 : 4) * STREAM_OUTSTANDING)) lanes (
        .clk(clk), .reset(reset), .critical(critical_q),
        .s_araddr(fab_araddr), .s_arlen(fab_arlen), .s_arsize(fab_arsize), .s_arburst(fab_arburst),
        .s_arvalid(fab_arvalid), .s_arready(fab_arready), .s_rdata(fab_rdata), .s_rresp(fab_rresp),
        .s_rlast(fab_rlast), .s_rvalid(fab_rvalid),
        .w_awaddr(seq_awaddr), .w_awlen(seq_awlen), .w_awsize(seq_awsize), .w_awburst(seq_awburst),
        .w_awvalid(seq_awvalid), .w_awready(fabric_awready), .w_wdata(seq_wdata), .w_wstrb(seq_wstrb),
        .w_wlast(seq_wlast), .w_wvalid(seq_wvalid), .w_wready(fabric_wready), .w_bresp(seq_bresp),
        .w_bvalid(seq_bvalid), .w_bready(seq_bready),
        .m_axi_araddr(lane_araddr), .m_axi_arlen(lane_arlen), .m_axi_arsize(lane_arsize),
        .m_axi_arburst(lane_arburst), .m_axi_arvalid(lane_arvalid), .m_axi_arready(lane_arready),
        .m_axi_rdata(hbm_rdata), .m_axi_rresp(hbm_rresp), .m_axi_rlast(hbm_rlast),
        .m_axi_rvalid(hbm_rvalid), .m_axi_rready(hbm_rready),
        .m_axi_awaddr(lane_awaddr), .m_axi_awlen(lane_awlen), .m_axi_awsize(lane_awsize),
        .m_axi_awburst(lane_awburst), .m_axi_awvalid(lane_awvalid), .m_axi_awready(lane_awready),
        .m_axi_wdata(lane_wdata), .m_axi_wstrb(lane_wstrb), .m_axi_wlast(lane_wlast),
        .m_axi_wvalid(lane_wvalid), .m_axi_wready(lane_wready), .m_axi_bresp(lane_bresp),
        .m_axi_bvalid(lane_bvalid), .m_axi_bready(lane_bready)
    );

    // The engine, with its own ports or over the lanes.
    generate if (WIDE_PORTS == 0) begin : lane_weights
        hbm_striped_reader #(.LANES(HBM_LANES), .DATA_BYTES(STREAM_BYTES), .ADDR_BITS(ADDR_BITS),
                             .STRIPE_BYTES(LANE_STRIPE), .MAX_BURST(LANE_MAX_BURST),
                             .OUTSTANDING(STREAM_OUTSTANDING),
                             .LANE_FIFO(LANE_MAX_BURST < 64 ? 128 : 2 * LANE_MAX_BURST),
                             .LOCAL_ADDRESSING(LANE_LOCAL_ADDRESSING)) weight_reader (
            .clk(clk), .reset(reset),
            .request_valid(stream_start), .request_ready(stream_reader_ready),
            .request_address({{(ADDR_BITS-32){1'b0}}, stream_address}), .request_last(1'b1), .request_beats(stream_beats_q),
            .out_valid(stream_out_valid), .out_ready(stream_out_ready), .out_data(stream_out_data),
            .done(stream_reader_done), .error(stream_reader_error),
            .m_axi_araddr(fab_araddr[0 +: HBM_LANES*ADDR_BITS]),
            .m_axi_arlen(fab_arlen[0 +: HBM_LANES*8]),
            .m_axi_arsize(fab_arsize[0 +: HBM_LANES*3]),
            .m_axi_arburst(fab_arburst[0 +: HBM_LANES*2]),
            .m_axi_arvalid(fab_arvalid[0 +: HBM_LANES]),
            .m_axi_arready(fab_arready[0 +: HBM_LANES]),
            .m_axi_rdata(fab_rdata[0 +: HBM_LANES*8*STREAM_BYTES]),
            .m_axi_rresp(fab_rresp[0 +: HBM_LANES*2]),
            .m_axi_rlast(fab_rlast[0 +: HBM_LANES]),
            .m_axi_rvalid(fab_rvalid[0 +: HBM_LANES]),
            .m_axi_rready()
        );
        stream_gemv #(.DATA_BYTES(STREAM_BYTES), .MAX_TOKENS(STREAM_TOKENS),
                      .MAX_COLUMNS(STREAM_MAX_COLUMNS)) weight_stream (
            .clk(clk), .reset(reset), .start(stream_start), .abort(stream_abort),
            .activation(stream_act), .output_base(stream_out), .rows(stream_rows),
            .columns(stream_columns), .tokens(stream_tokens),
            .scaled(stream_scaled), .step_base(stream_step),
            .done(stream_engine_done), .error(stream_engine_error), .busy(stream_engine_busy), .stalled(stream_engine_stalled),
            .read_address(stream_read_addresses[15:0]), .read_data(rq_a0),
            .write_enable(stream_write_enable), .write_address(stream_write_address),
            .write_data(stream_write_data[31:0]),
            .in_valid(stream_out_valid), .in_ready(stream_out_ready), .in_data(stream_out_data)
        );
        assign stream_write_mask = 4'b0001;
        assign stream_write_second = 1'b0;
        assign stream_write_third = 1'b0;
        assign stream_write_both = 1'b0;
        assign stream_write_data[127:32] = 96'd0;
        assign stream_beat = 1'b0;                 // counted at the lanes
        if (READ_LANES > 1) assign stream_read_addresses[16*READ_LANES-1:16] = '0;
        assign wide_araddr = '0;
        assign wide_arlen = '0;
        assign wide_arvalid = '0;
    end else begin : wide_weights
        wide_gemv #(.PORTS(WIDE_PORTS), .INPUTS(STREAM_TOKENS), .MAX_COLUMNS(STREAM_MAX_COLUMNS),
                    .READ_WORDS(READ_LANES), .READ_LATENCY(SCRATCH_LATENCY), .PICK(PICK)) weight_stream (
            .clk(clk), .reset(reset), .start(stream_start),
            .address({2'b00, stream_address[31:5]} >> $clog2(WIDE_PORTS)),
            .activation(stream_act), .output_base(stream_out), .rows(stream_rows), .columns(stream_columns),
            .inputs(stream_tokens), .step_base(stream_step), .twin(stream_twin), .second(SIDES > 1 && lane_mode == 3'd2),
            .triple(stream_triple), .third(SIDES > 2 && lane_mode == 3'd4), .merge(stream_merge), .pick(stream_pick),
            .done(stream_engine_done), .error(stream_engine_error), .busy(stream_engine_busy),
            .stalled(stream_engine_stalled), .beat(stream_beat),
            .read_address(stream_read_addresses), .read_data(scaled_data_a_lanes[32*READ_LANES-1:0]),
            .read_data_b(second_rdata[32*READ_LANES-1:0]), .read_data_c(third_rdata[32*READ_LANES-1:0]),
            .write_second(stream_write_second), .write_third(stream_write_third), .write_both(stream_write_both),
            .write_enable(stream_write_enable), .write_address(stream_write_address),
            .write_mask(stream_write_mask), .write_data(stream_write_data),
            .araddr(wide_araddr), .arlen(wide_arlen), .arvalid(wide_arvalid), .arready(wide_arready),
            .rdata(wide_rdata), .rerror(wide_rerror), .rlast(wide_rlast), .rvalid(wide_rvalid));
        // The engine reports its own bus errors, after its last read has come back.
        assign stream_reader_ready = 1'b1;
        assign stream_reader_done = stream_engine_done;
        assign stream_reader_error = 1'b0;
        assign stream_out_valid = 1'b0;
        assign stream_out_ready = 1'b0;
        assign stream_out_data = '0;
        assign fab_araddr[0 +: HBM_LANES*ADDR_BITS] = '0;
        assign fab_arlen[0 +: HBM_LANES*8] = '0;
        assign fab_arsize[0 +: HBM_LANES*3] = '0;
        assign fab_arburst[0 +: HBM_LANES*2] = '0;
        assign fab_arvalid[0 +: HBM_LANES] = '0;
    end endgenerate

    // Free-running 64-bit telemetry. COUNTER_SNAPSHOT copies a coherent
    // snapshot into scratch as low/high word pairs, from where DMA_STORE
    // exports it. Index map is documented in docs/v2/TELEMETRY.md.
    reg [63:0] counter [0:COUNTERS-1];
    localparam integer LANE_COUNTERS = HBM_LANES + 2;
    localparam integer SNAP_CAPACITY = LANE_COUNTERS > COUNTERS ? LANE_COUNTERS : COUNTERS;
    reg [63:0] snapshot [0:SNAP_CAPACITY-1];
    reg [7:0] snapshot_words;
    reg [31:0] last_config_word;
    reg [63:0] lane_busy_cycles [0:HBM_LANES-1];
    reg [63:0] lane_critical_wait_cycles;
    wire lane_page = cmd[21:16] != 0;
    // A written beat counts once, with its last piece.
    wire [HBM_LANES-1:0] lane_beat_ends;
    genvar tl;
    generate for (tl = 0; tl < HBM_LANES; tl = tl + 1) begin : lane_count
        if (NARROW_WRITES == 0) assign lane_beat_ends[tl] = 1'b1;
        else begin : pieces
            reg [PIECE_LG-1:0] piece;
            assign lane_beat_ends[tl] = piece == PIECE_LG'(PIECES - 1);
            always @(posedge clk)
                if (reset) piece <= '0;
                else if (hbm_wvalid[tl] && hbm_wready[tl]) piece <= lane_beat_ends[tl] ? '0 : piece + 1'b1;
        end
    end endgenerate
    wire [HBM_LANES-1:0] lane_transfer = (hbm_rvalid & hbm_rready) | (hbm_wvalid & hbm_wready & lane_beat_ends);
    wire weight_wait = stream_engine_stalled && |(fab_arvalid[0 +: HBM_LANES] &
                                                  ~fab_arready[0 +: HBM_LANES]);
    wire state_wait = scaled_stalled && |(fab_arvalid[HBM_LANES +: HBM_LANES] &
                                          ~fab_arready[HBM_LANES +: HBM_LANES]);
    reg [HBM_LANES-1:0] lane_transfer_q;
    integer monitor_lane;
    reg lane_wait_q;
    always @(posedge clk) begin
        lane_wait_q <= !reset && (weight_wait || state_wait);
        lane_transfer_q <= reset ? '0 : lane_transfer;
        for (monitor_lane = 0; monitor_lane < HBM_LANES; monitor_lane = monitor_lane + 1)
            if (reset)
                lane_busy_cycles[monitor_lane] <= 0;
            else if (lane_transfer_q[monitor_lane])
                lane_busy_cycles[monitor_lane] <= lane_busy_cycles[monitor_lane] + 1'b1;
        if (reset)
            lane_critical_wait_cycles <= 0;
        else if (lane_wait_q)
            lane_critical_wait_cycles <= lane_critical_wait_cycles + 1'b1;
    end
    reg [15:0] snapshot_base;
    reg [7:0] snapshot_word;
    wire [31:0] snapshot_end = {16'b0, local_base} + 2 * (lane_page ? LANE_COUNTERS : COUNTERS);
    wire snapshot_legal = cmd[127:64] == 0 && cmd[47:22] == 0 &&
                          (!lane_page || cmd[21:16] == HBM_LANES) &&
                          snapshot_end <= LOCAL_WORDS;
    wire matrix_state = state == DOT_START || state == DOT_TILE || state == DOT_WAIT ||
                        state == STREAM_WAIT;
    wire vector_state = state == TRANSFORMER_WAIT || state == VECTOR_ARGMAX ||
                        state == VECTOR_REQUANTIZE || state == SEQ_ATTEND_WAIT;
    // Beat counters add every lane's beats of the cycle.
    reg [7:0] weight_beats_now, state_beats_now;
    integer beat_lane;
    always @* begin
        weight_beats_now = {7'd0, stream_beat};
        state_beats_now = 0;
        for (beat_lane = 0; beat_lane < HBM_LANES; beat_lane = beat_lane + 1) begin
            weight_beats_now = weight_beats_now + {7'd0, fab_rvalid[beat_lane]};
            state_beats_now = state_beats_now + {7'd0, fab_rvalid[HBM_LANES + beat_lane]};
        end
    end
    // Registered once: these come from far away. Each is counted one cycle late; a snapshot
    // runs only after the commands that caused them, so the values it reads do not change.
    reg ev_scaled_stalled, ev_seq_write, ev_m_axi_write;
    always @(posedge clk) begin
        ev_scaled_stalled <= !reset && scaled_stalled;
        ev_seq_write <= !reset && seq_wvalid && seq_wready;
        ev_m_axi_write <= !reset && m_axi_wvalid && m_axi_wready;
    end
    wire [COUNTERS-1:0] counter_event = {
        ev_scaled_stalled,                                        // 14 attention waits on the KV stream
        ev_seq_write,                                             // 13 sequence-state write beats
        state_beats_now != 0,                                     // 12 sequence-state read beats (by lane count)
        dispatch && opcode == CONFIG_UPDATE,                      // 11 configuration commands
        state == IDLE && !command_valid && !halted,               // 10 waiting on host
        state == DMA_WAIT,                                        // 9  foreground DMA wait
        vector_state,                                             // 8  vector/attention
        matrix_state,                                             // 7  matrix (GEMV/GEMM/stream)
        stream_engine_stalled,                                    // 6  stream starved for weights
        weight_beats_now != 0,                                    // 5  wide weight beats (by lane count)
        ev_m_axi_write,                                           // 4  narrow write beats
        m_axi_rvalid && m_axi_rready,                             // 3  narrow read beats
        finished && finished_ready,                               // 2  completed commands
        state != IDLE || prefetch_pending,                        // 1  busy
        1'b1                                                      // 0  cycles
    };
    integer counter_index;
    always @(posedge clk) begin
        for (counter_index = 0; counter_index < COUNTERS; counter_index = counter_index + 1)
            if (reset)
                counter[counter_index] <= 0;
            else if (counter_index == 5)
                counter[counter_index] <= counter[counter_index] + {56'd0, weight_beats_now};
            else if (counter_index == 12)
                counter[counter_index] <= counter[counter_index] + {56'd0, state_beats_now};
            else if (counter_event[counter_index])
                counter[counter_index] <= counter[counter_index] + 1'b1;
    end

    // ----- Scratch write bus -----
    // Compute writers (scaled vector unit, legacy ops, stream drain, and the
    // FSM's staged writes) are mutually exclusive by command; the DMA write
    // waits while any of them writes.
    localparam integer BANK_BITS = $clog2(SCRATCH_BANKS);
    localparam integer FW = MATRIX_COLUMNS > 1 ? MATRIX_COLUMNS : 1;
    initial begin
        if (FW > SCRATCH_BANKS || VECTOR_LANES > SCRATCH_BANKS)
            $fatal(1, "SCRATCH_BANKS must cover MATRIX_COLUMNS and VECTOR_LANES");
        if (LOCAL_WORDS % SCRATCH_BANKS != 0)
            $fatal(1, "LOCAL_WORDS must be a multiple of SCRATCH_BANKS");
    end
    reg [FW-1:0] fw_valid;
    reg [15:0] fw_addr [0:FW-1];
    reg [31:0] fw_data [0:FW-1];

    reg [SCRATCH_BANKS-1:0] cwe;
    reg [15:0] cwa [0:SCRATCH_BANKS-1];
    reg [31:0] cwd [0:SCRATCH_BANKS-1];
    reg [15:0] write_word;
    // The scaled unit's write port is registered, so its overflow checks never
    // reach the bank select, the DMA write grant or the scratch write stage.
    // A write lands one cycle later. The unit raises `done` in that cycle and
    // the next command is dispatched later still, and within a command no
    // element reads a word that an earlier element writes (transform_legal;
    // the in-place residual reads each word before replacing it).
    reg scaled_we_q;
    reg [15:0] scaled_wa_q;
    reg [VECTOR_LANES-1:0] scaled_wm_q;
    reg [32*VECTOR_LANES-1:0] scaled_wd_q;
    always @(posedge clk) begin
        scaled_we_q <= !reset && scaled_active && scaled_write_enable;
        scaled_wa_q <= scaled_write_address;
        scaled_wm_q <= scaled_write_mask;
        scaled_wd_q <= scaled_write_lanes;
    end
    // So are the words SEQ_READ restores: the last one leaves the engine at least
    // two cycles before its `done`.
    reg slot_we_q;
    reg [15:0] slot_wa_q;
    reg [32*VECTOR_LANES-1:0] slot_wd_q;
    always @(posedge clk) begin
        slot_we_q <= !reset && state == SLOT_READ && seq_att_valid;
        slot_wa_q <= slot_cursor;
        slot_wd_q <= (32*VECTOR_LANES)'(seq_att_data);
    end
    // Lane l of a vector write goes to the word l after the first, so the lanes reach
    // their banks by one rotation, in steps of 1, 2, 4... banks. Banks before the first
    // word's hold words of the next row.
    wire [15:0] vector_wa = slot_we_q ? slot_wa_q : scaled_wa_q;
    reg [SCRATCH_BANKS-1:0] turned_we;
    reg [32*SCRATCH_BANKS-1:0] turned_wd;
    integer ws;
    always @* begin
        turned_we = slot_we_q ? SCRATCH_BANKS'({ATT_LANES{1'b1}}) : scaled_we_q ? SCRATCH_BANKS'(scaled_wm_q) : '0;
        turned_wd = (32*SCRATCH_BANKS)'(slot_we_q ? slot_wd_q : scaled_wd_q);
        for (ws = 0; ws < BANK_BITS; ws = ws + 1)
            if (vector_wa[ws]) begin
                turned_we = (turned_we << (1 << ws)) | (turned_we >> (SCRATCH_BANKS - (1 << ws)));
                turned_wd = (turned_wd << (32 << ws)) | (turned_wd >> (32*SCRATCH_BANKS - (32 << ws)));
            end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && slot_we_q && scaled_we_q) $fatal(1, "two vector writes in one cycle");
`endif
    integer wb, wl, wf;
    always @* begin
        wl = 0;
        write_word = 0;
        for (wb = 0; wb < SCRATCH_BANKS; wb = wb + 1) begin
            cwe[wb] = turned_we[wb];
            cwa[wb] = ((vector_wa >> BANK_BITS) + 16'(wb < 32'(vector_wa[BANK_BITS-1:0]))) << BANK_BITS | 16'(wb);
            cwd[wb] = turned_wd[32*wb +: 32];
        end
        if (!scaled_active && legacy_write_enable) begin
            cwe[legacy_write_address[BANK_BITS-1:0]] = 1'b1;
            cwa[legacy_write_address[BANK_BITS-1:0]] = legacy_write_address;
            cwd[legacy_write_address[BANK_BITS-1:0]] = legacy_write_data;
        end
        if (stream_write_enable && (side_a_on || stream_write_both) && !stream_write_second && !stream_write_third)
            for (wl = 0; wl < 4; wl = wl + 1)
                if (stream_write_mask[wl]) begin
                    write_word = stream_write_address + 16'(wl);
                    cwe[write_word[BANK_BITS-1:0]] = 1'b1;
                    cwa[write_word[BANK_BITS-1:0]] = write_word;
                    cwd[write_word[BANK_BITS-1:0]] = stream_write_data[32*wl +: 32];
                end
        for (wf = 0; wf < FW; wf = wf + 1)
            if (fw_valid[wf]) begin
                cwe[fw_addr[wf][BANK_BITS-1:0]] = 1'b1;
                cwa[fw_addr[wf][BANK_BITS-1:0]] = fw_addr[wf];
                cwd[fw_addr[wf][BANK_BITS-1:0]] = fw_data[wf];
            end
    end

    wire [BANK_BITS-1:0] dma_bank = dma_local[BANK_BITS-1:0];
    // Any compute write holds the DMA back, whichever bank it goes to: the exact bank
    // would tie the DMA's handshake to the write steering above.
    // A background load may run under a vector command of side B or C alone.
    reg [15:0] second_wa_q;
    reg [VECTOR_LANES-1:0] second_wm_q;
    reg [32*VECTOR_LANES-1:0] second_wd_q;
    always @(posedge clk) begin
        second_wa_q <= second_write_address;
        second_wm_q <= second_write_mask;
        second_wd_q <= second_write_lanes;
    end
    reg [15:0] third_wa_q;
    reg [VECTOR_LANES-1:0] third_wm_q;
    reg [32*VECTOR_LANES-1:0] third_wd_q;
    always @(posedge clk) begin
        third_wa_q <= third_write_address;
        third_wm_q <= third_write_mask;
        third_wd_q <= third_write_lanes;
    end
    // The same signals as second_we_q and third_we_q, which sit beside sides B and C's memories,
    // kept here for the DMA's handshake.
    (* keep = "true" *) reg second_we_hold;
    always @(posedge clk) second_we_hold <= !reset && scaled_active && second_write_enable;
    (* keep = "true" *) reg third_we_hold;
    always @(posedge clk) third_we_hold <= !reset && scaled_active && third_write_enable;
    assign dma_write_ok = !scaled_we_q && !second_we_hold && !third_we_hold && !slot_we_q && !stream_write_enable && fw_valid == 0 &&
                          !(!scaled_active && legacy_write_enable);
    reg [SCRATCH_BANKS-1:0] bwe;
    reg [15:0] bwa [0:SCRATCH_BANKS-1];
    reg [31:0] bwd [0:SCRATCH_BANKS-1];
    always @* begin
        bwe = cwe;
        for (wb = 0; wb < SCRATCH_BANKS; wb = wb + 1) begin
            bwa[wb] = cwa[wb];
            bwd[wb] = cwd[wb];
        end
        if (local_write && side_a_on) begin
            bwe[dma_bank] = 1'b1;
            bwa[dma_bank] = dma_local;
            bwd[dma_bank] = local_write_data;
        end
    end
    genvar gb;
    generate for (gb = 0; gb < SCRATCH_BANKS; gb = gb + 1) begin : write_bus
        assign bank_we[gb] = bwe[gb];
        assign bank_waddr[16*gb +: 16] = bwa[gb];
        assign bank_wdata[32*gb +: 32] = bwd[gb];
    end endgenerate

    // ----- Scratch read ports -----
    // One-cycle-latency readers present the address for the data they consume
    // in the NEXT cycle. In IDLE the port serves only the gather index of the
    // command being dispatched; every other command issues its first read after
    // dispatch, so no command decode reaches the scratch.
    reg [15:0] a0_address;
    always @* begin
        a0_address = gather_index_address;              // IDLE: gather index at dispatch
        case (state)
            STREAM_WAIT: a0_address = stream_read_address;
            VECTOR_ARGMAX: a0_address = arg_address;
            VECTOR_REQUANTIZE: a0_address = activation_base + row;
            DMA_WAIT: a0_address = dma_read_local;
            TRANSFORMER_WAIT: a0_address = scaled_active ? scaled_read_a : legacy_read_a;
            SEQ_ATTEND_WAIT: a0_address = scaled_read_a;
            SLOT_WRITE: a0_address = slot_cursor;
            SEQ_WAIT: a0_address = seq_scratch_address[15:0];
            default: begin end
        endcase
    end
    assign scratch_raddr[0 +: 16] = a0_address;
    assign scratch_raddr[16*VECTOR_LANES +: 16] = scaled_active ? scaled_read_b : legacy_read_b;
    assign scratch_raddr[16*2*VECTOR_LANES +: 16] = scaled_active ? scaled_read_c : legacy_read_c;
    genvar gl;
    generate for (gl = 1; gl < VECTOR_LANES; gl = gl + 1) begin : lane_ports
        assign scratch_raddr[16*gl +: 16] = state == SLOT_WRITE ? slot_cursor + gl :
            state == VECTOR_ARGMAX ? arg_address + 16'(gl) :
            SEQ_READ_WORDS > 1 && state == SEQ_WAIT ? seq_scratch_address[16*(gl % SEQ_READ_WORDS) +: 16] :
            WIDE_PORTS != 0 && state == STREAM_WAIT ? stream_read_addresses[16*(gl % READ_LANES) +: 16] : scaled_a_addresses[16*gl +: 16];
        assign scratch_raddr[16*(VECTOR_LANES + gl) +: 16] = scaled_b_addresses[16*gl +: 16];
        assign scratch_raddr[16*(2*VECTOR_LANES+gl) +: 16]=scaled_c_addresses[16*gl +: 16];
    end endgenerate
    // The same without side A's own units, for the memories of sides B and C: their dies are far from side A.
    wire [16*VECTOR_LANES-1:0] shared_raddr;
    assign shared_raddr[0 +: 16] = state == STREAM_WAIT ? stream_read_address : state == VECTOR_ARGMAX ? arg_address :
        state == DMA_WAIT ? dma_read_local : state == SLOT_WRITE ? slot_cursor :
        state == SEQ_WAIT ? seq_scratch_address[15:0] : gather_index_address;
    generate for (gl = 1; gl < VECTOR_LANES; gl = gl + 1) begin : shared_lanes
        assign shared_raddr[16*gl +: 16] = state == SLOT_WRITE ? slot_cursor + gl :
            state == VECTOR_ARGMAX ? arg_address + 16'(gl) :
            SEQ_READ_WORDS > 1 && state == SEQ_WAIT ? seq_scratch_address[16*(gl % SEQ_READ_WORDS) +: 16] :
                                                      stream_read_addresses[16*(gl % READ_LANES) +: 16];
    end endgenerate

    scratch_mem #(.WORDS(LOCAL_WORDS), .BANKS(SCRATCH_BANKS), .RPORTS(RPORTS),
                  .SYNC_READ(SCRATCH_SYNC), .WRITE_STAGE(1), .ULTRA(SCRATCH_ULTRA),
                  .SHARE(SCRATCH_SHARE), .COPIES(READ_LANES), .PIPE(SCRATCH_PIPE)) scratch_ram (
        .clk(clk), .write_enable(bank_we), .write_address(bank_waddr), .write_data(bank_wdata),
        .read_address(scratch_raddr), .read_data(scratch_rdata));

    generate if (SIDES > 1) begin : second_scratch
        reg second_we_q;                           // side B's vector write, one cycle late
        always @(posedge clk) second_we_q <= !reset && scaled_active && second_write_enable;
        wire [SCRATCH_BANKS-1:0] second_we;
        wire [16*SCRATCH_BANKS-1:0] second_wa;
        wire [32*SCRATCH_BANKS-1:0] second_wd;
        wire copy = lane_mode == 3'd0;             // side B follows side A
        side_writes #(.LANES(VECTOR_LANES), .BANKS(SCRATCH_BANKS)) writes (
            .clk(clk), .reset(reset),
            .vector_enable(copy ? scaled_we_q : second_we_q),
            .vector_address(copy ? scaled_wa_q : second_wa_q),
            .vector_mask(copy ? scaled_wm_q : second_wm_q),
            .vector_data(copy ? scaled_wd_q : second_wd_q),
            .stream_enable(stream_write_enable && (stream_write_both || copy || lane_mode == 3'd2 || stream_write_second)),
            .stream_address(stream_write_address), .stream_mask(stream_write_mask), .stream_data(stream_write_data),
            .word_enable(fw_valid[0]), .word_address(fw_addr[0]), .word_data(fw_data[0]),
            .dma_enable(local_write && lane_mode != 3'd1 && lane_mode != 3'd4), .dma_address(dma_local), .dma_data(local_write_data),
            .bank_enable(second_we), .bank_address(second_wa), .bank_data(second_wd));
        // The controller's readers present the same address on both sides.
        // Registered: a side's start passes through its own registers, so in the first
        // cycle of a wait state it has no read to present (see vector_side, kv8_unit,
        // v2_scaled_ops). The one-cycle-late select changes nothing it consumes.
        (* keep = "true" *) reg units;
        always @(posedge clk) units <= state == TRANSFORMER_WAIT || state == SEQ_ATTEND_WAIT;
        wire [16*RPORTS-1:0] second_raddr;
        assign second_raddr[0 +: 16*VECTOR_LANES] = units ? second_a : shared_raddr;
        assign second_raddr[16*VECTOR_LANES +: 16*VECTOR_LANES] = second_b;
        assign second_raddr[16*2*VECTOR_LANES +: 16*VECTOR_LANES] = second_c;
        scratch_mem #(.WORDS(LOCAL_WORDS), .BANKS(SCRATCH_BANKS), .RPORTS(RPORTS),
                      .SYNC_READ(SCRATCH_SYNC), .WRITE_STAGE(1), .ULTRA(SCRATCH_ULTRA),
                      .SHARE(SCRATCH_SHARE), .COPIES(READ_LANES), .PIPE(SCRATCH_PIPE)) scratch_ram (
            .clk(clk), .write_enable(second_we), .write_address(second_wa), .write_data(second_wd),
            .read_address(second_raddr), .read_data(second_rdata));
    end else begin : one_scratch
        assign second_rdata = '0;
    end endgenerate
    generate if (SIDES > 2) begin : third_scratch
        reg third_we_q;                            // side C's vector write, one cycle late
        always @(posedge clk) third_we_q <= !reset && scaled_active && third_write_enable;
        wire [SCRATCH_BANKS-1:0] third_we;
        wire [16*SCRATCH_BANKS-1:0] third_wa;
        wire [32*SCRATCH_BANKS-1:0] third_wd;
        wire copy = lane_mode == 3'd0;             // side C follows side A
        side_writes #(.LANES(VECTOR_LANES), .BANKS(SCRATCH_BANKS)) writes (
            .clk(clk), .reset(reset),
            .vector_enable(copy ? scaled_we_q : third_we_q),
            .vector_address(copy ? scaled_wa_q : third_wa_q),
            .vector_mask(copy ? scaled_wm_q : third_wm_q),
            .vector_data(copy ? scaled_wd_q : third_wd_q),
            .stream_enable(stream_write_enable && (stream_write_both || copy || lane_mode == 3'd4 || stream_write_third)),
            .stream_address(stream_write_address), .stream_mask(stream_write_mask), .stream_data(stream_write_data),
            .word_enable(fw_valid[0]), .word_address(fw_addr[0]), .word_data(fw_data[0]),
            .dma_enable(local_write && lane_mode != 3'd1 && lane_mode != 3'd2), .dma_address(dma_local), .dma_data(local_write_data),
            .bank_enable(third_we), .bank_address(third_wa), .bank_data(third_wd));
        (* keep = "true" *) reg units;
        always @(posedge clk) units <= state == TRANSFORMER_WAIT || state == SEQ_ATTEND_WAIT;
        wire [16*RPORTS-1:0] third_raddr;
        assign third_raddr[0 +: 16*VECTOR_LANES] = units ? third_a : shared_raddr;
        assign third_raddr[16*VECTOR_LANES +: 16*VECTOR_LANES] = third_b;
        assign third_raddr[16*2*VECTOR_LANES +: 16*VECTOR_LANES] = third_c;
        // Side B's 160 UltraRAMs leave half of its die's. Side C's would fill all of them, and block RAM alone (640) is
        // more than the die has: half of the ten copies in each.
        scratch_mem #(.WORDS(LOCAL_WORDS), .BANKS(SCRATCH_BANKS), .RPORTS(RPORTS),
                      .SYNC_READ(SCRATCH_SYNC), .WRITE_STAGE(1), .ULTRA(SCRATCH_ULTRA),
                      .SHARE(SCRATCH_SHARE), .COPIES(READ_LANES), .PIPE(SCRATCH_PIPE), .BLOCK_COPIES(READ_LANES > 4 ? 5 : 0)) scratch_ram (
            .clk(clk), .write_enable(third_we), .write_address(third_wa), .write_data(third_wd),
            .read_address(third_raddr), .read_data(third_rdata));
    end else begin : two_scratches
        assign third_rdata = '0;
    end endgenerate

    generate if (LEGACY_OPS != 0) begin : legacy_mirror
        integer mb;
        always @(posedge clk)
            for (mb = 0; mb < SCRATCH_BANKS; mb = mb + 1)
                if (bank_we[mb])
                    mirror[bank_waddr[16*mb +: 16]] <= bank_wdata[32*mb +: 32];
    end endgenerate

    task finish_command;
        input failed;
        begin
            foreground_valid <= 1;
            foreground_error <= failed;
            if (failed)
                halted <= 1;
            state <= IDLE;
        end
    endtask

    // Evaluation stage of the registered decode (see `cmd`). Refreshed every
    // cycle; `decoded` says when it belongs to the waiting command.
    always @(posedge clk) begin
        config_ok_q <= config_legal && requested_columns != 0 && requested_mode <= 1 &&
                       requested_tile == 0 && cmd[127:48] == 0;
        requested_lanes_q <= requested_lanes;
        requested_columns_q <= requested_columns;
        dma_ok_q <= dma_legal;
        dma_end_q <= dma_end;
        gather_shape_q <= gather_shape && (opcode != HEAD_GATHER || WIDE_PORTS == 0) && (opcode != HEAD_GATHER ||
            (external_address % STREAM_BYTES == 0 && word_count % (STREAM_BYTES/4) == 0));
        stream_ok_q <= stream_legal;
        stream_beats_q <= stream_beats_r;
        snapshot_ok_q <= snapshot_legal;
        gemv_ok_q <= gemv_legal;
        stride_q <= stride;
        argmax_ok_q <= argmax_legal;
        requant_ok_q <= requant_legal;
        transform_ok_q <= transform_legal;
        seq_cfg_ok_q <= seq_cfg_legal && cmd[127:96] == 0;
        seq_append_ok_q <= seq_append_legal;
        seq_attend_ok_q <= seq_attend_legal;
        seq_count_q <= seq_positions_r[15:0];
        seq_hint_ok_q <= seq_hint_legal;
        slot_transfer_q <= slot_transfer_ok;
        slot_control_q <= slot_control_ok;
        page_ok_q <= page_legal;
    end

    integer result_column, snapshot_index, vector_write;
    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            halted <= 0;
            lane_mode <= 0;
            arg_top <= 0;
            top_writing <= 0;
            slot_cursor <= 0;
            active_lanes <= LANES;
            active_columns <= 8'd1;
            foreground_valid <= 0;
            foreground_error <= 0;
            foreground_tag <= 0;
            seq_warming <= 0;
            prefetch_pending <= 0;
            prefetch_valid <= 0;
            prefetch_error <= 0;
            prefetch_tag <= 0;
            prefetch_start <= 0;
            prefetch_end <= 0;
            activation_base <= 0;
            weight_base <= 0;
            output_base <= 0;
            rows <= 0;
            columns <= 0;
            row <= 0;
            column <= 0;
            weight_stride <= 0;
            matrix_weight_base <= 0;
            activations_remaining <= 0;
            tile_offset <= 0;
            tile_slot <= 0;
            for (integer slot = 0; slot < 4; slot = slot + 1) begin
                best_value[slot] <= 0;
                best_index[slot] <= 0;
                next_offset[slot] <= 0;
            end
            requant_multiplier <= 0;
            requant_shift <= 0;
            packed_word <= 0;
            stream_engine_finished <= 0;
            stream_reader_finished <= 0;
            stream_failed <= 0;
            snapshot_words <= 0;
            last_config_word <= 0;
            snapshot_base <= 0;
            snapshot_word <= 0;
            fw_valid <= {FW{1'b0}};
            gather_table <= 0;
            gather_local <= 0;
            gather_words <= 0;
            gather_bound <= 0;
            gather_shape_ok <= 0;
            gather_head <= 0;
            seq_attending <= 0;
            seq_engine_finished <= 0;
            seq_unit_finished <= 0;
            seq_failed <= 0;
        end else begin
            if (foreground_valid && finished_ready)
                foreground_valid <= 0;
            if (prefetch_visible && finished_ready)
                prefetch_valid <= 0;
            if (seq_warming && seq_done) begin
                seq_warming <= 0;
                prefetch_pending <= 0;
                prefetch_valid <= 1;
                prefetch_error <= seq_error;
                if (seq_error) halted <= 1;
            end else if (prefetch_pending && dma_done) begin
                prefetch_pending <= 0;
                prefetch_valid <= 1;
                prefetch_error <= dma_error;
                if (dma_error)
                    halted <= 1;
            end
            // FSM writes are staged for one cycle and enter the scratch write bus.
            fw_valid <= {FW{1'b0}};
            case (state)
                IDLE: if (dispatch) begin
                    foreground_tag <= cmd[15:8];
                    case (opcode)
                        CONFIG_UPDATE: begin
                            if (config_ok_q) begin
                                last_config_word <= external_address;
                                active_lanes <= requested_lanes_q;
                                active_columns <= requested_columns_q;
                                finish_command(1'b0);
                            end else
                                finish_command(1'b1);
                        end
                        DMA_LOAD, DMA_STORE: begin
                            if (dma_ok_q)
                                state <= DMA_WAIT;
                            else
                                finish_command(1'b1);
                        end
                        DMA_GATHER, HEAD_GATHER: begin
                            gather_head <= opcode == HEAD_GATHER;
                            gather_table <= external_address;
                            gather_local <= local_base;
                            gather_words <= word_count;
                            gather_bound <= gather_limit;
                            gather_shape_ok <= gather_shape_q;
                            state <= GATHER_INDEX;
                        end
                        STREAM_GEMV, STREAM_GEMV_Q16: begin
                            if (stream_ok_q) begin
                                stream_engine_finished <= 0;
                                stream_reader_finished <= 0;
                                stream_failed <= 0;
                                state <= STREAM_WAIT;
                            end else
                                finish_command(1'b1);
                        end
                        COUNTER_SNAPSHOT: begin
                            if (snapshot_ok_q) begin
                                if (lane_page) begin
                                    for (snapshot_index = 0; snapshot_index < HBM_LANES;
                                         snapshot_index = snapshot_index + 1)
                                        snapshot[snapshot_index] <= lane_busy_cycles[snapshot_index];
                                    snapshot[HBM_LANES] <= lane_critical_wait_cycles;
                                    snapshot[HBM_LANES+1] <= {32'd0, last_config_word};
                                    snapshot_words <= 2 * LANE_COUNTERS;
                                end else begin
                                    for (snapshot_index = 0; snapshot_index < COUNTERS;
                                         snapshot_index = snapshot_index + 1)
                                        snapshot[snapshot_index] <= counter[snapshot_index];
                                    snapshot_words <= 2 * COUNTERS;
                                end
                                snapshot_base <= local_base;
                                snapshot_word <= 0;
                                state <= COUNTER_WRITE;
                            end else
                                finish_command(1'b1);
                        end
                        SEQ_PREFETCH: begin
                            if (seq_hint_ok_q) begin
                                seq_warming <= 1;
                                prefetch_pending <= 1;
                                prefetch_tag <= cmd[15:8];
                                prefetch_start <= 0;
                                prefetch_end <= 0;
                            end else finish_command(1'b1);
                        end
                        PREFETCH: begin
                            if (dma_ok_q) begin
                                prefetch_pending <= 1;
                                prefetch_tag <= cmd[15:8];
                                prefetch_start <= {1'b0, local_base};
                                prefetch_end <= dma_end_q;
                            end else
                                finish_command(1'b1);
                        end
                        GEMV, GEMM: begin
                            if (gemv_ok_q) begin
                                activation_base <= gemv_a;
                                weight_base <= gemv_w;
                                matrix_weight_base <= gemv_w;
                                activations_remaining <= matrix_batch;
                                output_base <= gemv_y;
                                rows <= gemv_rows;
                                columns <= gemv_columns;
                                weight_stride <= stride_q;
                                row <= 0;
                                column <= 0;
                                state <= DOT_START;
                            end else
                                finish_command(1'b1);
                        end
                        VECTOR_OP: begin
                            if (argmax_ok_q || requant_ok_q) begin
                                activation_base <= vector_input;
                                output_base <= vector_output;
                                rows <= vector_count;
                                row <= 0;
                                if (argmax_ok_q) begin
                                    tile_offset <= arg_offset;
                                    tile_slot <= arg_slot;
                                    arg_issued <= 0;
                                    arg_top <= argmax_two;
                                    state <= VECTOR_ARGMAX;
                                end else begin
                                    requant_multiplier <= cmd[102:72];
                                    requant_shift <= cmd[108:103];
                                    packed_word <= 0;
                                    state <= VECTOR_REQUANTIZE;
                                end
                            end else if (transform_ok_q)
                                state <= TRANSFORMER_WAIT;
                            else
                                finish_command(1'b1);
                        end
                        ATTENTION, CACHE_READ, CACHE_WRITE: begin
                            if (transform_ok_q)
                                state <= TRANSFORMER_WAIT;
                            else
                                finish_command(1'b1);
                        end
                        SEQ_READ, SEQ_WRITE: begin
                            if (slot_transfer_q) begin
                                slot_cursor <= slot_base;
                                state <= opcode == SEQ_READ ? SLOT_READ : SLOT_WRITE;
                            end else finish_command(1'b1);
                        end
                        SEQ_COMMIT, SEQ_ROLLBACK: begin
                            if (tail_op && page_ok_q) state<=SEQ_WAIT;
                            else finish_command(!slot_control_q);
                        end
                        SEQ_SEED, SEQ_OPEN, SEQ_CLOSE, SEQ_COPY, SEQ_SPILL, SEQ_RESTORE: begin
                            if (page_ok_q) state<=SEQ_WAIT;
                            else finish_command(1'b1);
                        end
                        SEQ_CFG: finish_command(!seq_cfg_ok_q);
                        SEQ_APPEND: begin
                            if (seq_append_ok_q)
                                state <= SEQ_WAIT;
                            else
                                finish_command(1'b1);
                        end
                        SEQ_ATTEND: begin
                            if (seq_attend_ok_q) begin
                                seq_attending <= 1;
                                seq_engine_finished <= 0;
                                seq_unit_finished <= 0;
                                seq_failed <= 0;
                                state <= SEQ_ATTEND_WAIT;
                            end else
                                finish_command(1'b1);
                        end
                        SYNC: finish_command(cmd[127:16] != 0);
                        LANE_MODE: begin
                            if (SIDES > 1 && cmd[127:19] == 0 && cmd[18:16] < (SIDES > 2 ? 3'd7 : 3'd4)) begin
                                lane_mode <= cmd[18:16];
                                finish_command(1'b0);
                            end else
                                finish_command(1'b1);
                        end
                        default: finish_command(1'b1);
                    endcase
                end
                GATHER_INDEX: if (gather_wait == 2'(SCRATCH_PIPE)) state <= GATHER_ADDRESS;
                GATHER_ADDRESS: if (gather_second) state <= GATHER_ISSUE;
                GATHER_ISSUE: begin
                    if (gather_legal)
                        state <= DMA_WAIT;
                    else
                        finish_command(1'b1);
                end
                DMA_WAIT: if (dma_done)
                    finish_command(dma_error);
                DOT_START: state <= DOT_TILE;
                DOT_TILE: if (tile_accept) begin
                    if (tile_last)
                        state <= DOT_WAIT;
                    else
                        column <= next_column[15:0];
                end
                DOT_WAIT: if (group_done) begin
                    if (group_overflow)
                        finish_command(1'b1);
                    else begin
                        for (result_column = 0; result_column < MATRIX_COLUMNS;
                             result_column = result_column + 1)
                            if (enabled[result_column]) begin
                                fw_valid[result_column] <= 1'b1;
                                fw_addr[result_column] <= output_base + row + result_column;
                                fw_data[result_column] <= dot_result[result_column];
                            end
                        if (last_row_group) begin
                            if (activations_remaining == 1)
                                finish_command(1'b0);
                            else begin
                                activations_remaining <= activations_remaining - 1'b1;
                                activation_base <= activation_base + weight_stride;
                                output_base <= output_base + rows;
                                weight_base <= matrix_weight_base;
                                row <= 0;
                                column <= 0;
                                state <= DOT_START;
                            end
                        end else begin
                            row <= next_row[15:0];
                            column <= 0;
                            weight_base <= weight_base + active_columns * weight_stride;
                            state <= DOT_START;
                        end
                    end
                end
                VECTOR_ARGMAX: begin
                    if ({1'b0, row} + 17'(READ_LANES) >= {1'b0, rows}) arg_issued <= 1;
                    else row <= row + 16'(READ_LANES);
                    if (top_done) begin
                        top_writing <= 1;
                        top_word <= 0;
                    end
                    if (top_writing) begin
                        fw_valid[0] <= 1'b1;
                        fw_addr[0] <= output_base + 16'(top_word);
                        fw_data[0] <= top_results[top_word];
                        top_word <= top_word + 1'b1;
                        if (top_word == 4'd8) begin
                            top_writing <= 0;
                            finish_command(1'b0);
                        end
                    end
                    if (arg_done && !arg_top) begin
                        best_value[tile_slot] <= run_value;
                        best_index[tile_slot] <= run_index;
                        fw_valid[0] <= 1'b1;
                        fw_addr[0] <= output_base;
                        fw_data[0] <= run_index;
                        next_offset[tile_slot] <= tile_offset + {16'b0, rows};
                        finish_command(1'b0);
                    end
                end
                VECTOR_REQUANTIZE: begin
                    if (row[1:0] == 2'd3 || row + 1'b1 == rows) begin
                        fw_valid[0] <= 1'b1;
                        fw_addr[0] <= output_base + (row >> 2);
                        fw_data[0] <= packed_next;
                        packed_word <= 0;
                    end else
                        packed_word <= packed_next;
                    if (row + 1'b1 == rows)
                        finish_command(1'b0);
                    else
                        row <= row + 1'b1;
                end
                TRANSFORMER_WAIT: if (transform_done) finish_command(transform_error);
                SLOT_READ, SLOT_WRITE: begin
                    if ((state == SLOT_READ && seq_att_valid) ||
                        (state == SLOT_WRITE && slot_age == SLOT_AGE && slot_ready)) slot_cursor <= slot_next;
                    if (seq_done) finish_command(seq_error);
                end
                SEQ_WAIT: if (seq_done) finish_command(seq_error);
                // The attention unit and the engine finish independently. A
                // failure in either ends the command (an engine failure aborts
                // the unit); the device then stays halted until reset.
                SEQ_ATTEND_WAIT: begin
                    if (seq_done) begin
                        seq_engine_finished <= 1;
                        seq_failed <= seq_failed || seq_error;
                    end
                    if (scaled_done)
                        seq_unit_finished <= 1;
                    if (scaled_done && scaled_error) begin
                        seq_attending <= 0;
                        finish_command(1'b1);
                    end else if ((seq_engine_finished || seq_done) && (seq_unit_finished || scaled_done)) begin
                        seq_attending <= 0;
                        finish_command(seq_failed || (seq_done && seq_error));
                    end
                end
                STREAM_WAIT: begin
                    if (stream_engine_done)
                        stream_engine_finished <= 1;
                    if (stream_reader_done) begin
                        stream_reader_finished <= 1;
                        stream_failed <= stream_reader_error;
                    end
                    // A bus error or invalid scaled metadata fails the command; the
                    // device then stays halted until reset, as for any failure.
                    if (stream_abort || (stream_engine_done && stream_engine_error))
                        finish_command(1'b1);
                    else if ((stream_engine_finished || stream_engine_done) &&
                             (stream_reader_finished || stream_reader_done))
                        finish_command(stream_failed);
                end
                COUNTER_WRITE: begin
                    fw_valid[0] <= 1'b1;
                    fw_addr[0] <= snapshot_base + snapshot_word;
                    fw_data[0] <= snapshot_word[0] ?
                        snapshot[snapshot_word >> 1][63:32] : snapshot[snapshot_word >> 1][31:0];
                    if (snapshot_word + 1'b1 == snapshot_words)
                        finish_command(1'b0);
                    else
                        snapshot_word <= snapshot_word + 1'b1;
                end
                default: finish_command(1'b1);
            endcase
        end
    end
endmodule
