`timescale 1ns/1ps
module v2_axi_top_tb #(
    parameter integer STREAM_BYTES = 32,
    parameter integer SCORE_WORDS = 4096,
    parameter integer SCRATCH_WORDS = 256,
    parameter integer HEAD_DIM = 4,
    parameter integer AXI_WORDS = 8192,
    parameter integer PROGRAM_WORDS = 2048,
    parameter integer CHECK_WORDS = 4096,
    parameter integer WATCHDOG_NS = 2000000,
    parameter integer VECTOR_LANES = 4,
    parameter integer LEGACY_OPS = 1,
    parameter integer SCRATCH_ULTRA = 0,
    parameter integer HBM_LANES = 1,
    parameter integer LANE_STRIPE = 4096,
    parameter integer LANE_MAX_BURST = 128,
    parameter integer MAP_BITS = 34,
    parameter integer LANE_LOCAL_ADDRESSING = 0
);
    reg clk = 0;
    always #5 clk = !clk;
    reg reset = 1;
    reg command_valid = 0;
    reg [127:0] command = 0;
    wire command_ready, completion_valid, completion_error;
    wire [7:0] completion_tag;
    reg completion_ready = 0;
    wire [31:0] m_axi_araddr;
    wire [7:0] m_axi_arlen;
    wire [2:0] m_axi_arsize;
    wire [1:0] m_axi_arburst;
    wire m_axi_arvalid;
    wire m_axi_arready;
    wire [31:0] m_axi_rdata;
    wire [1:0] m_axi_rresp;
    wire m_axi_rlast;
    wire m_axi_rvalid;
    wire m_axi_rready;
    wire [31:0] m_axi_awaddr;
    wire [7:0] m_axi_awlen;
    wire [2:0] m_axi_awsize;
    wire [1:0] m_axi_awburst;
    wire m_axi_awvalid;
    wire m_axi_awready;
    wire [31:0] m_axi_wdata;
    wire [3:0] m_axi_wstrb;
    wire m_axi_wlast;
    wire m_axi_wvalid;
    wire m_axi_wready;
    wire [1:0] m_axi_bresp;
    wire m_axi_bvalid;
    wire m_axi_bready;
    localparam integer STREAM_WORDS = STREAM_BYTES / 4;
    localparam integer L = HBM_LANES;
    localparam integer LA = MAP_BITS;
    wire [L*LA-1:0] hbm_araddr, hbm_awaddr;
    wire [L*8-1:0] hbm_arlen, hbm_awlen;
    wire [L*3-1:0] hbm_arsize, hbm_awsize;
    wire [L*2-1:0] hbm_arburst, hbm_awburst;
    wire [L-1:0] hbm_arvalid, hbm_rready, hbm_awvalid, hbm_wlast, hbm_wvalid, hbm_bready;
    wire [L-1:0] hbm_arready, hbm_rlast, hbm_rvalid, hbm_awready, hbm_wready, hbm_bvalid;
    wire [L*8*STREAM_BYTES-1:0] hbm_rdata;
    wire [L*8*STREAM_BYTES-1:0] hbm_wdata;
    wire [L*STREAM_BYTES-1:0] hbm_wstrb;
    wire [L*2-1:0] hbm_rresp, hbm_bresp;
    // The lane model updates its state with blocking assignments at the clock
    // edge. Its outputs reach the design 1 ns later, so a register that samples
    // them directly cannot race with that update.
    reg [L-1:0] model_arready, model_rlast, model_rvalid, model_awready, model_wready, model_bvalid;
    reg [L*8*STREAM_BYTES-1:0] model_rdata;
    reg [L*2-1:0] model_rresp, model_bresp;
    assign #1 hbm_arready = model_arready;
    assign #1 hbm_rlast = model_rlast;
    assign #1 hbm_rvalid = model_rvalid;
    assign #1 hbm_awready = model_awready;
    assign #1 hbm_wready = model_wready;
    assign #1 hbm_bvalid = model_bvalid;
    assign #1 hbm_rdata = model_rdata;
    assign #1 hbm_rresp = model_rresp;
    assign #1 hbm_bresp = model_bresp;
`ifdef RING_TEST
    `include "sim/ring_driver.svh"
`endif
    // This bench covers the lane-fed weight engine; f2_core_tb covers the wide one.
    wire [28:0] wide_araddr;
    wire [3:0] wide_arlen;
    wire wide_arvalid;
    wire wide_arready = 1'b0, wide_rerror = 1'b0, wide_rlast = 1'b0, wide_rvalid = 1'b0;
    wire [255:0] wide_rdata = '0;
    v2_axi_top #(.ADDR_BITS(LA), .SCORE_WORDS(SCORE_WORDS), .LANES(16), .MATRIX_COLUMNS(8), .LOCAL_WORDS(SCRATCH_WORDS), .HEAD_DIM(HEAD_DIM),
                 .STREAM_BYTES(STREAM_BYTES), .STREAM_TOKENS(4), .STREAM_MAX_COLUMNS(4096),
                 .STREAM_OUTSTANDING(4), .VECTOR_LANES(VECTOR_LANES), .LEGACY_OPS(LEGACY_OPS), .SCRATCH_ULTRA(SCRATCH_ULTRA),
                 .HBM_LANES(HBM_LANES), .LANE_STRIPE(LANE_STRIPE), .LANE_MAX_BURST(LANE_MAX_BURST),
                 .LANE_LOCAL_ADDRESSING(LANE_LOCAL_ADDRESSING)) dut (
`ifdef RING_TEST
                 .command(ring_word), .command_valid(ring_valid), .completion_ready(ring_ack),
`endif
                 .*);

    reg [127:0] program_words [0:40];
    // The simulator limits a single unpacked array to 2^28 words. Split
    // larger decoder fixtures without changing the DUT address space.
    localparam integer BANK_WORDS = AXI_WORDS > 268435456 ? 268435456 : AXI_WORDS;
    localparam integer HIGH_WORDS = AXI_WORDS > BANK_WORDS ? AXI_WORDS - BANK_WORDS : 1;
    reg [31:0] memory [0:BANK_WORDS-1];
    reg [31:0] high_memory [0:HIGH_WORDS-1];
    function automatic [31:0] read_word(input integer index);
        read_word = index >= BANK_WORDS ? high_memory[index - BANK_WORDS] : memory[index];
    endfunction
    reg [127:0] decoder_program [0:PROGRAM_WORDS-1];
    reg [63:0] decoder_checks [0:CHECK_WORDS-1];
    reg [31:0] decoder_sizes [0:3];
    string decoder_path;
    string result_path;
    reg [31:0] decoder_seed = 32'h581fcd29;
    integer stall_mode = 1;
    reg replay_epochs = 0;
    reg [31:0] epoch_seed;
    reg [7:0] epoch_clock = 0;
    reg [31:0] entropy = 32'h100c080b;
    wire congested = epoch_clock[5] ^ epoch_seed[9];
    wire pressure_gate = stall_mode == 1 || (stall_mode == 3 && !congested);
    wire read_address_eligible = stall_mode == 0 || (entropy[0] && (pressure_gate || entropy[5]));
    wire read_data_eligible = stall_mode == 0 || (entropy[1] && (pressure_gate || (entropy[6] && (stall_mode != 3 || entropy[7]))));
    reg [31:0] read_address, write_address;
    reg [8:0] read_left = 0, write_left = 0;
    reg pending_write_response = 0;
    reg read_fault = 0, write_fault = 0, snapshot_write_fault = 0;
    integer read_bursts = 0, write_bursts = 0;
    integer read_beats = 0, write_beats = 0, cycle = 0, start_cycle;
    integer i;
    integer three_lane_cycles, one_lane_cycles;
    integer columns, r, w, gemv_start, gemv_cycles, previous_cycles;
    reg [7:0] weight;
    integer overlap_beats = 0, conflict_wait = 0, serial_cycles, parallel_cycles;
    integer overlap_start, conflict_start;
    reg window_active = 0;
    reg [4095:0] fixture;
    reg [31:0] overlap_seed = 32'h2847be65;

    assign m_axi_arready = read_left == 0 && read_address_eligible;
    assign m_axi_rvalid = read_left != 0 && read_data_eligible;
    assign m_axi_rdata = read_word(read_address >> 2);
    assign m_axi_rlast = read_left == 1;
    assign m_axi_rresp = read_fault ? 2'b10 : 2'b00;
    // Accept AW only with WVALID to exercise independent channel generation.
    assign m_axi_awready = write_left == 0 && !pending_write_response &&
                           m_axi_wvalid && (stall_mode == 0 || entropy[2]);
    assign m_axi_wready = write_left != 0 && (stall_mode == 0 || entropy[3]);
    assign m_axi_bvalid = pending_write_response && (stall_mode == 0 || entropy[4]);
    assign m_axi_bresp = write_fault ? 2'b10 : 2'b00;

    // HBM lanes: each lane queues up to W_QUEUE read bursts with a lane-specific
    // request-to-data latency and independent LFSR stalls, accepts single- or
    // multi-beat writes with per-word strobes, checks burst legality and that
    // every burst lies in a chunk owned by its lane, and maps local addresses
    // back to the shared memory. w_beats / s_beats count every lane's read beats,
    // s_write_beats every write beat. A fault index makes exactly that read beat
    // SLVERR: beats taken in the same cycle count in lane order, so an index cannot
    // be stepped over when several lanes deliver at once.
    localparam integer W_QUEUE = 8;
    localparam integer STRIPE_BITS = $clog2(LANE_STRIPE);
    integer w_latency = 12;
    // +lane_rate=N: each lane returns at most one read beat every N cycles
    // (a pseudo-channel slower than the compute-side stream).
    integer lane_rate = 1;
    initial void'($value$plusargs("lane_rate=%d", lane_rate));
    integer w_beats = 0, w_bursts = 0, w_max_outstanding = 0, w_fault_beat = -1;
    integer s_write_beats = 0, s_fault_beat = -1;
    wire [31:0] s_beats = w_beats;
    integer warm_concurrent = 0, warm_issued = 0, replayed_beats = 0;
    always @(posedge clk) begin
        if (reset) begin
            warm_concurrent <= 0;
            warm_issued <= 0;
            replayed_beats <= 0;
        end else begin
            if (dut.seq_warming && dut.stream_engine_busy) warm_concurrent <= warm_concurrent + 1;
            if (dut.sequence_state.gear_accept && dut.sequence_state.replay != 0)
                replayed_beats <= replayed_beats + 1;
            if (command_valid && command_ready && command[7:0] == 24) warm_issued <= warm_issued + 1;
        end
    end
    reg [31:0] lane_entropy [0:L-1];
    reg [31:0] q_address [0:L-1][0:W_QUEUE-1];
    integer q_beats [0:L-1][0:W_QUEUE-1];
    integer q_ready [0:L-1][0:W_QUEUE-1];
    integer q_head [0:L-1], q_tail [0:L-1], q_count [0:L-1];
    reg [31:0] r_address [0:L-1];
    integer r_left [0:L-1];
    reg aw_held [0:L-1];
    reg b_pending [0:L-1];
    reg [31:0] aw_address [0:L-1];
    integer aw_left [0:L-1];
    integer w_count = 0, w_left = 0;       // totals over lanes, for quiet checks

    function automatic [31:0] lane_global(input integer lane_id, input [LA-1:0] a);
        reg [63:0] address;
        begin
            address=64'(a);
            if (LANE_LOCAL_ADDRESSING != 0 && L > 1)
                address=(((address >> STRIPE_BITS)*L+lane_id)<<STRIPE_BITS) |
                        (address & (LANE_STRIPE-1));
            // In migration tests reserve the upper half of a 1 MiB model
            // for a DDR window at 64 GiB. Reject truncated or aliased maps.
            if (LA==37 && address>=(64'd64<<30) && address<(64'd64<<30)+524288)
                lane_global=32'(address-(64'd64<<30))+524288;
            else if (address>=(LA==37 ? 524288 : 4*AXI_WORDS))
                lane_global=32'hffffffff;
            else lane_global=address[31:0];
        end
    endfunction

    integer ml, mw;
    always_comb begin
        for (ml = 0; ml < L; ml = ml + 1) begin
            model_arready[ml] = q_count[ml] < W_QUEUE && (stall_mode == 0 || lane_entropy[ml][0]);
            model_rvalid[ml] = r_left[ml] != 0 && cycle % lane_rate == 0 &&
                             !(stall_mode != 0 && !lane_entropy[ml][3] && (stall_mode != 3 || congested));
            model_rlast[ml] = r_left[ml] == 1;
            for (mw = 0; mw < STREAM_WORDS; mw = mw + 1)
                model_rdata[ml*8*STREAM_BYTES + 32*mw +: 32] = read_word((r_address[ml] >> 2) + mw);
            model_awready[ml] = !aw_held[ml] && !b_pending[ml] && (stall_mode == 0 || lane_entropy[ml][5]);
            model_wready[ml] = aw_held[ml] && aw_left[ml] != 0 && (stall_mode == 0 || lane_entropy[ml][6]);
            model_bvalid[ml] = b_pending[ml] && (stall_mode == 0 || lane_entropy[ml][7]);
            model_bresp[2*ml +: 2] = snapshot_write_fault ? 2'b10 : 2'b00;
        end
    end

    integer fl, fault_ordinal;
    always_comb begin
        fault_ordinal = w_beats;
        for (fl = 0; fl < L; fl = fl + 1) begin
            model_rresp[2*fl +: 2] = fault_ordinal == w_fault_beat || fault_ordinal == s_fault_beat ? 2'b10 : 2'b00;
            if (hbm_rvalid[fl] && hbm_rready[fl]) fault_ordinal = fault_ordinal + 1;
        end
    end

    reg [31:0] g_addr;
    integer lane_beats_now, outstanding_now;
    always @(posedge clk) begin
        lane_beats_now = 0;
        for (ml = 0; ml < L; ml = ml + 1) begin
            if (reset) begin
                q_head[ml] = 0; q_tail[ml] = 0; q_count[ml] = 0; r_left[ml] = 0;
                aw_held[ml] = 0; b_pending[ml] = 0; aw_left[ml] = 0;
                lane_entropy[ml] = 32'h6d2b79f5 ^ (32'h9e3779b9 * (ml + 1));
            end else begin
                lane_entropy[ml] = {lane_entropy[ml][30:0], lane_entropy[ml][31] ^ lane_entropy[ml][21] ^
                                    lane_entropy[ml][1] ^ lane_entropy[ml][0]};
                if (hbm_arvalid[ml] && hbm_arready[ml]) begin
                    g_addr = lane_global(ml, hbm_araddr[ml*LA +: LA]);
                    if (hbm_arsize[3*ml +: 3] != $clog2(STREAM_BYTES) || hbm_arburst[2*ml +: 2] != 1 ||
                        g_addr % STREAM_BYTES != 0 || g_addr >= 4 * AXI_WORDS ||
                        hbm_arlen[8*ml +: 8] + 1 > LANE_MAX_BURST ||
                        (g_addr & 4095) + STREAM_BYTES * (hbm_arlen[8*ml +: 8] + 1) > 4096 ||
                        ((g_addr >> STRIPE_BITS) % L) != ml ||
                        (g_addr >> STRIPE_BITS) != ((g_addr + STREAM_BYTES * hbm_arlen[8*ml +: 8]) >> STRIPE_BITS))
                        $fatal(1, "invalid lane %0d read burst at %h", ml, g_addr);
                    q_address[ml][q_tail[ml]] = g_addr;
                    q_beats[ml][q_tail[ml]] = hbm_arlen[8*ml +: 8] + 1;
                    q_ready[ml][q_tail[ml]] = cycle + w_latency + 3 * ml;
                    q_tail[ml] = (q_tail[ml] + 1) % W_QUEUE;
                    q_count[ml] = q_count[ml] + 1;
                    w_bursts = w_bursts + 1;
                end
                if (hbm_rvalid[ml] && hbm_rready[ml]) begin
                    lane_beats_now = lane_beats_now + 1;
                    r_left[ml] = r_left[ml] - 1;
                    r_address[ml] = r_address[ml] + STREAM_BYTES;
                end
                if (r_left[ml] == 0 && q_count[ml] != 0 && cycle >= q_ready[ml][q_head[ml]]) begin
                    r_address[ml] = q_address[ml][q_head[ml]];
                    r_left[ml] = q_beats[ml][q_head[ml]];
                    q_head[ml] = (q_head[ml] + 1) % W_QUEUE;
                    q_count[ml] = q_count[ml] - 1;
                end
                if (hbm_awvalid[ml] && hbm_awready[ml]) begin
                    g_addr = lane_global(ml, hbm_awaddr[ml*LA +: LA]);
                    if (hbm_awsize[3*ml +: 3] != $clog2(STREAM_BYTES) || hbm_awburst[2*ml +: 2] != 1 ||
                        g_addr % STREAM_BYTES != 0 || g_addr >= 4 * AXI_WORDS ||
                        ((g_addr >> STRIPE_BITS) % L) != ml ||
                        (g_addr & 4095) + STREAM_BYTES * (hbm_awlen[8*ml +: 8] + 1) > 4096)
                        $fatal(1, "invalid lane %0d write burst at %h", ml, g_addr);
                    aw_held[ml] = 1;
                    aw_address[ml] = g_addr;
                    aw_left[ml] = hbm_awlen[8*ml +: 8] + 1;
                end
                if (hbm_wvalid[ml] && hbm_wready[ml]) begin
                    if (hbm_wlast[ml] != (aw_left[ml] == 1))
                        $fatal(1, "invalid lane %0d WLAST", ml);
                    for (mw = 0; mw < STREAM_WORDS; mw = mw + 1)
                        if (hbm_wstrb[ml*STREAM_BYTES + 4*mw +: 4] == 4'hf)
                            if ((aw_address[ml] >> 2) + mw >= BANK_WORDS)
                                high_memory[(aw_address[ml] >> 2) + mw - BANK_WORDS] <= hbm_wdata[ml*8*STREAM_BYTES + 32*mw +: 32];
                            else
                                memory[(aw_address[ml] >> 2) + mw] <= hbm_wdata[ml*8*STREAM_BYTES + 32*mw +: 32];
                        else if (hbm_wstrb[ml*STREAM_BYTES + 4*mw +: 4] != 4'h0)
                            $fatal(1, "partial-word lane write strobe");
                    s_write_beats = s_write_beats + 1;
                    aw_address[ml] = aw_address[ml] + STREAM_BYTES;
                    aw_left[ml] = aw_left[ml] - 1;
                    if (hbm_wlast[ml]) begin
                        aw_held[ml] = 0;
                        b_pending[ml] = 1;
                    end
                end
                if (hbm_bvalid[ml] && hbm_bready[ml])
                    b_pending[ml] = 0;
            end
        end
        w_beats = w_beats + lane_beats_now;
        w_count = 0;
        w_left = 0;
        outstanding_now = 0;
        for (ml = 0; ml < L; ml = ml + 1) begin
            w_count = w_count + q_count[ml];
            w_left = w_left + r_left[ml];
            outstanding_now = outstanding_now + q_count[ml] + (r_left[ml] != 0);
        end
        if (outstanding_now > w_max_outstanding)
            w_max_outstanding = outstanding_now;
    end

    always @(posedge clk) begin
        cycle <= cycle + 1;
        epoch_clock <= epoch_clock + 1'b1;
        if (window_active && dut.local_write && dut.state == 3 && dut.tile_accept)
            overlap_beats <= overlap_beats + 1;
        if (window_active && command_valid && dut.prefetch_pending && dut.prefetch_conflicts) begin
            if (command_ready)
                $fatal(1, "a consumer accepted incomplete prefetched data");
            conflict_wait <= conflict_wait + 1;
        end
        entropy <= {entropy[30:0], entropy[31] ^ entropy[21] ^ entropy[1] ^ entropy[0]};
        if (m_axi_arvalid && m_axi_arready) begin
            if (m_axi_arsize != 2 || m_axi_arburst != 1 ||
                (m_axi_araddr & 4095) + 4 * (int'(m_axi_arlen) + 1) > 4096)
                $fatal(1, "invalid read burst");
            read_bursts <= read_bursts + 1;
            read_address <= m_axi_araddr;
            read_left <= {1'b0, m_axi_arlen} + 1'b1;
        end
        if (m_axi_rvalid && m_axi_rready) begin
            read_beats <= read_beats + 1;
            read_left <= read_left - 1'b1;
            read_address <= read_address + 4;
        end
        if (m_axi_awvalid && m_axi_awready) begin
            if (m_axi_awsize != 2 || m_axi_awburst != 1 ||
                (m_axi_awaddr & 4095) + 4 * (int'(m_axi_awlen) + 1) > 4096)
                $fatal(1, "invalid write burst");
            write_bursts <= write_bursts + 1;
            write_address <= m_axi_awaddr;
            write_left <= {1'b0, m_axi_awlen} + 1'b1;
        end
        if (m_axi_wvalid && m_axi_wready) begin
            if (m_axi_wstrb != 4'hf || m_axi_wlast != (write_left == 1))
                $fatal(1, "invalid write beat");
            write_beats <= write_beats + 1;
            if ((write_address >> 2) >= BANK_WORDS)
                high_memory[(write_address >> 2) - BANK_WORDS] <= m_axi_wdata;
            else
                memory[write_address >> 2] <= m_axi_wdata;
            write_left <= write_left - 1'b1;
            write_address <= write_address + 4;
            if (m_axi_wlast)
                pending_write_response <= 1;
        end
        if (m_axi_bvalid && m_axi_bready)
            pending_write_response <= 0;
    end

    task automatic submit_command(input [127:0] word);
        begin
            @(negedge clk);
            command = word;
            command_valid = 1;
            do @(posedge clk); while (!command_ready);
            @(negedge clk);
            command_valid = 0;
            command = 0;
        end
    endtask

    task automatic collect_completion(input [127:0] word, input expected_error);
        begin
            while (!completion_valid) @(negedge clk);
            repeat (3) begin
                if (!completion_valid || completion_tag != word[15:8] ||
                    completion_error != expected_error || command_ready)
                    $fatal(1, "invalid completion for opcode %0d tag %0d", word[7:0], word[15:8]);
                @(negedge clk);
            end
            completion_ready = 1;
            @(negedge clk);
            completion_ready = 0;
        end
    endtask

    task automatic run_command(input [127:0] word, input expected_error);
        begin
            submit_command(word);
            collect_completion(word, expected_error);
        end
    endtask

    // Icarus can return success after a failed readmemh. Reject missing
    // inputs before an unknown program length bypasses every comparison.
    task automatic require_fixture(input string suffix);
        integer handle;
        begin
            handle = $fopen({decoder_path, suffix}, "r");
            if (!handle)
                $fatal(1, "missing decoder fixture %s%s", decoder_path, suffix);
            $fclose(handle);
        end
    endtask

    task automatic run_decoder;
        reg [63:0] weight_start;
        integer num_steps, step_cycle, step_reads, step_writes, word_address, j;
        integer issued, completed, tag, step_overlap, stall_cycles, conflict_cycles;
        integer dump_fd, range_index, range_words;
        string dump_path;
        reg collect_mode;
        reg epoch_pending;
        reg [255:0] pending;
        reg [7:0] pending_opcode [0:255];
        begin
            require_fixture(".sizes");
            require_fixture(".commands");
            require_fixture(".memory");
            collect_mode=$value$plusargs("collect=%s",dump_path);
            if (collect_mode) require_fixture(".ranges");
            else require_fixture(".checks");
            $readmemh({decoder_path, ".sizes"}, decoder_sizes);
            if ((^decoder_sizes[0] === 1'bx) || (^decoder_sizes[1] === 1'bx) ||
                (^decoder_sizes[2] === 1'bx) || (^decoder_sizes[3] === 1'bx) ||
                decoder_sizes[0] == 0 || decoder_sizes[1] == 0)
                $fatal(1, "invalid decoder fixture sizes");
            if (decoder_sizes[0] > PROGRAM_WORDS || decoder_sizes[1] > AXI_WORDS ||
                decoder_sizes[2] > CHECK_WORDS || decoder_sizes[3] > SCRATCH_WORDS)
                $fatal(1, "decoder fixture exceeds testbench capacity");
            $readmemh({decoder_path, ".commands"}, decoder_program, 0, decoder_sizes[0] - 1);
            if (decoder_sizes[1] > BANK_WORDS) begin
                require_fixture(".high");
                $readmemh({decoder_path, ".memory"}, memory, 0, BANK_WORDS - 1);
                $readmemh({decoder_path, ".high"}, high_memory, 0, decoder_sizes[1] - BANK_WORDS - 1);
            end else
                $readmemh({decoder_path, ".memory"}, memory, 0, decoder_sizes[1] - 1);
            if (collect_mode) begin
                if (decoder_sizes[2]==0) $fatal(1,"no output ranges");
                $readmemh({decoder_path, ".ranges"}, decoder_checks, 0, decoder_sizes[2]-1);
            end else
                $readmemh({decoder_path, ".checks"}, decoder_checks, 0, decoder_sizes[2] - 1);
            if ($value$plusargs("decoder_seed=%h", decoder_seed) && decoder_seed == 0)
                $fatal(1, "decoder seed must be nonzero");
            replay_epochs = $test$plusargs("replay_epochs");
            if ($value$plusargs("stall_mode=%d", stall_mode) && (stall_mode < 0 || stall_mode > 3))
                $fatal(1, "invalid decoder stall mode");
            repeat (3) @(negedge clk);
            reset = 0;
            entropy = decoder_seed;
            epoch_seed = decoder_seed;
            epoch_clock = 0;
            num_steps = 0;
            step_cycle = cycle;
            weight_start = dut.counter[5];
            step_reads = read_beats;
            step_writes = write_beats;
            step_overlap = 0;
            stall_cycles = 0;
            conflict_cycles = 0;
            pending = 0;
            issued = 0;
            completed = 0;
            completion_ready = 1;
            epoch_pending = 0;
            while (completed < decoder_sizes[0]) begin
`ifdef RING_TEST
                command_valid = ring_valid;
                command = ring_word;
                if (ring_valid && ring_word !== decoder_program[issued]) $fatal(1, "ring ordering");
`else
                command_valid = issued < decoder_sizes[0];
                if (command_valid)
                    command = decoder_program[issued];
`endif
                @(posedge clk);
                if (m_axi_rvalid && m_axi_rready && dut.state == 3 && dut.tile_accept)
                    step_overlap = step_overlap + 1;
                if ((m_axi_arvalid && !m_axi_arready) || (m_axi_rready && !m_axi_rvalid) ||
                    (m_axi_awvalid && !m_axi_awready) || (m_axi_wvalid && !m_axi_wready) ||
                    (m_axi_bready && !m_axi_bvalid))
                    stall_cycles = stall_cycles + 1;
                if (command_valid && command[7:0] == 3 && dut.prefetch_pending &&
                    dut.prefetch_conflicts)
                    conflict_cycles = conflict_cycles + 1;
                if (command_valid && command_ready) begin
                    tag = int'(command[15:8]);
                    if (pending[tag])
                        $fatal(1, "duplicate outstanding tag %0d", tag);
                    pending[tag] = 1;
                    pending_opcode[tag] = command[7:0];
                    issued = issued + 1;
                end
                if (completion_valid) begin
                    tag = int'(completion_tag);
                    if (!pending[tag] || completion_error)
                        $fatal(1, "unexpected decoder completion tag %0d opcode %0d",
                               tag, pending_opcode[tag]);
                    pending[tag] = 0;
                    completed = completed + 1;
                    if (pending_opcode[tag] == 5) begin
                        if (pending != 0)
                            $fatal(1, "SYNC completed with outstanding commands");
                        $display("TOKEN step=%0d cycles=%0d read_bytes=%0d write_bytes=%0d overlap=%0d axi_stalls=%0d conflict=%0d",
                                 num_steps, cycle-step_cycle, 4*(read_beats-step_reads),
                                 4*(write_beats-step_writes), step_overlap, stall_cycles, conflict_cycles);
                        if ($test$plusargs("weight_trace"))
                            $display("WEIGHTS step=%0d beats=%0d bytes=%0d", num_steps,
                                     dut.counter[5]-weight_start, (dut.counter[5]-weight_start)*STREAM_BYTES);
                        weight_start = dut.counter[5];
                        num_steps = num_steps + 1;
                        epoch_pending = replay_epochs;
                        step_cycle = cycle;
                        step_reads = read_beats;
                        step_writes = write_beats;
                        step_overlap = 0;
                        stall_cycles = 0;
                        conflict_cycles = 0;
                    end
                end
                @(negedge clk);
                if (epoch_pending) begin
                    epoch_seed = epoch_seed * 32'd1664525 + 32'd1013904223;
                    entropy = epoch_seed;
                    epoch_clock = 0;
                    epoch_pending = 0;
                end
            end
            command_valid = 0;
`ifdef RING_TEST
            if (ring_syncs + ring_pulse != num_steps || ring_fault || ring_sent != issued)
                $fatal(1, "ring completion mismatch");
            $display("RING commands=%0d syncs=%0d host_wait_cycles=%0d", issued, num_steps, dut.counter[10]);
`endif
            // Transport runs receive only output addresses and lengths.
            // They never produce a reference-verification PASS record.
            if (collect_mode) begin
                if (issued!=decoder_sizes[0] || pending!=0 || num_steps==0 ||
                    decoder_program[issued-1][7:0]!=5) $fatal(1,"incomplete transport program");
                dump_fd=$fopen(dump_path,"w");
                if (!dump_fd) $fatal(1,"cannot open transport output");
                for (j=0;j<decoder_sizes[2];j=j+1) begin
                    word_address=decoder_checks[j][63:32];
                    range_words=decoder_checks[j][31:0];
                    if (word_address<0 || range_words<=0 || range_words>decoder_sizes[1] ||
                        word_address>decoder_sizes[1]-range_words) $fatal(1,"invalid transport range");
                    for (range_index=0;range_index<range_words;range_index=range_index+1)
                        $fdisplay(dump_fd,"%08x",read_word(word_address+range_index));
                end
                $fclose(dump_fd);
                $display("COLLECT commands=%0d syncs=%0d ranges=%0d",issued,num_steps,decoder_sizes[2]);
                $finish;
                @(negedge clk);
            end
            for (j = 0; j < decoder_sizes[2]; j = j + 1) begin
                word_address = decoder_checks[j][63:32];
                if (read_word(word_address) !== decoder_checks[j][31:0])
                    $fatal(1, "decoder word %0d at AXI byte address %0d got %h expected %h",
                           j, 4*word_address, read_word(word_address), decoder_checks[j][31:0]);
            end
            if ($value$plusargs("result=%s", result_path))
                if (decoder_sizes[1] > BANK_WORDS) begin
                    $writememh(result_path, memory, 0, BANK_WORDS - 1);
                    $writememh({result_path, ".high"}, high_memory, 0, decoder_sizes[1] - BANK_WORDS - 1);
                end else
                    $writememh(result_path, memory, 0, decoder_sizes[1] - 1);
            if ($test$plusargs("require_replay")) begin
                if (replayed_beats == 0) $fatal(1,"no paged hint replay");
                $display("REPLAY beats=%0d", replayed_beats);
            end
            if (warm_issued != 0)
                $display("HINT requests=%0d simultaneous_stream_cycles=%0d", warm_issued, warm_concurrent);
            $display("SEQ read_beats=%0d write_beats=%0d starved_cycles=%0d",
                     dut.counter[12], dut.counter[13], dut.counter[14]);
            $display("PASS: RTL decoder verified %0d tokens and %0d reference words",
                     num_steps, decoder_sizes[2]);
            $finish;
        end
    endtask

    function automatic [127:0] scaled_descriptor(
        input [7:0] opcode, subtype,
        input [15:0] source, destination, length, auxiliary, extra, exp_table
    );
        scaled_descriptor = {8'd0, exp_table, extra, auxiliary, length,
                             destination, source, subtype, 8'h5a, opcode};
    endfunction

    task automatic reset_test;
        begin
            reset = 1;
            repeat (3) @(negedge clk);
            reset = 0;
        end
    endtask


    function automatic [127:0] stream_word(input [7:0] tag, input [31:0] address,
        input [15:0] act, input [15:0] out, input [15:0] rows, input [15:0] cols, input [7:0] tokens);
        stream_word = {8'd0, tokens, cols, rows, out, act, address, tag, 8'd12};
    endfunction

    integer lane_cycles [0:L-1];
    integer wait_cycles, monitor;
    reg waiting;
    always @(posedge clk) begin
        waiting = 0;
        for (monitor = 0; monitor < L; monitor = monitor + 1) begin
            if (reset) lane_cycles[monitor] <= 0;
            else if ((hbm_rvalid[monitor] && hbm_rready[monitor]) ||
                     (hbm_wvalid[monitor] && hbm_wready[monitor]))
                lane_cycles[monitor] <= lane_cycles[monitor] + 1;
            if (dut.scaled_stalled && dut.fab_arvalid[L+monitor] && !dut.fab_arready[L+monitor])
                waiting = 1;
            if (dut.stream_engine_stalled && dut.fab_arvalid[monitor] && !dut.fab_arready[monitor])
                waiting = 1;
        end
        if (reset) wait_cycles <= 0;
        else if (waiting) wait_cycles <= wait_cycles + 1;
    end

    // ----- Sequence state engine: directed fail-closed and counter checks -----
    function automatic [127:0] seq_cfg_word(input [7:0] tag, input [7:0] layer,
                                            input [7:0] field, input [63:0] value);
        seq_cfg_word = {32'd0, value, field, layer, tag, 8'd16};
    endfunction
    function automatic [127:0] seq_append_word(input [7:0] tag, input [7:0] layer,
        input [23:0] position, input [15:0] key_words, input [15:0] value_words, input [7:0] seq_id);
        seq_append_word = {40'd0, seq_id, value_words, key_words, position, layer, tag, 8'd18};
    endfunction
    function automatic [127:0] seq_attend_word(input [7:0] tag, input [7:0] layer, input [7:0] head,
        input [15:0] query, input [15:0] out, input [15:0] exp_table, input [23:0] positions,
        input [7:0] seq_id);
        seq_attend_word = {16'd0, seq_id, positions, exp_table, out, query, head, layer, tag, 8'd17};
    endfunction

    task automatic seq_configure(input [7:0] layer, input [31:0] key_base, input [31:0] value_base,
                                 input [31:0] capacity);
        begin
            run_command(seq_cfg_word(8'd1, layer, 8'd0, {32'd0, key_base}), 0);
            run_command(seq_cfg_word(8'd2, layer, 8'd1, {32'd0, value_base}), 0);
            run_command(seq_cfg_word(8'd3, layer, 8'd2, 64'(4 * capacity * HEAD_DIM)), 0);
            run_command(seq_cfg_word(8'd4, layer, 8'd3, {48'd0, 8'(HEAD_DIM), 8'd1}), 0);
            run_command(seq_cfg_word(8'd5, layer, 8'd4, {32'd0, capacity}), 0);
        end
    endtask

    task automatic migration_faults;
        integer trial, before_writes;
        reg [127:0] restore;
        begin
            restore={35'd0,37'h1000000000,24'd1,8'd1,8'd0,8'd9,8'd30};
            for (trial=0;trial<11;trial=trial+1) begin
                reset_test();
                seq_configure(0,trial==10 ? 32'h8004 : 32'h8000,32'h9000,32);
                run_command(128'h0619,0);
                run_command(128'h101081a,0);
                before_writes=s_write_beats;
                case (trial)
                    0: run_command(restore | (128'd1<<56),1);
                    1: run_command(restore | (128'd1<<93),1);
                    2: run_command(restore ^ (128'd1<<92),1);
                    3: run_command(restore | (128'd32<<32),1);
                    4: run_command(restore ^ (128'd3),1);
                    5: run_command(restore | (128'd1<<90),1);
                    6: begin
                        s_fault_beat=s_beats+1;
                        run_command(restore,1);
                        s_fault_beat=-1;
                        if (s_write_beats-before_writes!=1) $fatal(1,"restore should fail midway");
                    end
                    7: begin
                        snapshot_write_fault=1;
                        run_command(restore,1);
                        snapshot_write_fault=0;
                        if (s_write_beats==before_writes) $fatal(1,"missing restore write");
                    end
                    8: begin
                        run_command(restore,0);
                        run_command(restore,1);
                    end
                    9: run_command(restore ^ (128'd1<<32),1);
                    10: run_command(restore,1);
                endcase
                if (dut.sequence_state.lengths[0] !== (trial==8 ? 24'd1 : 24'd0))
                    $fatal(1,"restore length published incorrectly");
                if ((trial<6 || trial>8) && s_write_beats!=before_writes)
                    $fatal(1,"invalid migration wrote data");
            end
            $display("PASS: migration address, alignment, length, publication, nonempty restore and bus errors");
        end
    endtask

    task automatic copy_faults;
        integer trial;
        reg [127:0] fork_word;
        begin
            fork_word={64'd0,24'd1,8'd2,8'd1,8'd0,8'd11,8'd28};
            for (trial=0; trial<10; trial=trial+1) begin
                reset_test();
                seq_configure(0,32'h8000,32'h9000,64);
                run_command(seq_cfg_word(6,0,4,64'd32),0);
                if (trial==9) run_command(seq_cfg_word(7,0,3,64'h05010801),0);
                run_command({48'd0,16'd16,16'd0,32'd0,8'd10,8'd2},0);
                run_command(128'h0619,0);
                run_command(128'h10719,0);
                run_command(128'h101081a,0);
                run_command(128'h102091a,0);
                run_command(seq_append_word(9,0,0,0,8,1),0);
                case (trial)
                    0: run_command(fork_word | (128'd1<<64),1);
                    1: run_command(fork_word ^ (128'd1<<40),1);
                    2: run_command(fork_word | (128'd2<<40),1);
                    3: run_command(fork_word | (128'd1<<32),1);
                    4: run_command(fork_word ^ (128'd3<<32),1);
                    5,6: begin
                        if (trial==5) run_command(seq_append_word(9,0,1,0,8,1) | (128'd1<<88),0);
                        else run_command(seq_append_word(9,0,0,0,8,2) | (128'd1<<88),0);
                        run_command(fork_word,1);
                    end
                    default: begin
                        run_command(fork_word,0);
                        if (trial==7) run_command(128'h010a1b,1);
                        if (trial==8) run_command(fork_word,1);
                        if (trial==9) run_command(seq_append_word(9,0,1,0,8,1),1);
                    end
                endcase
                if (dut.counter[13]!=2) $fatal(1,"copy modified backing pages");
            end
            $display("PASS: shared prefix bounds, ownership, drafts, parent pin and WINDOW protection");
        end
    endtask

    task automatic tail_faults;
        integer trial, pos;
        reg [127:0] draft;
        begin
            for (trial=0; trial<13; trial=trial+1) begin
                reset_test();
                seq_configure(0,32'h8000,32'h9000,64);
                run_command(seq_cfg_word(6,0,4,64'd32),0);
                run_command({48'd0,16'd16,16'd0,32'd0,8'd10,8'd2},0);
                draft=seq_append_word(9,0,0,0,8,1) | (128'd1<<88);
                if (trial==0) run_command(seq_append_word(9,0,0,0,8,0) | (128'd1<<88),1);
                else begin
                    run_command(128'h0619,0);
                    run_command(128'h10719,0);
                    run_command(128'h101081a,0);
                    run_command(128'h102091a,0);
                    if (trial>2) run_command(draft,0);
                    case (trial)
                        1: run_command(128'h01000a16,1);
                        2: run_command(128'h01000a17,1);
                        3: run_command(128'h02000a16,1);
                        4: run_command(128'h010a1b,1);
                        5: run_command(seq_append_word(9,0,1,0,8,1),1);
                        6: run_command(seq_append_word(9,0,0,0,8,2) | (128'd1<<88),1);
                        7: run_command(128'h101000a17,1);
                        8: run_command(seq_append_word(9,0,1,0,8,1) | (128'd3<<88),1);
                        10: run_command(128'h101000a18,1); // draft only
                        11: run_command(128'h301000a18,1); // unopened
                        12: run_command(128'h01000a18,1); // contiguous alias
                        default: for (pos=1; pos<=8; pos=pos+1)
                            run_command(seq_append_word(9,0,24'(pos),0,8,1) | (128'd1<<88),pos==8);
                    endcase
                end
                if (dut.counter[13]!=0) $fatal(1,"draft leaked to backing memory");
            end
            $display("PASS: speculative ownership, depth, reserved bits and write isolation");
        end
    endtask

    task automatic page_faults;
        integer trial;
        reg [127:0] seed, allocate, release_id;
        begin
            seed={96'd0,16'd0,8'd6,8'd25};
            allocate={88'd0,16'd1,8'd1,8'd7,8'd26};
            release_id={104'd0,8'd1,8'd8,8'd27};
            for (trial=0; trial<18; trial=trial+1) begin
                reset_test();
                seq_configure(0,32'h8000,trial==13 ? 32'h8100 : 32'h9000,32);
                if (trial==14) run_command(seq_cfg_word(6,0,0,64'h3_ffff_ff00),0);
                if (trial==15) run_command(seq_cfg_word(6,0,4,64'd33),0);
                if (trial==16) run_command(seq_cfg_word(6,0,2,64'd128),0);
                run_command(seed,0);
                case (trial)
                    0: run_command(seed,1);
                    1: run_command(seed | (128'd128<<16),1);
                    2: run_command(allocate & ~(128'd1<<16),1);
                    3: run_command(allocate & ~(128'd1<<24),1);
                    4: run_command(allocate | (128'd2<<24),1);
                    5: run_command(release_id,1);
                    6: run_command(allocate | (128'd1<<100),1);
                    default: begin
                        run_command(allocate,0);
                        case (trial)
                            7: run_command(allocate,1);
                            8: run_command(seq_cfg_word(9,0,4,64'd1),1);
                            9: run_command(seq_append_word(9,0,0,0,8,0),1);
                            10: run_command(seq_append_word(9,0,1,0,8,1),1);
                            11: run_command(seq_attend_word(9,0,0,0,8,32,1,1),1);
                            12: run_command(seq_append_word(9,0,0,0,8,2),1);
                            17: begin
                                run_command(release_id,0);
                                run_command(seq_append_word(9,0,0,0,8,1),1);
                            end
                            default: run_command(seq_append_word(9,0,0,0,8,1),1);
                        endcase
                    end
                endcase
                if (command_ready || dut.counter[12]!=0 || dut.counter[13]!=0)
                    $fatal(1,"invalid paged command reached memory, trial %d",trial);
            end
            $display("PASS: 18 page faults including lifetime, capacity, order, region overlap and address wrap");
        end
    endtask

    task automatic hint_faults;
        integer trial;
        begin
            for (trial=0; trial<7; trial=trial+1) begin
                reset_test();
                seq_configure(0, trial==0 ? 32'h8004 : 32'h8000, 32'h9000, 4);
                if (trial == 1) run_command(seq_cfg_word(8,0,3,64'h02010801),0);
                if (trial == 4) s_fault_beat = s_beats;
                run_command({96'd0,8'(trial==2 ? 0 : trial==3 ? 5 : 1),8'd0,8'd9,8'd24}, trial<5);
                s_fault_beat = -1;
                if (trial>=5) begin
                    if (!dut.sequence_state.prefix_valid) $fatal(1,"prefetch did not fill");
                    run_command({48'd0,16'd16,16'd10,32'd0,8'd10,8'd2},0);
                    if (trial==5) run_command({48'd0,16'd1,16'd10,32'h8004,8'd11,8'd4},0);
                    else run_command(seq_append_word(11,0,0,10,18,0),0);
                    if (dut.sequence_state.prefix_valid) $fatal(1,"stale prefetched key");
                end
            end
            $display("PASS: prefetch alignment, mode, length, AXI failure and DMA/append invalidation");
        end
    endtask

    task automatic slot_faults;
        integer n;
        reg [127:0] bad;
        begin
            repeat (3) @(negedge clk);
            reset = 0;
            for (n = 0; n < 8; n = n+1) begin
                reset_test();
                if (n != 0)
                    run_command(seq_cfg_word(1, 0, 0, n == 1 ? 64'h3_ffff_ff80 : 64'h8000), 0);
                run_command(seq_cfg_word(2, 0, 2, 64'd128), 0);
                run_command(seq_cfg_word(3, 0, 3, n == 2 ? 64'h801 : 64'h20801), 0);
                run_command(seq_cfg_word(4, 0, 4, 64'd24), 0);
                bad = {72'd0,16'd24,16'd8,8'd0,8'd5,8'd20};
                case(n)
                    3: bad[55:40] = 16'd16;
                    4: bad[39:24] = 16'hfff8;
                    5: bad[127] = 1;
                    6: bad[7:0] = 22;
                    7: begin bad[7:0] = 21; bad[56] = 1; end
                endcase
                run_command(bad, 1);
                if (command_ready || dut.seq_busy) $fatal(1,"STATE fault dispatched %0d",n);
            end
            for (n=0;n<7;n=n+1) begin
                reset_test();
                seq_configure(0,32'h8000,32'h9000,24);
                seq_configure(1,n==0 ? 32'h8040 : 32'ha000,32'hb000,24);
                run_command(seq_cfg_word(6,0,3,64'h20801),0);
                if (n!=1) run_command(seq_cfg_word(7,1,3,64'h20801),0);
                if (n==2) run_command(seq_cfg_word(8,1,4,16),0);
                if (n==3) s_fault_beat=s_beats+1;
                if (n==4) snapshot_write_fault=1;
                if (n==5) begin
                    run_command({48'd0,16'd24,16'd0,32'd0,8'd10,8'd2},0);
                    run_command({72'd0,16'd24,16'd0,8'd1,8'd11,8'd21},0);
                end
                run_command(128'h100000c1c | (n==6 ? 128'd1<<40 : 0),1);
                snapshot_write_fault=0;
                s_fault_beat=-1;
                if (dut.sequence_state.state_copy!=0) $fatal(1,"failed snapshot published");
                if (n==3 && dut.counter[13]!=1) $fatal(1,"expected one successful beat");
                if (n==4 && s_write_beats==0) $fatal(1,"missing failed write");
            end
            $display("PASS: direct snapshot overlap, mode, size, read and write faults, dirty target and reserved bits");
            $display("PASS: STATE descriptor, wrap, mode, length, scratch and reserved fields fail closed");
        end
    endtask

    task automatic run_seq_directed;
        integer k, seq_reads_before, seq_writes_before, snap;
        begin
            repeat (3) @(negedge clk);
            reset = 0;
            // Exponential table (entry 0 = 2^30, others small) and a query.
            for (k = 0; k < 4097; k = k + 1)
                memory[k] = k == 0 ? 32'h4000_0000 : 32'h0000_1000;
            run_command({48'd0, 16'd4097, 16'd0, 32'd0, 8'd1, 8'd2}, 0);
            for (k = 0; k < HEAD_DIM; k = k + 1)
                memory[4200 + k] = 32'h0001_0000;
            run_command({48'd0, 16'(HEAD_DIM), 16'd4200, 32'd16800, 8'd2, 8'd2}, 0);
            for (k = 0; k < 2 * HEAD_DIM; k = k + 1)
                memory[4300 + k] = 32'h0002_0000 + k;
            run_command({48'd0, 16'(2 * HEAD_DIM), 16'd4300, 32'd17200, 8'd3, 8'd2}, 0);

            // Illegal descriptors fail and halt; each is followed by a reset.
            run_command(seq_cfg_word(8'd9, 8'd0, 8'd9, 64'd0), 1);                 // unknown field
            reset_test();
            run_command(seq_cfg_word(8'd9, 8'd0, 8'd0, 64'd6), 1);                 // unaligned base
            reset_test();
            run_command(seq_cfg_word(8'd9, 8'd0, 8'd4, 64'd0), 1);                 // zero capacity
            reset_test();
            run_command(seq_cfg_word(8'd9, 8'd0, 8'd4, 64'd8) | (128'h1 << 120), 1);   // reserved bits
            reset_test();
            // An unconfigured layer refuses SEQ_APPEND / SEQ_ATTEND.
            run_command(seq_append_word(8'd9, 8'd0, 24'd0, 16'd4300, 16'd4300 + HEAD_DIM, 8'd0), 1);
            reset_test();

            // Layer 0: one KV head, capacity 4. Two appends, then attention.
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd4);
            seq_reads_before = s_beats;
            seq_writes_before = s_write_beats;
            run_command(seq_append_word(8'd10, 8'd0, 24'd0, 16'd4300, 16'd4300 + HEAD_DIM, 8'd0), 0);
            run_command(seq_append_word(8'd11, 8'd0, 24'd1, 16'd4300 + HEAD_DIM, 16'd4300, 8'd0), 0);
            for (k = 0; k < HEAD_DIM; k = k + 1)
                if (memory[(32'h8004 >> 2) + k] !== 32'h0002_0000 + k ||
                    memory[(32'h9008 >> 2) + HEAD_DIM + k] !== 32'h0002_0000 + k)
                    $fatal(1, "SEQ_APPEND wrote the wrong entry at word %0d", k);
            run_command(seq_attend_word(8'd12, 8'd0, 8'd0, 16'd4200, 16'd4400, 16'd0, 24'd2, 8'd0), 0);
            run_command({64'd0, 16'd200, 32'd0, 8'd13, 8'd14}, 0);
            snap = 200 + 2 * 12;
            if (dut.scratch_ram.peek(snap) != s_beats - seq_reads_before ||
                dut.scratch_ram.peek(snap + 2) != s_write_beats - seq_writes_before ||
                s_beats == seq_reads_before || s_write_beats == seq_writes_before)
                $fatal(1, "sequence counters read=%0d/%0d write=%0d/%0d",
                       dut.scratch_ram.peek(snap), s_beats - seq_reads_before,
                       dut.scratch_ram.peek(snap + 2), s_write_beats - seq_writes_before);

            run_command({80'd0, 32'h0001_1001, 8'd40, 8'd1}, 0);
            run_command({64'd0, 16'd300, 32'(L), 8'd41, 8'd14}, 0);
            for (k = 0; k < L; k = k + 1)
                if (dut.scratch_ram.peek(300 + 2*k) !== lane_cycles[k] ||
                    dut.scratch_ram.peek(301 + 2*k) !== 0)
                    $fatal(1, "lane %0d counter mismatch", k);
            if (dut.scratch_ram.peek(300 + 2*L) !== wait_cycles ||
                dut.scratch_ram.peek(302 + 2*L) !== 32'h0001_1001)
                $fatal(1, "critical wait or config readback mismatch");
            run_command({64'd0, 16'd300, 32'(L+1), 8'd42, 8'd14}, 1);
            reset_test();
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd4);
            // Fail-closed bounds.
            run_command(seq_append_word(8'd14, 8'd0, 24'd4, 16'd4300, 16'd4300, 8'd0), 1);    // beyond capacity
            reset_test();
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd4);
            run_command(seq_attend_word(8'd15, 8'd0, 8'd0, 16'd4200, 16'd4400, 16'd0, 24'd5, 8'd0), 1);   // > capacity
            reset_test();
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd4);
            run_command(seq_attend_word(8'd16, 8'd0, 8'd1, 16'd4200, 16'd4400, 16'd0, 24'd2, 8'd0), 1);   // head 1 of 1
            reset_test();
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd4);
            run_command(seq_attend_word(8'd17, 8'd0, 8'd0, 16'd4200, 16'd4400, 16'd0, 24'd2, 8'd1), 1);   // sequence 1
            reset_test();
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd4);
            run_command(seq_attend_word(8'd18, 8'd0, 8'd0, 16'd4200, 16'd100, 16'd0, 24'd2, 8'd0), 1);    // output overlaps the table
            reset_test();
            // More positions than the score buffer holds.
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd5000);
            run_command(seq_attend_word(8'd19, 8'd0, 8'd0, 16'd4200, 16'd4400, 16'd0, 24'd4097, 8'd0), 1);
            reset_test();
            // A head dimension other than the attention unit's.
            run_command(seq_cfg_word(8'd20, 8'd0, 8'd3, {48'd0, 8'(HEAD_DIM / 2), 8'd1}), HEAD_DIM / 2 % (VECTOR_LANES < HEAD_DIM ? VECTOR_LANES : HEAD_DIM) != 0);
            if (HEAD_DIM / 2 % (VECTOR_LANES < HEAD_DIM ? VECTOR_LANES : HEAD_DIM) == 0) begin
                run_command(seq_cfg_word(8'd21, 8'd0, 8'd4, 64'd4), 0);
                run_command(seq_attend_word(8'd22, 8'd0, 8'd0, 16'd4200, 16'd4400, 16'd0, 24'd1, 8'd0), 1);
            end
            reset_test();
            // A read error on the state port fails the attention and halts.
            seq_configure(8'd0, 32'h8004, 32'h9008, 32'd4);
            s_fault_beat = s_beats;
            run_command(seq_attend_word(8'd23, 8'd0, 8'd0, 16'd4200, 16'd4400, 16'd0, 24'd2, 8'd0), 1);
            s_fault_beat = -1;
            reset_test();
            $display("PASS: SEQ_CFG/SEQ_APPEND/SEQ_ATTEND fail closed; appends land at the entry; sequence counters reconcile");
        end
    endtask

    // Directed checks for STREAM_GEMV, DMA_GATHER and COUNTER_SNAPSHOT.
    task automatic run_stream_directed;
        integer rows_n, cols_n, tokens_n, row_bytes, t, r, c, beats_before, expected, got;
        integer narrow_before, wide_before, b;
        reg signed [7:0] wv, av;
        begin
            reset_test();
            stall_mode = 3;
            entropy = 32'h1badb002;
            epoch_seed = 32'h1badb002;
            rows_n = 5; cols_n = 37; tokens_n = 3;
            row_bytes = 64;                       // two 32-byte beats per row
            // Weights at byte 0x1000; padding bytes are deliberately nonzero.
            for (r = 0; r < rows_n; r = r + 1)
                for (b = 0; b < row_bytes / 4; b = b + 1)
                    memory[(32'h1000 >> 2) + r * (row_bytes / 4) + b] = (r * 131 + b + 1) * 32'h9e3779b1;
            // Three packed activation rows (stride 10 words) at byte 0x2000;
            // the bytes past column 37 are garbage the engine must mask.
            for (t = 0; t < tokens_n * 10; t = t + 1)
                memory[(32'h2000 >> 2) + t] = (977 + t) * 32'h85ebca6b;
            run_command({48'd0, 16'd30, 16'd0, 32'h2000, 8'd1, 8'd2}, 0);
            beats_before = w_beats;
            run_command(stream_word(8'd2, 32'h1000, 16'd0, 16'd64, rows_n[15:0], cols_n[15:0], tokens_n[7:0]), 0);
            if (w_beats - beats_before != rows_n * 2)
                $fatal(1, "stream read %0d beats, expected one pass of %0d", w_beats - beats_before, rows_n * 2);
            for (t = 0; t < tokens_n; t = t + 1)
                for (r = 0; r < rows_n; r = r + 1) begin
                    expected = 0;
                    for (c = 0; c < cols_n; c = c + 1) begin
                        wv = memory[(32'h1000 >> 2) + r * (row_bytes / 4) + c / 4] >> (8 * (c % 4));
                        av = memory[(32'h2000 >> 2) + t * 10 + c / 4] >> (8 * (c % 4));
                        expected = expected + wv * av;
                    end
                    got = $signed(dut.scratch_ram.peek(64 + t * rows_n + r));
                    if (got != expected)
                        $fatal(1, "stream token %0d row %0d got %0d expected %0d", t, r, got, expected);
                end
            // Illegal: misaligned address, too many tokens, output overlapping input.
            run_command(stream_word(8'd3, 32'h1004, 16'd0, 16'd64, 16'd5, 16'd37, 8'd1), 1);
            reset_test();
            run_command(stream_word(8'd4, 32'h1000, 16'd0, 16'd64, 16'd5, 16'd37, 8'd5), 1);
            reset_test();
            run_command({48'd0, 16'd30, 16'd0, 32'h2000, 8'd5, 8'd2}, 0);
            run_command(stream_word(8'd6, 32'h1000, 16'd0, 16'd4, 16'd5, 16'd37, 8'd1), 1);
            reset_test();
            // A read error mid-stream drains the bus and fails the command.
            run_command({48'd0, 16'd30, 16'd0, 32'h2000, 8'd7, 8'd2}, 0);
            w_fault_beat = w_beats + 3;
            run_command(stream_word(8'd8, 32'h1000, 16'd0, 16'd64, 16'd5, 16'd37, 8'd3), 1);
            w_fault_beat = -1;
            if (w_count != 0 || w_left != 0 || dut.lane_weights.weight_reader.active)
                $fatal(1, "failed stream left bursts outstanding");
            reset_test();
            // Gather row index 2 of a 4-row, 6-word table; then an out-of-range index.
            for (b = 0; b < 24; b = b + 1)
                memory[(32'h3000 >> 2) + b] = 32'h5000 + b;
            memory[(32'h3100 >> 2)] = 2;
            memory[(32'h3100 >> 2) + 1] = 7;
            run_command({48'd0, 16'd2, 16'd100, 32'h3100, 8'd9, 8'd2}, 0);
            run_command({16'd0, 16'd4, 16'd100, 16'd6, 16'd10, 32'h3000, 8'd10, 8'd13}, 0);
            for (b = 0; b < 6; b = b + 1)
                if (dut.scratch_ram.peek(10 + b) !== 32'h5000 + 12 + b)
                    $fatal(1, "gather word %0d got %h", b, dut.scratch_ram.peek(10 + b));
            run_command({16'd0, 16'd4, 16'd101, 16'd6, 16'd10, 32'h3000, 8'd11, 8'd13}, 1);
            reset_test();
            // Counters: wide and narrow beat counts match the bus monitors.
            narrow_before = read_beats;
            wide_before = w_beats;
            run_command({48'd0, 16'd30, 16'd0, 32'h2000, 8'd12, 8'd2}, 0);
            run_command(stream_word(8'd13, 32'h1000, 16'd0, 16'd64, 16'd5, 16'd37, 8'd2), 0);
            run_command({64'd0, 16'd200, 32'd0, 8'd14, 8'd14}, 0);
            if (dut.scratch_ram.peek(200 + 2*5) != w_beats - wide_before ||
                dut.scratch_ram.peek(200 + 2*3) != read_beats - narrow_before ||
                dut.scratch_ram.peek(200 + 2*2) != 2 || dut.scratch_ram.peek(200) == 0 ||
                dut.scratch_ram.peek(200 + 2*7) == 0)
                $fatal(1, "counter snapshot mismatch wide=%0d/%0d narrow=%0d/%0d completed=%0d",
                       dut.scratch_ram.peek(210), w_beats - wide_before, dut.scratch_ram.peek(206),
                       read_beats - narrow_before, dut.scratch_ram.peek(204));
            run_command({64'd0, 16'(SCRATCH_WORDS - 8), 32'd0, 8'd15, 8'd14}, 1);   // beyond the memory
            run_stream_q16_directed();
            run_stream_shapes();
            run_stream_extremes();
            $display("PASS: STREAM_GEMV one weight pass for %0d tokens, masking, faults; DMA_GATHER bounds; counter snapshot", tokens_n);
            $finish;
        end
    endtask


    // Fused STREAM_GEMV_Q16: two scale groups (8 + 2 rows), three tokens with
    // distinct steps, exact rounding, then invalid-step and overflow failures.
    task automatic run_stream_q16_directed;
        integer rows_n, cols_n, t, r, c, g, word, base;
        reg signed [7:0] wv, av;
        reg signed [95:0] acc, product, magnitude, rounded_value;
        reg [31:0] scale_value, step_value;
        begin
            reset_test();
            rows_n = 10; cols_n = 37;
            base = 32'h6000 >> 2;
            word = base;
            for (g = 0; g < 2; g = g + 1) begin
                for (r = 0; r < 8; r = r + 1)
                    memory[word + r] = (g * 8 + r < rows_n) ? 32'h0400_0000 + (g * 8 + r) * 32'h0011_3377 : 0;
                word = word + 8;
                for (r = 0; r < 8 && g * 8 + r < rows_n; r = r + 1) begin
                    for (c = 0; c < 16; c = c + 1)
                        memory[word + c] = ((g * 8 + r) * 16 + c + 7) * 32'h2545f491;
                    word = word + 16;
                end
            end
            for (t = 0; t < 30; t = t + 1)
                memory[(32'h2000 >> 2) + t] = (977 + t) * 32'h85ebca6b;
            memory[(32'h2100 >> 2)] = 3;
            memory[(32'h2100 >> 2) + 1] = 517;
            memory[(32'h2100 >> 2) + 2] = 65535;
            run_command({48'd0, 16'd30, 16'd0, 32'h2000, 8'd20, 8'd2}, 0);
            run_command({48'd0, 16'd3, 16'd40, 32'h2100, 8'd21, 8'd2}, 0);
            run_command({16'd40, 16'd37, 16'd10, 16'd64, 16'd0, 32'h6000 | 32'd2, 8'd22, 8'd15}, 0);
            for (t = 0; t < 3; t = t + 1)
                for (r = 0; r < rows_n; r = r + 1) begin
                    acc = 0;
                    for (c = 0; c < cols_n; c = c + 1) begin
                        wv = memory[base + (r / 8) * (8 + 8 * 16) + 8 + (r % 8) * 16 + c / 4] >> (8 * (c % 4));
                        av = memory[(32'h2000 >> 2) + t * 10 + c / 4] >> (8 * (c % 4));
                        acc = acc + wv * av;
                    end
                    scale_value = memory[base + (r / 8) * (8 + 8 * 16) + (r % 8)];
                    step_value = memory[(32'h2100 >> 2) + t];
                    product = acc * $signed({64'd0, scale_value}) * $signed({64'd0, step_value});
                    magnitude = product < 0 ? -product : product;
                    rounded_value = (magnitude + 96'sd536870912) >>> 30;
                    if (product < 0)
                        rounded_value = -rounded_value;
                    if ($signed(dut.scratch_ram.peek(64 + t * rows_n + r)) != rounded_value[31:0])
                        $fatal(1, "Q16 stream token %0d row %0d got %0d expected %0d", t, r,
                               $signed(dut.scratch_ram.peek(64 + t * rows_n + r)), $signed(rounded_value[31:0]));
                end
            // A zero step is invalid metadata and fails the command.
            reset_test();
            memory[(32'h2100 >> 2) + 1] = 0;
            run_command({48'd0, 16'd30, 16'd0, 32'h2000, 8'd23, 8'd2}, 0);
            run_command({48'd0, 16'd3, 16'd40, 32'h2100, 8'd24, 8'd2}, 0);
            run_command({16'd40, 16'd37, 16'd10, 16'd64, 16'd0, 32'h6000 | 32'd2, 8'd25, 8'd15}, 1);
            // A huge step overflows the signed INT32 Q16 output and fails.
            reset_test();
            memory[(32'h2100 >> 2) + 1] = 32'h7fffffff;
            run_command({48'd0, 16'd30, 16'd0, 32'h2000, 8'd26, 8'd2}, 0);
            run_command({48'd0, 16'd3, 16'd40, 32'h2100, 8'd27, 8'd2}, 0);
            run_command({16'd40, 16'd37, 16'd10, 16'd64, 16'd0, 32'h6000 | 32'd2, 8'd28, 8'd15}, 1);
            $display("PASS: STREAM_GEMV_Q16 two scale groups, three steps, invalid step and overflow");
        end
    endtask


    // Fault ordering of the pipelined division stages: elements before the
    // failing one are written, the failing element and everything after it are
    // not, and the command reports an error and halts.
    task automatic run_arith_faults;
        integer i, fault;
        begin
            if (HEAD_DIM != 8 || SCRATCH_WORDS < 4353)
                $fatal(1, "arith fault runner requires head dimension 8 and 4353 scratch words");
            // Exercise every position within a beat and across beat boundaries.
            for (fault=0;fault<8;fault=fault+1) begin
                for (i = 0; i < 8; i = i + 1) begin
                    memory[i] = (i == fault) ? 32'd100000 : 32'd1;
                    memory[8 + i] = (i == fault) ? 32'd1073741824 : 32'd1048576;
                    memory[20 + i] = 32'hdeadbeef;
                end
                memory[16] = 32'd0;
                reset_test();
                run_command({48'd0, 16'd16, 16'd0, 32'd0, 8'h5a, 8'd2}, 0);         // values+gains
                run_command({48'd0, 16'd1, 16'd16, 32'd64, 8'h5a, 8'd2}, 0);         // epsilon
                run_command({48'd0, 16'd8, 16'd24, 32'd80, 8'h5a, 8'd2}, 0);         // sentinels
                run_command(scaled_descriptor(7, 12, 0, 24, 8, 8, 16, 0), 1);
                for (i = 0; i < fault; i = i + 1)
                    if (dut.scratch_ram.peek(24 + i) !== 32'd30)
                        $fatal(1, "RMS element %0d before the fault was not written correctly: %0d", i, dut.scratch_ram.peek(24 + i));
                for (i = fault; i < 8; i = i + 1)
                    if (dut.scratch_ram.peek(24 + i) !== 32'hdeadbeef)
                        $fatal(1, "RMS element %0d at or after the fault was written", i);
                if (command_ready)
                    $fatal(1, "RMS fault did not halt the device");
                // Zero sine and 1.5 cosine. One input product
                // exceeds INT32. No later component may be committed.
                for (i=0;i<8;i=i+1) begin
                    memory[i]=(i==fault) ? 32'h7fffffff : 32'd1;
                    memory[8+i]=(i<4) ? 32'h60000000 : 0;
                end
                reset_test();
                run_command({48'd0,16'd16,16'd0,32'd0,8'h5a,8'd2},0);
                run_command({48'd0,16'd8,16'd24,32'd80,8'h5a,8'd2},0);
                run_command(scaled_descriptor(7,13,0,24,8,8,0,0),1);
                for (i=0;i<8;i=i+1)
                    if (dut.scratch_ram.peek(24+i)!==(i<fault ? 32'd2 : 32'hdeadbeef))
                        $fatal(1,"RoPE fault %0d output %0d",fault,i);
                if (command_ready) $fatal(1,"RoPE fault did not halt");
            end

            // ---- SwiGLU: element 3 reads an out-of-range table entry ----
            memory[0] = 32'd1000;
            memory[1] = -32'sd2000;
            memory[2] = 32'd3000;
            memory[3] = 32'd0;                 // index 0 -> bad table entry
            for (i = 4; i < 8; i = i + 1)
                memory[i] = 32'd5;
            for (i = 0; i < 8; i = i + 1) begin
                memory[8 + i] = 32'd65536;
                memory[20 + i] = 32'hdeadbeef;
            end
            for (i = 0; i < 4097; i = i + 1)
                memory[256 + i] = 32'd1073741824;
            memory[256] = 32'd1073741825;
            reset_test();
            run_command({48'd0, 16'd16, 16'd0, 32'd0, 8'h5a, 8'd2}, 0);          // gate+up
            run_command({48'd0, 16'd4097, 16'd256, 32'd1024, 8'h5a, 8'd2}, 0);   // table
            run_command({48'd0, 16'd8, 16'd24, 32'd80, 8'h5a, 8'd2}, 0);         // sentinels
            run_command(scaled_descriptor(7, 15, 0, 24, 8, 8, 256, 0), 1);
            if (dut.scratch_ram.peek(24) !== 32'd500 || dut.scratch_ram.peek(25) !== -32'sd1000 || dut.scratch_ram.peek(26) !== 32'd1500)
                $fatal(1, "SwiGLU elements before the fault wrong: %0d %0d %0d",
                       $signed(dut.scratch_ram.peek(24)), $signed(dut.scratch_ram.peek(25)), $signed(dut.scratch_ram.peek(26)));
            for (i = 3; i < 8; i = i + 1)
                if (dut.scratch_ram.peek(24 + i) !== 32'hdeadbeef)
                    $fatal(1, "SwiGLU element %0d at or after the fault was written", i);
            if (command_ready)
                $fatal(1, "SwiGLU fault did not halt the device");
            $display("PASS: pipelined RMS, RoPE and SwiGLU faults keep earlier elements, drop later ones, and halt");
        end
    endtask


    // Fused STREAM_GEMV_Q16 over an arbitrary shape, checked against a
    // behavioural model: exact INT32 dot products, then round(acc*scale*step/2^30).
    // Row scales across the whole legal Q30 range, including bit 30 and 2^31 - 1.
    function automatic [31:0] shape_scale(input integer r);
        case (r % 4)
            0: shape_scale = 32'h0400_0000 + r * 32'h0011_3377;
            1: shape_scale = 32'h4000_0000 + r;
            2: shape_scale = 32'h7fff_fff0 + (r % 16);
            default: shape_scale = 32'h2000_0000 ^ (r * 32'h3141);
        endcase
    endfunction

    task automatic stream_q16_shape(input integer rows_n, input integer cols_n,
                                    input integer tokens_n, input integer salt);
        integer beats, row_words, group_words, t, r, c, g, word, base, stride_n;
        reg signed [7:0] wv, av;
        reg signed [95:0] acc, product, magnitude, rounded_value;
        reg [31:0] scale_value, step_value;
        begin
            beats = (cols_n + STREAM_BYTES - 1) / STREAM_BYTES;
            row_words = beats * STREAM_WORDS;
            group_words = STREAM_WORDS + STREAM_WORDS * row_words;
            stride_n = (cols_n + 3) / 4;
            base = 32'h6000 >> 2;
            word = base;
            for (g = 0; g < (rows_n + STREAM_WORDS - 1) / STREAM_WORDS; g = g + 1) begin
                for (r = 0; r < STREAM_WORDS; r = r + 1)
                    memory[word + r] = (g * STREAM_WORDS + r < rows_n) ?
                        shape_scale(g * STREAM_WORDS + r) : 0;
                word = word + STREAM_WORDS;
                for (r = 0; r < STREAM_WORDS && g * STREAM_WORDS + r < rows_n; r = r + 1) begin
                    for (c = 0; c < row_words; c = c + 1)
                        memory[word + c] = ((g * STREAM_WORDS + r) * row_words + c + salt) * 32'h2545f491;
                    word = word + row_words;
                end
            end
            for (t = 0; t < tokens_n * stride_n; t = t + 1)
                memory[(32'h2000 >> 2) + t] = (977 + t + salt) * 32'h85ebca6b;
            for (t = 0; t < tokens_n; t = t + 1)
                memory[(32'h2100 >> 2) + t] = (t % 4 == 0) ? 3 : (t % 4 == 1) ? 517 : (t % 4 == 2) ? 100 : 7;
            reset_test();
            run_command({48'd0, 16'(tokens_n * stride_n), 16'd0, 32'h2000, 8'd40, 8'd2}, 0);
            run_command({48'd0, 16'(tokens_n), 16'd64, 32'h2100, 8'd41, 8'd2}, 0);
            run_command({16'd64, 16'(cols_n), 16'(rows_n), 16'd128, 16'd0,
                         32'(32'h6000 | (tokens_n - 1)), 8'd42, 8'd15}, 0);
            for (t = 0; t < tokens_n; t = t + 1)
                for (r = 0; r < rows_n; r = r + 1) begin
                    acc = 0;
                    for (c = 0; c < cols_n; c = c + 1) begin
                        wv = memory[base + (r / STREAM_WORDS) * group_words + STREAM_WORDS
                                    + (r % STREAM_WORDS) * row_words + c / 4] >> (8 * (c % 4));
                        av = memory[(32'h2000 >> 2) + t * stride_n + c / 4] >> (8 * (c % 4));
                        acc = acc + wv * av;
                    end
                    scale_value = memory[base + (r / STREAM_WORDS) * group_words + (r % STREAM_WORDS)];
                    step_value = memory[(32'h2100 >> 2) + t];
                    product = acc * $signed({64'd0, scale_value}) * $signed({64'd0, step_value});
                    magnitude = product < 0 ? -product : product;
                    rounded_value = (magnitude + 96'sd536870912) >>> 30;
                    if (product < 0)
                        rounded_value = -rounded_value;
                    if ($signed(dut.scratch_ram.peek(128 + t * rows_n + r)) != rounded_value[31:0])
                        $fatal(1, "Q16 shape rows=%0d cols=%0d tokens=%0d: token %0d row %0d got %0d expected %0d",
                               rows_n, cols_n, tokens_n, t, r,
                               $signed(dut.scratch_ram.peek(128 + t * rows_n + r)), $signed(rounded_value[31:0]));
                end
        end
    endtask

    task automatic run_stream_shapes;
        integer mode;
        begin
            // Single-beat rows with four tokens saturate the result queue (only
            // visible without stalls); partial scale groups, one-column rows
            // (tail bytes) and multi-beat rows. Each shape runs with no stalls
            // and under random stalls.
            for (mode = 0; mode < 4; mode = mode + 3) begin
                stall_mode = mode;
                stream_q16_shape(40, 24, 4, 1);
                stream_q16_shape(7, 1, 2, 2);
                stream_q16_shape(33, 64, 4, 3);
                stream_q16_shape(8, 32, 1, 4);
                stream_q16_shape(9, 33, 4, 5);
                stream_q16_shape(25, 96, 2, 6);
                stream_q16_shape(1, 130, 3, 7);
                stream_q16_shape(64, 8, 4, 8);
                stream_q16_shape(64, 32, 4, 9);
            end
            $display("PASS: STREAM_GEMV_Q16 shape sweep (single-beat rows, tails, partial groups, 1-4 tokens)");
        end
    endtask


    // One 1x1 projection (weight 1, activation 1) with extreme row scale and
    // step, so the result is round(scale * step / 2^30).
    task automatic stream_q16_extreme(input [31:0] scale_value, input [31:0] step_value);
        reg [95:0] product, rounded_value;
        begin
            memory[32'h6000 >> 2] = scale_value;
            memory[(32'h6000 >> 2) + 1] = 0;
            memory[(32'h6000 >> 2) + 8] = 32'd1;           // weight byte 0 of row 0
            memory[32'h2000 >> 2] = 32'd1;                 // activation byte 0
            memory[32'h2100 >> 2] = step_value;
            product = {64'd0, scale_value} * {64'd0, step_value};
            rounded_value = (product + 96'd536870912) >> 30;
            reset_test();
            run_command({48'd0, 16'd1, 16'd0, 32'h2000, 8'd50, 8'd2}, 0);
            run_command({48'd0, 16'd1, 16'd64, 32'h2100, 8'd51, 8'd2}, 0);
            run_command({16'd64, 16'd1, 16'd1, 16'd128, 16'd0, 32'h6000, 8'd52, 8'd15}, 0);
            if (dut.scratch_ram.peek(128) !== rounded_value[31:0])
                $fatal(1, "Q16 extremes scale=%h step=%h got %h expected %h",
                       scale_value, step_value, dut.scratch_ram.peek(128), rounded_value[31:0]);
        end
    endtask

    // Invalid scale metadata (bit 31 set) must fail the command and write nothing.
    task automatic stream_q16_bad_scale(input [31:0] scale_value);
        begin
            memory[32'h6000 >> 2] = scale_value;
            memory[(32'h6000 >> 2) + 1] = 0;
            memory[(32'h6000 >> 2) + 8] = 32'd1;
            memory[32'h2000 >> 2] = 32'd1;
            memory[32'h2100 >> 2] = 32'd5;
            reset_test();
            run_command({48'd0, 16'd1, 16'd0, 32'h2000, 8'd53, 8'd2}, 0);
            run_command({48'd0, 16'd1, 16'd64, 32'h2100, 8'd54, 8'd2}, 0);
            memory[32'h7000 >> 2] = 32'hdeadbeef;
            run_command({48'd0, 16'd1, 16'd128, 32'h7000, 8'd55, 8'd2}, 0);   // sentinel at 128
            run_command({16'd64, 16'd1, 16'd1, 16'd128, 16'd0, 32'h6000, 8'd56, 8'd15}, 1);
            if (dut.scratch_ram.peek(128) !== 32'hdeadbeef || command_ready)
                $fatal(1, "invalid scale %h wrote a result or did not halt", scale_value);
        end
    endtask

    task automatic run_stream_extremes;
        begin
            stall_mode = 0;
            stream_q16_bad_scale(32'h80000000);
            stream_q16_bad_scale(32'hffffffff);
            stream_q16_extreme(32'd1, 32'h7fffffff);
            stream_q16_extreme(32'h7fffffff, 32'd1);
            stream_q16_extreme(32'h40000000, 32'h40000000);
            stream_q16_extreme(32'h40000001, 32'h40000005);
            stream_q16_extreme(32'h7fffffff, 32'd2);
            stream_q16_extreme(32'd3, 32'h40000000);
            $display("PASS: STREAM_GEMV_Q16 extreme scales and steps up to 2^31 - 1");
        end
    endtask

    task automatic run_scaled_boundaries;
        integer i;
        begin
            if (HEAD_DIM != 8 || SCRATCH_WORDS < 4353)
                $fatal(1, "scaled boundary runner requires head dimension 8 and 4353 scratch words");
            // Q16 quantization must handle abs(INT32_MIN), signed ties,
            // and a partial output word zero-padded above the final byte.
            memory[0] = 32'h80000000;
            memory[1] = 32'h7fffffff;
            memory[2] = 32'd8454661;
            memory[3] = -32'sd8454662;
            memory[4] = 32'd1;
            memory[5] = 32'd127;
            memory[6] = 32'd63;
            memory[7] = -32'sd63;
            memory[8] = 32'd3;
            memory[9] = 32'd254;
            memory[10] = -32'sd1;
            memory[11] = 32'd1;
            reset_test();
            run_command({48'd0, 16'd12, 16'd0, 32'd0, 8'h5a, 8'd2}, 0);
            run_command(scaled_descriptor(7, 11, 0, 20, 5, 22, 0, 0), 0);
            run_command(scaled_descriptor(7, 11, 8, 23, 4, 24, 0, 0), 0);
            if (dut.scratch_ram.peek(20) !== 32'hff017f81 || dut.scratch_ram.peek(21) !== 0 ||
                dut.scratch_ram.peek(22) !== 32'd16909321 || dut.scratch_ram.peek(23) !== 32'h01ff7f02 ||
                dut.scratch_ram.peek(24) !== 2)
                $fatal(1, "quantization signed range, rounding or packed tail mismatch");

            // The sums of squares and attention dot products exceed INT64.
            for (i = 0; i < 8; i = i + 1) begin
                memory[i] = 32'h80000000;
                memory[8 + i] = 32'h80000000;
                memory[16 + i] = 32'h7fffffff;
                memory[24 + i] = 32'h80000000;
                memory[32 + i] = 32'h7fffffff;
                memory[40 + i] = i[0] ? 32'hffff0000 : 32'h00010000;
            end
            memory[48] = 32'hffffffff;
            memory[256] = 32'd1073741824;
            memory[4352] = 32'd121;
            run_command({48'd0, 16'd49, 16'd0, 32'd0, 8'h5a, 8'd2}, 0);
            run_command({48'd0, 16'd1, 16'd256, 32'd1024, 8'h5a, 8'd2}, 0);
            run_command({48'd0, 16'd1, 16'd4352, 32'd17408, 8'h5a, 8'd2}, 0);
            run_command(scaled_descriptor(7, 12, 0, 64, 8, 40, 48, 0), 0);
            run_command(scaled_descriptor(8, 16, 0, 72, 2, 8, 24, 256), 0);
            for (i = 0; i < 8; i = i + 1) begin
                if (dut.scratch_ram.peek(64 + i) !== (i[0] ? 32'h00010000 : 32'hffff0000))
                    $fatal(1, "wide RMS mismatch on element %0d", i);
                if (dut.scratch_ram.peek(72 + i) !== 32'h800001e4)
                    $fatal(1, "wide attention/clamped exponential mismatch on element %0d", i);
            end

            run_command(scaled_descriptor(7, 14, 0, 64, 1, 8, 0, 0), 1);
            if (dut.scratch_ram.peek(64) !== 32'hffff0000 || command_ready)
                $fatal(1, "overflowing residual wrote a word or did not halt");

            reset_test();
            run_command(scaled_descriptor(7, 11, 0, 64, 5, 65, 0, 0), 1);
            if (dut.scratch_ram.peek(64) !== 32'hffff0000 || command_ready)
                $fatal(1, "overlapping quantization output wrote a word or did not halt");

            reset_test();
            run_command(scaled_descriptor(8, 16, 0, 72, 2, 8, 24, 72), 1);
            if (dut.scratch_ram.peek(72) !== 32'h800001e4 || command_ready)
                $fatal(1, "overlapping attention table wrote a word or did not halt");

            reset_test();
            run_command(scaled_descriptor(8, 16, 0, 72, 2, 8, 24, 16'hffff), 1);
            if (dut.scratch_ram.peek(72) !== 32'h800001e4 || command_ready)
                $fatal(1, "out-of-bounds attention table wrote a word or did not halt");
            $display("PASS: scaled Q16 signed boundaries, wide RMS/attention and failure paths");
            $finish;
        end
    endtask

    initial begin
        if ($test$plusargs("migration_faults")) begin
            migration_faults();
            $finish;
            @(negedge clk);
        end
        if ($test$plusargs("tail_faults")) begin
            copy_faults();
            tail_faults();
            $finish;
            @(negedge clk);
        end
        if ($test$plusargs("page_faults")) begin
            page_faults();
            $finish;
            @(negedge clk);
        end
        if ($test$plusargs("hint_faults")) begin
            hint_faults();
            $finish;
            @(negedge clk);
        end
        if ($test$plusargs("slot_faults")) begin
            slot_faults();
            $finish;
            @(negedge clk);
        end
        if ($test$plusargs("seq_directed")) begin
            run_seq_directed();
            $finish;
            @(negedge clk);
        end
        if ($test$plusargs("stream_directed")) begin
            run_stream_directed();
            wait (1'b0);
        end
        if ($test$plusargs("arith_faults")) begin
            run_arith_faults();
            $finish;
            @(negedge clk);
        end
        if ($test$plusargs("scaled_boundaries")) begin
            run_scaled_boundaries();
            wait (1'b0);
        end
        if ($value$plusargs("decoder=%s", decoder_path)) begin
            run_decoder();
            wait (1'b0);
        end
        if (!$value$plusargs("fixture=%s", fixture))
            $fatal(1, "missing hardware program fixture");
        $readmemh(fixture, program_words);
        if ($value$plusargs("overlap_seed=%h", overlap_seed) && overlap_seed == 0)
            $fatal(1, "the stall seed must be nonzero");
        memory['hffc >> 2] = 'h04030201;
        memory['h1000 >> 2] = 'hcccccc05;
        memory['h1100 >> 2] = 'h01010101;
        memory['h1104 >> 2] = 'hcccccc01;
        memory['h1108 >> 2] = 'hffffffff;
        memory['h110c >> 2] = 'hccccccff;
        repeat (3) @(negedge clk);
        reset = 0;
        start_cycle = cycle;
        for (i = 0; i < 6; i = i + 1) begin
            if (i == 3)
                three_lane_cycles = cycle;
            run_command(program_words[i], 0);
            if (i == 3)
                three_lane_cycles = cycle - three_lane_cycles;
        end
        if (memory['h1ffc >> 2] !== 32'd15 || memory['h2000 >> 2] !== -32'sd15 ||
            read_bursts != 3 || write_bursts != 2 || read_beats != 6 || write_beats != 2)
            $fatal(1, "AXI/GEMV result or traffic mismatch");
        $display("PASS: AXI/GEMV round trip cycles=%0d read_beats=%0d write_beats=%0d",
                 cycle - start_cycle, read_beats, write_beats);
        read_fault = 1;
        run_command(program_words[1], 1);
        if (command_ready || read_bursts != 4)
            $fatal(1, "failed read issued a later burst or did not halt");
        read_fault = 0;
        reset = 1;
        repeat (2) @(negedge clk);
        reset = 0;
        for (i = 0; i < 4; i = i + 1)
            run_command(program_words[i], 0);
        write_fault = 1;
        run_command(program_words[4], 1);
        if (command_ready || write_bursts != 3)
            $fatal(1, "failed write issued a later burst or did not halt");
        $display("PASS: AXI read and write errors stop subsequent bursts");
        write_fault = 0;
        reset = 1;
        repeat (2) @(negedge clk);
        reset = 0;
        run_command((program_words[0] & ~(128'hff << 16)) | (128'h1 << 16), 0);
        run_command(program_words[1], 0);
        run_command(program_words[2], 0);
        one_lane_cycles = cycle;
        run_command(program_words[3], 0);
        one_lane_cycles = cycle - one_lane_cycles;
        run_command(program_words[4], 0);
        if (memory['h1ffc >> 2] !== 32'd15 || memory['h2000 >> 2] !== -32'sd15 ||
            three_lane_cycles >= one_lane_cycles)
            $fatal(1, "invalid lane speed or numeric regression");
        $display("PASS: GEMV command 1_lane=%0d cycles 3_lanes=%0d cycles",
                 one_lane_cycles, three_lane_cycles);
        reset = 1;
        repeat (2) @(negedge clk);
        reset = 0;
        for (w = 0; w < 4; w = w + 1)
            memory[('hffc >> 2) + w] = 32'h01010101;
        memory[('hffc >> 2) + 4] = 32'hcccccc02;
        for (r = 0; r < 9; r = r + 1) begin
            weight = r + 1;
            for (w = 0; w < 4; w = w + 1)
                memory[('h1100 >> 2) + r*5 + w] = {4{weight}};
            memory[('h1100 >> 2) + r*5 + 4] = {24'hcccccc, -weight};
        end
        previous_cycles = 1000;
        for (columns = 1; columns <= 8; columns = columns * 2) begin
            run_command((program_words[6] & ~(128'hff << 32)) | (128'(columns) << 32), 0);
            run_command(program_words[7], 0);
            run_command(program_words[8], 0);
            gemv_start = cycle;
            run_command(program_words[9], 0);
            gemv_cycles = cycle - gemv_start;
            for (r = 0; r < 9; r = r + 1)
                memory[('h1ffc >> 2) + r] = 32'hdeadbeef;
            run_command(program_words[10], 0);
            run_command(program_words[11], 0);
            for (r = 0; r < 9; r = r + 1)
                if (memory[('h1ffc >> 2) + r] !== 32'(14 * (r + 1)))
                    $fatal(1, "column mode %0d produced wrong row %0d", columns, r);
            if (gemv_cycles >= previous_cycles)
                $fatal(1, "matrix columns did not reduce command cycles");
            $display("PASS: nine-row GEMV with %0d matrix columns took %0d cycles",
                     columns, gemv_cycles);
            previous_cycles = gemv_cycles;
        end
        for (r = 0; r < 9; r = r + 1) begin
            weight = r + 2;
            for (w = 0; w < 4; w = w + 1)
                memory[('h1300 >> 2) + r*5 + w] = {4{weight}};
            memory[('h1300 >> 2) + r*5 + 4] = {24'hcccccc, -weight};
        end
        for (i = 12; i < 15; i = i + 1)
            run_command(program_words[i], 0);

        entropy = overlap_seed;
        start_cycle = cycle;
        run_command((program_words[15] & ~128'hff) | 128'h2, 0);
        for (i = 16; i < 20; i = i + 1)
            run_command(program_words[i], 0);
        serial_cycles = cycle - start_cycle;
        for (r = 0; r < 9; r = r + 1) begin
            if (memory[('h1ffc >> 2) + r] !== 32'(14 * (r + 2)))
                $fatal(1, "sequential baseline used wrong weights");
            memory[('h1ffc >> 2) + r] = 32'hdeadbeef;
        end

        entropy = overlap_seed;
        start_cycle = cycle;
        overlap_start = overlap_beats;
        conflict_start = conflict_wait;
        window_active = 1;
        submit_command(program_words[15]);
        run_command(program_words[16], 0);
        fork
            submit_command(program_words[17]);
            collect_completion(program_words[15], 0);
        join
        collect_completion(program_words[17], 0);
        run_command(program_words[18], 0);
        run_command(program_words[19], 0);
        window_active = 0;
        parallel_cycles = cycle - start_cycle;
        for (r = 0; r < 9; r = r + 1)
            if (memory[('h1ffc >> 2) + r] !== 32'(14 * (r + 2)))
                $fatal(1, "prefetched GEMV used wrong weights");
        if (overlap_beats == overlap_start || parallel_cycles >= serial_cycles ||
            conflict_wait == conflict_start)
            $fatal(1, "overlap not demonstrated or dependent command was not exercised");
        $display("PASS: matched load/GEMV sequence serial=%0d cycles prefetch=%0d cycles coincident_tile_and_read_beats=%0d blocked_conflict_cycles=%0d",
                 serial_cycles, parallel_cycles, overlap_beats - overlap_start,
                 conflict_wait - conflict_start);
        read_fault = 1;
        submit_command(program_words[15]);
        run_command(program_words[16], 0);
        collect_completion(program_words[15], 1);
        if (command_ready)
            $fatal(1, "failed prefetch did not halt dispatch");
        read_fault = 0;

        reset = 1;
        repeat (2) @(negedge clk);
        reset = 0;
        memory['hffc >> 2] = 'h04030201;
        memory['h1000 >> 2] = 'hcccccc05;
        for (r = 0; r < 4; r = r + 1) begin
            weight = r == 0 ? 8'hfc : (r == 1 ? 8'hfd : 8'hff);
            memory[('h1100 >> 2) + r*2] = {4{weight}};
            memory[('h1100 >> 2) + r*2 + 1] = {24'hcccccc, weight};
        end
        memory['h2200 >> 2] = 32'hdeadbeef;
        memory['h2300 >> 2] = 32'hcc010101;
        for (i = 20; i < 35; i = i + 1)
            run_command(program_words[i], 0);
        if (memory['h1ffc >> 2] !== -32'sd60 || memory['h2000 >> 2] !== -32'sd45 ||
            memory['h2004 >> 2] !== -32'sd15 || memory['h2008 >> 2] !== -32'sd15 ||
            memory['h2200 >> 2] !== 32'd2 || memory['h2204 >> 2] !== 32'h00f8e9e2 ||
            memory['h2208 >> 2] !== -32'sd61 || memory['h220c >> 2] !== 32'h00f8e9e2)
            $fatal(1, "incorrect signed argmax or requantized projection chain");
        $display("PASS: compiler-lowered vocabulary, argmax and chained requantized GEMV");
        memory['h2300 >> 2] = 32'h04030201;
        memory['h2304 >> 2] = 32'hcccccc05;
        memory['h2308 >> 2] = 32'hfcfdfeff;
        memory['h230c >> 2] = 32'hccccccfb;
        memory['h1100 >> 2] = 32'h01010101;
        memory['h1104 >> 2] = 32'hcccccc01;
        memory['h1108 >> 2] = 32'hffffffff;
        memory['h110c >> 2] = 32'hccccccff;
        for (i = 35; i < 41; i = i + 1)
            run_command(program_words[i], 0);
        if (memory['h2400 >> 2] !== 32'sd15 || memory['h2404 >> 2] !== -32'sd15 ||
            memory['h2408 >> 2] !== -32'sd15 || memory['h240c >> 2] !== 32'sd15)
            $fatal(1, "GEMM did not reuse the matrix for both activation rows");
        $display("PASS: GEMM reuses weights across two packed activation rows");
        $finish;
    end

    initial begin
        #WATCHDOG_NS;
        $display("watchdog: state=%0d halted=%0d command_valid=%0d ready=%0d opcode=%0d completion=%0d stream_state=%0d reader_active=%0d issue_left=%0d w_left=%0d w_count=%0d",
                 dut.state, dut.halted, command_valid, command_ready, command[7:0], completion_valid,
                 dut.lane_weights.weight_stream.state, dut.lane_weights.weight_reader.active, dut.lane_weights.weight_reader.issue_left,
                 w_left, w_count);
        $fatal(1, "AXI/GEMV watchdog expired");
    end
endmodule
