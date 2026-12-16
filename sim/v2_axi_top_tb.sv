`timescale 1ns/1ps
module v2_axi_top_tb #(
    parameter integer SCRATCH_WORDS = 256,
    parameter integer HEAD_DIM = 4,
    parameter integer AXI_WORDS = 8192,
    parameter integer PROGRAM_WORDS = 2048,
    parameter integer CHECK_WORDS = 4096,
    parameter integer WATCHDOG_NS = 2000000,
    parameter integer VECTOR_LANES = 4,
    parameter integer LEGACY_OPS = 1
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
    localparam integer STREAM_BYTES = 32;
    localparam integer STREAM_WORDS = STREAM_BYTES / 4;
    wire [31:0] w_axi_araddr;
    wire [7:0] w_axi_arlen;
    wire [2:0] w_axi_arsize;
    wire [1:0] w_axi_arburst;
    wire w_axi_arvalid;
    wire w_axi_arready;
    reg [8*STREAM_BYTES-1:0] w_axi_rdata;
    wire [1:0] w_axi_rresp;
    wire w_axi_rlast;
    wire w_axi_rvalid;
    wire w_axi_rready;
    // Sequence-state port (wide, 34-bit addresses).
    wire [33:0] s_axi_araddr, s_axi_awaddr;
    wire [7:0] s_axi_arlen, s_axi_awlen;
    wire [2:0] s_axi_arsize, s_axi_awsize;
    wire [1:0] s_axi_arburst, s_axi_awburst;
    wire s_axi_arvalid, s_axi_rready, s_axi_awvalid, s_axi_wlast, s_axi_wvalid, s_axi_bready;
    wire s_axi_arready, s_axi_rlast, s_axi_rvalid, s_axi_awready, s_axi_wready, s_axi_bvalid;
    reg [8*STREAM_BYTES-1:0] s_axi_rdata;
    wire [8*STREAM_BYTES-1:0] s_axi_wdata;
    wire [STREAM_BYTES-1:0] s_axi_wstrb;
    wire [1:0] s_axi_rresp, s_axi_bresp;
    v2_axi_top #(.LANES(16), .MATRIX_COLUMNS(8), .LOCAL_WORDS(SCRATCH_WORDS), .HEAD_DIM(HEAD_DIM),
                 .STREAM_BYTES(STREAM_BYTES), .STREAM_TOKENS(4), .STREAM_MAX_COLUMNS(4096),
                 .STREAM_OUTSTANDING(4), .VECTOR_LANES(VECTOR_LANES), .LEGACY_OPS(LEGACY_OPS)) dut (.*);

    reg [127:0] program_words [0:40];
    reg [31:0] memory [0:AXI_WORDS-1];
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
    reg read_fault = 0, write_fault = 0;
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
    assign m_axi_rdata = memory[read_address >> 2];
    assign m_axi_rlast = read_left == 1;
    assign m_axi_rresp = read_fault ? 2'b10 : 2'b00;
    // Accept AW only with WVALID to exercise independent channel generation.
    assign m_axi_awready = write_left == 0 && !pending_write_response &&
                           m_axi_wvalid && (stall_mode == 0 || entropy[2]);
    assign m_axi_wready = write_left != 0 && (stall_mode == 0 || entropy[3]);
    assign m_axi_bvalid = pending_write_response && (stall_mode == 0 || entropy[4]);
    assign m_axi_bresp = write_fault ? 2'b10 : 2'b00;

    // Wide weight port: up to 8 queued bursts, fixed request-to-data latency,
    // independent LFSR stalls, burst and alignment checks, optional fault.
    localparam integer W_QUEUE = 8;
    reg [31:0] w_queue_address [0:W_QUEUE-1];
    reg [8:0] w_queue_beats [0:W_QUEUE-1];
    integer w_queue_ready_cycle [0:W_QUEUE-1];
    integer w_head = 0, w_tail = 0, w_count = 0;
    reg [31:0] w_address;
    reg [8:0] w_left = 0;
    integer w_latency = 12;
    reg [31:0] w_entropy = 32'h6d2b79f5;
    integer w_beats = 0, w_bursts = 0, w_max_outstanding = 0, w_fault_beat = -1;
    wire w_stall = stall_mode != 0 && !w_entropy[3] && (stall_mode != 3 || congested);
    assign w_axi_arready = w_count < W_QUEUE && (stall_mode == 0 || w_entropy[0]);
    assign w_axi_rvalid = w_left != 0 && !w_stall;
    assign w_axi_rlast = w_left == 1;
    assign w_axi_rresp = w_beats == w_fault_beat ? 2'b10 : 2'b00;
    integer w_lane;
    always @* begin
        for (w_lane = 0; w_lane < STREAM_WORDS; w_lane = w_lane + 1)
            w_axi_rdata[32*w_lane +: 32] = memory[(w_address >> 2) + w_lane];
    end
    wire w_push = w_axi_arvalid && w_axi_arready;
    wire w_beat = w_axi_rvalid && w_axi_rready;
    wire w_load = (w_left == 0 || (w_left == 1 && w_beat)) && w_count != 0 &&
                  cycle >= w_queue_ready_cycle[w_head];
    reg w_ar_waiting = 0;
    reg [39:0] w_ar_held;
    always @(posedge clk) begin
        // AXI: once ARVALID is high it holds, with stable ARADDR/ARLEN, until ARREADY.
        if (!reset && w_ar_waiting && (!w_axi_arvalid || {w_axi_araddr, w_axi_arlen} != w_ar_held))
            $fatal(1, "wide ARVALID dropped or changed before ARREADY");
        w_ar_waiting <= !reset && w_axi_arvalid && !w_axi_arready;
        w_ar_held <= {w_axi_araddr, w_axi_arlen};
        w_entropy <= {w_entropy[30:0], w_entropy[31] ^ w_entropy[21] ^ w_entropy[1] ^ w_entropy[0]};
        if (w_push) begin
            if (w_axi_arsize != $clog2(STREAM_BYTES) || w_axi_arburst != 1 ||
                w_axi_araddr % STREAM_BYTES != 0 ||
                (w_axi_araddr & 4095) + STREAM_BYTES * (int'(w_axi_arlen) + 1) > 4096)
                $fatal(1, "invalid wide read burst");
            w_queue_address[w_tail] <= w_axi_araddr;
            w_queue_beats[w_tail] <= {1'b0, w_axi_arlen} + 1'b1;
            w_queue_ready_cycle[w_tail] <= cycle + w_latency;
            w_tail <= (w_tail + 1) % W_QUEUE;
            w_bursts <= w_bursts + 1;
            if (w_count + 1 + (w_left != 0) > w_max_outstanding)
                w_max_outstanding <= w_count + 1 + (w_left != 0);
        end
        if (w_beat)
            w_beats <= w_beats + 1;
        if (w_load) begin
            w_address <= w_queue_address[w_head];
            w_left <= w_queue_beats[w_head];
            w_head <= (w_head + 1) % W_QUEUE;
        end else if (w_beat) begin
            w_left <= w_left - 1'b1;
            w_address <= w_address + STREAM_BYTES;
        end
        w_count <= w_count + (w_push ? 1 : 0) - (w_load ? 1 : 0);
        if (reset) begin
            w_head <= 0;
            w_tail <= 0;
            w_count <= 0;
            w_left <= 0;
        end
    end


    // Sequence-state port: queued reads with fixed latency and LFSR stalls
    // (like the weight port), and writes with per-word strobes.
    reg [31:0] s_queue_address [0:W_QUEUE-1];
    reg [8:0] s_queue_beats [0:W_QUEUE-1];
    integer s_queue_ready_cycle [0:W_QUEUE-1];
    integer s_head = 0, s_tail = 0, s_count = 0;
    reg [31:0] s_address;
    reg [8:0] s_left = 0;
    reg [31:0] s_entropy = 32'h2545f491;
    integer s_beats = 0, s_write_beats = 0, s_fault_beat = -1;
    wire s_stall = stall_mode != 0 && !s_entropy[5] && (stall_mode != 3 || congested);
    assign s_axi_arready = s_count < W_QUEUE && (stall_mode == 0 || s_entropy[1]);
    assign s_axi_rvalid = s_left != 0 && !s_stall;
    assign s_axi_rlast = s_left == 1;
    assign s_axi_rresp = s_beats == s_fault_beat ? 2'b10 : 2'b00;
    integer s_lane;
    always @* begin
        for (s_lane = 0; s_lane < STREAM_WORDS; s_lane = s_lane + 1)
            s_axi_rdata[32*s_lane +: 32] = memory[(s_address >> 2) + s_lane];
    end
    wire s_push = s_axi_arvalid && s_axi_arready;
    wire s_beat = s_axi_rvalid && s_axi_rready;
    wire s_load = (s_left == 0 || (s_left == 1 && s_beat)) && s_count != 0 &&
                  cycle >= s_queue_ready_cycle[s_head];
    reg s_aw_held = 0, s_w_held = 0, s_b_pending = 0;
    reg [31:0] s_aw_address;
    reg [8:0] s_aw_left = 0;
    assign s_axi_awready = !s_aw_held && !s_b_pending && (stall_mode == 0 || s_entropy[2]);
    assign s_axi_wready = s_aw_held && s_aw_left != 0 && (stall_mode == 0 || s_entropy[3]);
    assign s_axi_bvalid = s_b_pending && (stall_mode == 0 || s_entropy[4]);
    assign s_axi_bresp = 2'b00;
    integer s_word;
    always @(posedge clk) begin
        s_entropy <= {s_entropy[30:0], s_entropy[31] ^ s_entropy[21] ^ s_entropy[1] ^ s_entropy[0]};
        if (s_push) begin
            if (s_axi_arsize != $clog2(STREAM_BYTES) || s_axi_arburst != 1 ||
                s_axi_araddr % STREAM_BYTES != 0 || s_axi_araddr >= 4 * AXI_WORDS ||
                (s_axi_araddr & 4095) + STREAM_BYTES * (int'(s_axi_arlen) + 1) > 4096)
                $fatal(1, "invalid sequence-state read burst");
            s_queue_address[s_tail] <= s_axi_araddr[31:0];
            s_queue_beats[s_tail] <= {1'b0, s_axi_arlen} + 1'b1;
            s_queue_ready_cycle[s_tail] <= cycle + w_latency;
            s_tail <= (s_tail + 1) % W_QUEUE;
        end
        if (s_beat)
            s_beats <= s_beats + 1;
        if (s_load) begin
            s_address <= s_queue_address[s_head];
            s_left <= s_queue_beats[s_head];
            s_head <= (s_head + 1) % W_QUEUE;
        end else if (s_beat) begin
            s_left <= s_left - 1'b1;
            s_address <= s_address + STREAM_BYTES;
        end
        s_count <= s_count + (s_push ? 1 : 0) - (s_load ? 1 : 0);
        if (s_axi_awvalid && s_axi_awready) begin
            if (s_axi_awsize != $clog2(STREAM_BYTES) || s_axi_awburst != 1 ||
                s_axi_awaddr % STREAM_BYTES != 0 || s_axi_awaddr >= 4 * AXI_WORDS ||
                (s_axi_awaddr & 4095) + STREAM_BYTES * (int'(s_axi_awlen) + 1) > 4096)
                $fatal(1, "invalid sequence-state write burst");
            s_aw_held <= 1;
            s_aw_address <= s_axi_awaddr[31:0];
            s_aw_left <= {1'b0, s_axi_awlen} + 1'b1;
        end
        if (s_axi_wvalid && s_axi_wready) begin
            if (s_axi_wlast != (s_aw_left == 1))
                $fatal(1, "invalid sequence-state WLAST");
            for (s_word = 0; s_word < STREAM_WORDS; s_word = s_word + 1)
                if (s_axi_wstrb[4*s_word +: 4] == 4'hf)
                    memory[(s_aw_address >> 2) + s_word] <= s_axi_wdata[32*s_word +: 32];
                else if (s_axi_wstrb[4*s_word +: 4] != 4'h0)
                    $fatal(1, "partial-word sequence-state strobe");
            s_write_beats <= s_write_beats + 1;
            s_aw_address <= s_aw_address + STREAM_BYTES;
            s_aw_left <= s_aw_left - 1'b1;
            if (s_axi_wlast) begin
                s_aw_held <= 0;
                s_b_pending <= 1;
            end
        end
        if (s_axi_bvalid && s_axi_bready)
            s_b_pending <= 0;
        if (reset) begin
            s_head <= 0;
            s_tail <= 0;
            s_count <= 0;
            s_left <= 0;
            s_aw_held <= 0;
            s_aw_left <= 0;
            s_b_pending <= 0;
        end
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

    task automatic run_decoder;
        integer num_steps, step_cycle, step_reads, step_writes, word_address, j;
        integer issued, completed, tag, step_overlap, stall_cycles, conflict_cycles;
        reg epoch_pending;
        reg [255:0] pending;
        reg [7:0] pending_opcode [0:255];
        begin
            $readmemh({decoder_path, ".sizes"}, decoder_sizes);
            if (decoder_sizes[0] > PROGRAM_WORDS || decoder_sizes[1] > AXI_WORDS ||
                decoder_sizes[2] > CHECK_WORDS || decoder_sizes[3] > SCRATCH_WORDS)
                $fatal(1, "decoder fixture exceeds testbench capacity");
            $readmemh({decoder_path, ".commands"}, decoder_program, 0, decoder_sizes[0] - 1);
            $readmemh({decoder_path, ".memory"}, memory, 0, decoder_sizes[1] - 1);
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
                command_valid = issued < decoder_sizes[0];
                if (command_valid)
                    command = decoder_program[issued];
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
            for (j = 0; j < decoder_sizes[2]; j = j + 1) begin
                word_address = decoder_checks[j][63:32];
                if (memory[word_address] !== decoder_checks[j][31:0])
                    $fatal(1, "decoder word %0d at AXI byte address %0d got %h expected %h",
                           j, 4*word_address, memory[word_address], decoder_checks[j][31:0]);
            end
            if ($value$plusargs("result=%s", result_path))
                $writememh(result_path, memory, 0, decoder_sizes[1] - 1);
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
            if (w_count != 0 || w_left != 0 || dut.weight_reader.outstanding != 0)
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
        integer i;
        begin
            if (HEAD_DIM != 8 || SCRATCH_WORDS < 4353)
                $fatal(1, "arith fault runner requires head dimension 8 and 4353 scratch words");
            // ---- RMS: element 4 overflows INT32 after scaling ----
            for (i = 0; i < 8; i = i + 1) begin
                memory[i] = (i == 4) ? 32'd100000 : 32'd1;
                memory[8 + i] = (i == 4) ? 32'd1073741824 : 32'd1048576;
                memory[20 + i] = 32'hdeadbeef;
            end
            memory[16] = 32'd0;
            reset_test();
            run_command({48'd0, 16'd16, 16'd0, 32'd0, 8'h5a, 8'd2}, 0);         // values+gains
            run_command({48'd0, 16'd1, 16'd16, 32'd64, 8'h5a, 8'd2}, 0);         // epsilon
            run_command({48'd0, 16'd8, 16'd24, 32'd80, 8'h5a, 8'd2}, 0);         // sentinels
            run_command(scaled_descriptor(7, 12, 0, 24, 8, 8, 16, 0), 1);
            for (i = 0; i < 4; i = i + 1)
                if (dut.scratch_ram.peek(24 + i) !== 32'd30)
                    $fatal(1, "RMS element %0d before the fault was not written correctly: %0d", i, dut.scratch_ram.peek(24 + i));
            for (i = 4; i < 8; i = i + 1)
                if (dut.scratch_ram.peek(24 + i) !== 32'hdeadbeef)
                    $fatal(1, "RMS element %0d at or after the fault was written", i);
            if (command_ready)
                $fatal(1, "RMS fault did not halt the device");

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
            $display("PASS: pipelined RMS and SwiGLU faults keep earlier elements, drop later ones, and halt");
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
        if ($test$plusargs("seq_directed")) begin
            run_seq_directed();
            $finish;
        end
        if ($test$plusargs("stream_directed")) begin
            run_stream_directed();
            wait (1'b0);
        end
        if ($test$plusargs("arith_faults")) begin
            run_arith_faults();
            $finish;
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
        $display("watchdog: state=%0d halted=%0d command_valid=%0d ready=%0d opcode=%0d completion=%0d stream_state=%0d reader_active=%0d issue_left=%0d fifo=%0d outstanding=%0d w_left=%0d w_count=%0d",
                 dut.state, dut.halted, command_valid, command_ready, command[7:0], completion_valid,
                 dut.weight_stream.state, dut.weight_reader.active, dut.weight_reader.issue_left,
                 dut.weight_reader.count, dut.weight_reader.outstanding, w_left, w_count);
        $fatal(1, "AXI/GEMV watchdog expired");
    end
endmodule
