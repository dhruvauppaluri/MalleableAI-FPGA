`timescale 1ns/1ps

// Randomised unit test for seq_state_engine: appends and attention streams in
// FULL and WINDOW modes against a behavioural model, under random AXI and
// consumer backpressure, with unaligned bases, ring wrap-around, descriptor
// legality and AXI error injection.
module seq_state_engine_tb #(
    parameter integer HEAD_DIM = 8,
    parameter integer VLANES = 4,
    parameter integer DATA_BYTES = 32
);
    localparam integer ATT_LANES = VLANES < HEAD_DIM ? VLANES : HEAD_DIM;
    localparam integer MEM_WORDS = 1 << 16;
    localparam integer ADDR_BITS = 34;
    localparam integer POS_BITS = 24;
    localparam integer BW = DATA_BYTES / 4;

    reg clk = 0;
    always #5 clk = !clk;
    reg reset = 1;

    reg cfg_write = 0;
    reg [7:0] cfg_layer = 0, cfg_field = 0;
    reg [63:0] cfg_value = 0;
    wire cfg_legal;
    reg [7:0] query_layer = 0, query_head = 0;
    reg [POS_BITS-1:0] query_position = 0;
    wire [127:0] page_command=0;
    wire [7:0] query_sequence=0;
    wire page_start=0;
    wire page_legal;
    wire cfg_settling;
    wire append_legal, attend_legal;
    wire [POS_BITS-1:0] attend_positions;
    wire [15:0] layer_kv_words;
    wire [8:0] layer_head_dim;
    reg append_start = 0, attend_start = 0;
    reg [3:0] attend_more = 0;
    wire [POS_BITS-1:0] state_words;
    wire prefetch_start = 0, invalidate_start = 0;
    wire prefetch_legal;
    wire [31:0] invalidate_address = 0;
    wire [15:0] invalidate_words = 0;
    wire state_legal, state_in_ready;
    reg state_read_start = 0, state_write_start = 0, state_commit = 0, state_rollback = 0;
    reg state_in_valid = 0;
    reg [32*VLANES-1:0] state_in_data = 0;
    reg [15:0] append_key_source = 0, append_value_source = 0;
    wire busy, done, error;
    wire [15:0] scratch_address;
    reg [31:0] scratch_data;
    wire att_valid;
    wire [32*VLANES-1:0] att_data;
    reg att_ready = 0;

    wire [ADDR_BITS-1:0] m_axi_araddr, m_axi_awaddr;
    wire [7:0] m_axi_arlen, m_axi_awlen;
    wire [2:0] m_axi_arsize, m_axi_awsize;
    wire [1:0] m_axi_arburst, m_axi_awburst;
    wire m_axi_arvalid, m_axi_rready, m_axi_awvalid, m_axi_wvalid, m_axi_wlast, m_axi_bready;
    reg m_axi_arready = 0, m_axi_rvalid = 0, m_axi_rlast = 0, m_axi_awready = 0, m_axi_wready = 0, m_axi_bvalid = 0;
    reg [8*DATA_BYTES-1:0] m_axi_rdata = 0;
    wire [8*DATA_BYTES-1:0] m_axi_wdata;
    wire [DATA_BYTES-1:0] m_axi_wstrb;
    reg [1:0] m_axi_rresp = 0, m_axi_bresp = 0;

    seq_state_engine #(.DATA_BYTES(DATA_BYTES), .ADDR_BITS(ADDR_BITS), .POS_BITS(POS_BITS),
                       .LAYERS(8), .MAX_HEAD_DIM(HEAD_DIM), .VLANES(VLANES),
                       .ATT_LANES(ATT_LANES)) dut (.*);

    // ----- Memory and scratch -----
    reg [31:0] memory [0:MEM_WORDS-1];
    reg [31:0] scratch [0:4095];
    always @(posedge clk) scratch_data <= scratch[scratch_address[11:0]];

    reg [31:0] lfsr = 32'h1234abcd;
    always @(posedge clk) lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    integer stall_mode = 1;
    wire go0 = stall_mode == 0 || lfsr[0];
    wire go1 = stall_mode == 0 || lfsr[3];
    wire go2 = stall_mode == 0 || lfsr[7];
    integer read_fault_at = -1, write_fault_at = -1, read_beats = 0, write_beats = 0;

    // Read: one burst at a time, random stalls.
    reg [ADDR_BITS-1:0] r_address;
    reg [8:0] r_left = 0;
    integer w;
    always_comb begin
        m_axi_arready = r_left == 0 && go0;
        m_axi_rvalid = r_left != 0 && go1;
        m_axi_rlast = r_left == 1;
        m_axi_rresp = read_beats == read_fault_at ? 2'b10 : 2'b00;
        for (w = 0; w < BW; w = w + 1)
            m_axi_rdata[32*w +: 32] = memory[(r_address >> 2) + w];
    end
    always @(posedge clk) begin
        if (m_axi_arvalid && m_axi_arready) begin
            if (m_axi_arsize != $clog2(DATA_BYTES) || m_axi_arburst != 1 ||
                m_axi_araddr % DATA_BYTES != 0 ||
                (m_axi_araddr & 4095) + DATA_BYTES * (m_axi_arlen + 1) > 4096)
                $fatal(1, "invalid read burst");
            r_address <= m_axi_araddr;
            r_left <= m_axi_arlen + 1;
        end
        if (m_axi_rvalid && m_axi_rready) begin
            read_beats <= read_beats + 1;
            r_left <= r_left - 1;
            r_address <= r_address + DATA_BYTES;
        end
    end
    // Write: AW and W accepted independently; one beat per burst.
    reg aw_got = 0, w_got = 0, b_pending = 0;
    reg [ADDR_BITS-1:0] aw_address;
    reg [8*DATA_BYTES-1:0] w_data;
    reg [DATA_BYTES-1:0] w_strobe;
    integer b;
    always_comb begin
        m_axi_awready = !aw_got && !b_pending && go2;
        m_axi_wready = !w_got && !b_pending && go0;
        m_axi_bvalid = b_pending && go1;
        m_axi_bresp = write_beats - 1 == write_fault_at ? 2'b10 : 2'b00;
    end
    always @(posedge clk) begin
        if (m_axi_awvalid && m_axi_awready) begin
            if (m_axi_awlen != 0 || m_axi_awsize != $clog2(DATA_BYTES) || m_axi_awaddr % DATA_BYTES != 0)
                $fatal(1, "invalid write burst");
            aw_got <= 1;
            aw_address <= m_axi_awaddr;
        end
        if (m_axi_wvalid && m_axi_wready) begin
            if (!m_axi_wlast) $fatal(1, "WLAST low");
            w_got <= 1;
            w_data <= m_axi_wdata;
            w_strobe <= m_axi_wstrb;
        end
        if (aw_got && w_got && !b_pending) begin
            for (b = 0; b < BW; b = b + 1)
                if (w_strobe[4*b +: 4] == 4'hf)
                    memory[(aw_address >> 2) + b] <= w_data[32*b +: 32];
                else if (w_strobe[4*b +: 4] != 0)
                    $fatal(1, "partial word strobe");
            write_beats <= write_beats + 1;
            b_pending <= 1;
            aw_got <= 0;
            w_got <= 0;
        end
        if (m_axi_bvalid && m_axi_bready)
            b_pending <= 0;
    end

    // ----- Reference model -----
    integer heads [0:7], dims [0:7], modes [0:7], wlog [0:7], caps [0:7];
    integer kbase [0:7], vbase [0:7], stride [0:7];
    reg [31:0] model [0:MEM_WORDS-1];

    // Legality is valid from the second cycle an unpaged query is held still, and
    // the operands a start captures from the third.
    task automatic settle;
        begin
            @(negedge clk);
            @(negedge clk);
            #1;
        end
    endtask

    task automatic configure(input integer l, input integer field, input [63:0] value, input expect_legal);
        begin
            @(negedge clk);
            cfg_layer = l;
            cfg_field = field;
            cfg_value = value;
            #1;
            if (cfg_legal !== expect_legal)
                $fatal(1, "cfg legality layer %0d field %0d got %0d", l, field, cfg_legal);
            cfg_write = 1;
            @(negedge clk);
            cfg_write = 0;
            // The top holds command_ready low while a write is being applied.
            while (cfg_settling) @(negedge clk);
        end
    endtask

    task automatic setup_layer(input integer l, input integer h, input integer d, input integer m,
                               input integer wl, input integer cap, input integer kb, input integer vb,
                               input integer st);
        begin
            heads[l] = h; dims[l] = d; modes[l] = m; wlog[l] = wl; caps[l] = cap;
            kbase[l] = kb; vbase[l] = vb; stride[l] = st;
            configure(l, 0, kb, 1);
            configure(l, 1, vb, 1);
            configure(l, 2, st, 1);
            configure(l, 3, {35'd0, 5'(wl), 4'd0, 2'd0, 2'(m), 8'(d), 8'(h)}, 1);
            configure(l, 4, cap, 1);
        end
    endtask

    function automatic integer slot(input integer l, input integer p);
        slot = modes[l] == 1 ? p % (1 << wlog[l]) : p;
    endfunction

    task automatic wait_done(input expect_error);
        integer guard;
        begin
            guard = 0;
            while (!done) begin
                @(negedge clk);
                guard = guard + 1;
                if (guard > 200000) $fatal(1, "engine timeout");
            end
            if (error !== expect_error) $fatal(1, "engine error %0d expected %0d", error, expect_error);
            @(negedge clk);
        end
    endtask

    task automatic do_append(input integer l, input integer p, input expect_error);
        integer h, i, ks, vs;
        begin
            ks = $urandom % 1000;
            vs = 2000 + $urandom % 1000;
            for (i = 0; i < heads[l] * dims[l]; i = i + 1) begin
                scratch[ks + i] = $urandom;
                scratch[vs + i] = $urandom;
            end
            @(negedge clk);
            query_layer = l;
            query_position = p;
            settle();
            if (!append_legal) $fatal(1, "append unexpectedly illegal");
            append_key_source = ks;
            append_value_source = vs;
            append_start = 1;
            @(negedge clk);
            append_start = 0;
            wait_done(expect_error);
            if (!expect_error)
                for (h = 0; h < heads[l]; h = h + 1)
                    for (i = 0; i < dims[l]; i = i + 1) begin
                        model[(kbase[l] + h * stride[l] + slot(l, p) * dims[l] * 4) / 4 + i] = scratch[ks + h * dims[l] + i];
                        model[(vbase[l] + h * stride[l] + slot(l, p) * dims[l] * 4) / 4 + i] = scratch[vs + h * dims[l] + i];
                    end
        end
    endtask

    // Expected stream for (layer, head, count), compared as it arrives.
    task automatic do_attend(input integer l, input integer h, input integer count, input expect_error);
        integer n, first, j, i, got, expected_words, k, consumed;
        reg [31:0] expected [0:16383];
        begin
            n = modes[l] == 1 && count > caps[l] ? caps[l] : count;
            first = count - n;
            expected_words = 0;
            for (k = 0; k < 2; k = k + 1)
                for (j = first; j < count; j = j + 1)
                    for (i = 0; i < dims[l]; i = i + 1) begin
                        expected[expected_words] = model[((k ? vbase[l] : kbase[l]) + h * stride[l] +
                                                          slot(l, j) * dims[l] * 4) / 4 + i];
                        expected_words = expected_words + 1;
                    end
            @(negedge clk);
            query_layer = l;
            query_head = h;
            query_position = count;
            settle();
            if (!attend_legal) $fatal(1, "attend unexpectedly illegal");
            if (attend_positions != n) $fatal(1, "attend positions %0d expected %0d", attend_positions, n);
            attend_start = 1;
            @(negedge clk);
            attend_start = 0;
            consumed = 0;
            got = 0;
            while (!done) begin
                att_ready = stall_mode == 0 || lfsr[11];
                @(posedge clk);
                if (att_valid && att_ready) begin
                    for (i = 0; i < ATT_LANES; i = i + 1) begin
                        if (consumed + i >= expected_words) $fatal(1, "stream overrun");
                        if (att_data[32*i +: 32] !== expected[consumed + i])
                            $fatal(1, "stream word %0d got %h expected %h (layer %0d head %0d count %0d)",
                                   consumed + i, att_data[32*i +: 32], expected[consumed + i], l, h, count);
                    end
                    consumed = consumed + ATT_LANES;
                end
                @(negedge clk);
                att_ready = 0;
                got = got + 1;
                if (got > 400000) $fatal(1, "stream timeout");
            end
            if (error !== expect_error) $fatal(1, "attend error %0d expected %0d", error, expect_error);
            if (!expect_error && consumed != expected_words)
                $fatal(1, "stream delivered %0d of %0d words", consumed, expected_words);
            @(negedge clk);
        end
    endtask

    // ----- STATE slots -----
    task automatic state_pulse(input integer l, input integer which);
        begin
            @(negedge clk);
            query_layer = l;
            settle();
            if (!state_legal) $fatal(1, "STATE layer %0d not legal", l);
            case (which)
                0: state_commit = 1;
                1: state_rollback = 1;
            endcase
            @(negedge clk);
            state_commit = 0;
            state_rollback = 0;
        end
    endtask

    task automatic state_write(input integer l, input integer seed);
        integer k, i, guard;
        begin
            @(negedge clk);
            query_layer = l;
            settle();
            if (!state_legal) $fatal(1, "STATE layer %0d not legal", l);
            state_write_start = 1;
            @(negedge clk);
            state_write_start = 0;
            k = 0;
            guard = 0;
            while (!done) begin
                state_in_valid = k < caps[l] && (stall_mode == 0 || lfsr[13]);
                for (i = 0; i < ATT_LANES; i = i + 1)
                    state_in_data[32*i +: 32] = 32'h5000_0000 + seed * 4096 + k + i;
                @(posedge clk);
                if (state_in_valid && state_in_ready) k = k + ATT_LANES;
                @(negedge clk);
                state_in_valid = 0;
                guard = guard + 1;
                if (guard > 100000) $fatal(1, "STATE write timeout");
            end
            if (error || k != caps[l]) $fatal(1, "STATE write took %0d of %0d words", k, caps[l]);
            @(negedge clk);
        end
    endtask

    task automatic state_read(input integer l, input integer seed);
        integer k, i, guard;
        begin
            @(negedge clk);
            query_layer = l;
            settle();
            state_read_start = 1;
            @(negedge clk);
            state_read_start = 0;
            k = 0;
            guard = 0;
            while (!done) begin
                att_ready = stall_mode == 0 || lfsr[11];
                @(posedge clk);
                if (att_valid && att_ready) begin
                    for (i = 0; i < ATT_LANES; i = i + 1)
                        if (att_data[32*i +: 32] !== 32'h5000_0000 + seed * 4096 + k + i)
                            $fatal(1, "STATE read word %0d got %h expected seed %0d", k + i, att_data[32*i +: 32], seed);
                    k = k + ATT_LANES;
                end
                @(negedge clk);
                att_ready = 0;
                guard = guard + 1;
                if (guard > 100000) $fatal(1, "STATE read timeout");
            end
            if (error || k != caps[l]) $fatal(1, "STATE read delivered %0d of %0d words", k, caps[l]);
            @(negedge clk);
        end
    endtask

    integer t, p, l, h, mode_pass, ops, i;
    initial begin
        for (i = 0; i < MEM_WORDS; i = i + 1) begin
            memory[i] = 32'hdead0000 ^ i;
            model[i] = 32'hdead0000 ^ i;
        end
        void'($value$plusargs("stall_mode=%d", stall_mode));
        repeat (3) @(negedge clk);
        reset = 0;

        // Descriptor legality.
        configure(0, 0, 64'h3, 0);                       // unaligned base
        configure(0, 0, 64'h4_0000_0000, 0);              // beyond ADDR_BITS
        configure(9, 0, 64'h100, 0);                     // layer beyond LAYERS
        configure(0, 3, {35'd0, 5'd0, 4'd0, 2'd0, 2'd0, 8'(HEAD_DIM + 1), 8'd2}, 0);   // head dim too large
        configure(0, 3, {35'd0, 5'd0, 4'd1, 2'd0, 2'd0, 8'(HEAD_DIM), 8'd2}, 0);       // unknown format
        configure(0, 9, 64'h0, 0);                       // unknown field
        configure(0, 4, 64'h0, 0);                       // zero capacity
        @(negedge clk);
        query_layer = 0;
        query_position = 1;
        settle();
        if (attend_legal || append_legal) $fatal(1, "unconfigured layer accepted");

        // Layer 0: FULL, 3 heads, unaligned bases. Layer 1: WINDOW of 8, 2 heads.
        // Layer 2: FULL, one head, head dim ATT_LANES.
        setup_layer(0, 3, HEAD_DIM, 0, 0, 40, 32'h1004, 32'h6008, 40 * HEAD_DIM * 4 + 4);
        setup_layer(1, 2, HEAD_DIM, 1, 3, 8, 32'h10000, 32'h12014, 8 * HEAD_DIM * 4 + 12);
        setup_layer(2, 1, ATT_LANES, 0, 0, 64, 32'h20020, 32'h24004, 64 * ATT_LANES * 4);
        // Layer 3: WINDOW of 5 positions in a ring of 16 slots (window < ring).
        setup_layer(3, 2, HEAD_DIM, 1, 4, 5, 32'h30000, 32'h34000, 16 * HEAD_DIM * 4);
        @(negedge clk);
        query_layer = 0;
        query_position = 40;
        settle();
        if (append_legal) $fatal(1, "append beyond capacity accepted");
        query_position = 41;
        settle();
        if (attend_legal) $fatal(1, "attend beyond capacity accepted");
        query_position = 0;
        settle();
        if (attend_legal) $fatal(1, "empty attend accepted");
        query_position = 5;
        query_head = 3;
        settle();
        if (attend_legal) $fatal(1, "attend head beyond kv heads accepted");
        query_head = 0;

        ops = 0;
        for (p = 0; p < 20; p = p + 1)
            for (l = 0; l < 4; l = l + 1) begin
                do_append(l, p, 0);
                for (h = 0; h < heads[l]; h = h + 1)
                    do_attend(l, h, p + 1, 0);
                ops = ops + 1 + heads[l];
            end
        for (i = 0; i < MEM_WORDS; i = i + 1)
            if (memory[i] !== model[i])
                $fatal(1, "memory word %0d got %h expected %h", i, memory[i], model[i]);

        // STATE: two copies, commit and rollback. Layer 4 has 24 words per slot.
        setup_layer(4, 1, ATT_LANES, 2, 0, 24, 32'h38000, 0, 128);
        @(negedge clk);
        query_layer = 4;
        query_position = 1;
        settle();
        if (append_legal || attend_legal) $fatal(1, "STATE layer accepted append/attend");
        setup_layer(5, 1, ATT_LANES, 2, 0, 24, 32'h38004, 0, 128);      // unaligned slot
        @(negedge clk);
        query_layer = 5;
        settle();
        if (state_legal) $fatal(1, "unaligned STATE slot accepted");
        state_write(4, 1);
        state_pulse(4, 0);                // commit A
        state_read(4, 1);
        state_write(4, 2);
        state_read(4, 1);                 // B is not committed yet
        state_pulse(4, 1);                // roll B back
        state_pulse(4, 0);                // nothing to commit
        state_read(4, 1);
        state_write(4, 3);
        state_pulse(4, 0);                // commit C
        state_read(4, 3);
        state_write(4, 4);
        state_pulse(4, 0);                // commit D (the copies alternate)
        state_read(4, 4);

        // Error injection: a write error fails the append; a read error the attend.
        write_fault_at = write_beats;
        do_append(0, 20, 1);
        write_fault_at = -1;
        read_fault_at = read_beats + 2;
        do_attend(0, 1, 20, 1);
        read_fault_at = -1;
        // The engine recovers for the next command after an error.
        do_append(2, 20, 0);
        do_attend(2, 0, 21, 0);

        $display("PASS: seq_state_engine %0d commands (FULL, WINDOW wrap, STATE commit/rollback, unaligned, errors) head_dim=%0d lanes=%0d bus_bytes=%0d stall_mode=%0d",
                 ops + 4, HEAD_DIM, ATT_LANES, DATA_BYTES, stall_mode);
        $finish;
    end
endmodule
