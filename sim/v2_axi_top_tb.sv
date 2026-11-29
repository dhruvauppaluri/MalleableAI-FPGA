`timescale 1ns/1ps
module v2_axi_top_tb;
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
    v2_axi_top #(.LANES(16), .MATRIX_COLUMNS(8)) dut (.*);

    reg [127:0] program_words [0:32];
    reg [31:0] memory [0:3071];
    reg [31:0] entropy = 32'h100c080b;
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

    assign m_axi_arready = read_left == 0 && entropy[0];
    assign m_axi_rvalid = read_left != 0 && entropy[1];
    assign m_axi_rdata = memory[read_address >> 2];
    assign m_axi_rlast = read_left == 1;
    assign m_axi_rresp = read_fault ? 2'b10 : 2'b00;
    // Accept AW only with WVALID to exercise independent channel generation.
    assign m_axi_awready = write_left == 0 && !pending_write_response &&
                           m_axi_wvalid && entropy[2];
    assign m_axi_wready = write_left != 0 && entropy[3];
    assign m_axi_bvalid = pending_write_response && entropy[4];
    assign m_axi_bresp = write_fault ? 2'b10 : 2'b00;

    always @(posedge clk) begin
        cycle <= cycle + 1;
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

    initial begin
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
        for (i = 20; i < 33; i = i + 1)
            run_command(program_words[i], 0);
        if (memory['h1ffc >> 2] !== -32'sd60 || memory['h2000 >> 2] !== -32'sd45 ||
            memory['h2004 >> 2] !== -32'sd15 || memory['h2008 >> 2] !== -32'sd15 ||
            memory['h2200 >> 2] !== 32'd2 || memory['h2204 >> 2] !== 32'h00f8e9e2 ||
            memory['h2208 >> 2] !== -32'sd61)
            $fatal(1, "incorrect signed argmax or requantized projection chain");
        $display("PASS: compiler-lowered vocabulary, argmax and chained requantized GEMV");
        $finish;
    end

    initial begin
        #40000;
        $fatal(1, "AXI/GEMV watchdog expired");
    end
endmodule
