`timescale 1ns/1ps

// The whole F2 design short of vendor blocks, driven only the way a host can:
// registers over OCL, memory over PCIS. It loads a decoder fixture into HBM,
// feeds the commands through the ring, waits for the SYNC count, reads memory
// back and compares every checked word with the bit-exact reference.
//   +decoder=PREFIX  fixture files          +stall=0..2  HBM stalls
//   +aborts=N        N runs reset at random points before the complete run
//   +hbm_fault_port=P +hbm_fault_after=N  first run must report the bad beat
//   +timeline=FILE  one line a command: cycle of its dispatch, cycle its work ended, command word
//   +host=PREFIX     no fixture: obey PREFIX.in, answer on PREFIX.out (sim/f2_cosim.py)
module f2_core_tb #(
    parameter integer HEAD_DIM = 8,
    parameter integer STREAM_BYTES = 128,
    parameter integer SCRATCH_WORDS = 65536,
    parameter integer WORDS = 1 << 20,
    parameter integer PROGRAM_WORDS = 8192,
    parameter integer CHECK_WORDS = 131072,
    parameter integer RING_LG = 6,
    parameter integer KV8 = 0,
    parameter integer INPUTS = 2,
    parameter integer SIDES = 1,
    parameter integer BATCHED = 0,
    parameter integer PICK = 0
);
    localparam integer PORTS = 32, SLOTS = 1 << RING_LG;
    reg clk = 0;
    always #2 clk = !clk;
    reg reset = 1, hbm_ready = 0;
    reg [1:0] stall = 1;
    integer cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;

    reg [31:0] ocl_awaddr = 0, ocl_wdata = 0, ocl_araddr = 0;
    wire [3:0] ocl_wstrb = 4'hf;
    reg ocl_awvalid = 0, ocl_wvalid = 0, ocl_bready = 0, ocl_arvalid = 0, ocl_rready = 0;
    wire ocl_awready, ocl_wready, ocl_bvalid, ocl_arready, ocl_rvalid;
    wire [31:0] ocl_rdata;
    wire [1:0] ocl_bresp, ocl_rresp;
    reg [15:0] pcis_awid = 0, pcis_arid = 0;
    reg [63:0] pcis_awaddr = 0, pcis_araddr = 0, pcis_wstrb = 0;
    reg [7:0] pcis_awlen = 0, pcis_arlen = 0;
    reg [511:0] pcis_wdata = 0;
    reg pcis_awvalid = 0, pcis_wlast = 0, pcis_wvalid = 0, pcis_bready = 1, pcis_arvalid = 0, pcis_rready = 0;
    wire pcis_awready, pcis_wready, pcis_bvalid, pcis_arready, pcis_rlast, pcis_rvalid;
    wire [15:0] pcis_bid, pcis_rid;
    wire [1:0] pcis_bresp, pcis_rresp;
    wire [511:0] pcis_rdata;
    wire [PORTS*34-1:0] hbm_araddr, hbm_awaddr;
    wire [PORTS*4-1:0] hbm_arlen, hbm_awlen;
    wire [PORTS-1:0] hbm_arid, hbm_rid, hbm_arvalid, hbm_arready, hbm_rlast, hbm_rvalid, hbm_rready;
    wire [PORTS-1:0] hbm_awvalid, hbm_awready, hbm_wlast, hbm_wvalid, hbm_wready, hbm_bvalid, hbm_bready;
    wire [PORTS*256-1:0] hbm_rdata, hbm_wdata;
    wire [PORTS*32-1:0] hbm_wstrb;
    wire [PORTS*2-1:0] hbm_rresp, hbm_bresp;

    f2_core #(.HEAD_DIM(HEAD_DIM), .STREAM_BYTES(STREAM_BYTES), .LOCAL_WORDS(SCRATCH_WORDS),
              .RING_LG(RING_LG), .KV8(KV8), .INPUTS(INPUTS), .SIDES(SIDES), .BATCHED(BATCHED), .PICK(PICK)) dut (.*);
    hbm_axi3_model #(.PORTS(PORTS), .WORDS(WORDS), .LANE_SPACING(4)) hbm (
        .clk(clk), .reset(reset || !hbm_ready), .stall(stall),
        .arid(hbm_arid), .rid(hbm_rid), .araddr(hbm_araddr), .arlen(hbm_arlen), .arvalid(hbm_arvalid), .arready(hbm_arready), .rdata(hbm_rdata),
        .rresp(hbm_rresp), .rlast(hbm_rlast), .rvalid(hbm_rvalid), .rready(hbm_rready), .awaddr(hbm_awaddr),
        .awlen(hbm_awlen), .awvalid(hbm_awvalid), .awready(hbm_awready), .wdata(hbm_wdata), .wstrb(hbm_wstrb),
        .wlast(hbm_wlast), .wvalid(hbm_wvalid), .wready(hbm_wready), .bresp(hbm_bresp), .bvalid(hbm_bvalid),
        .bready(hbm_bready));

    // ----- Host accesses -----
    task automatic ocl_write(input [31:0] address, input [31:0] data);
        begin
            @(negedge clk);
            ocl_awaddr = address; ocl_wdata = data; ocl_awvalid = 1; ocl_wvalid = 1; ocl_bready = 1;
            do @(posedge clk); while (!(ocl_awready && ocl_wready));
            @(negedge clk) ocl_awvalid = 0; ocl_wvalid = 0;
            while (!ocl_bvalid) @(negedge clk);
            @(negedge clk) ocl_bready = 0;
        end
    endtask
    task automatic ocl_read(input [31:0] address, output [31:0] data);
        begin
            @(negedge clk);
            ocl_araddr = address; ocl_arvalid = 1; ocl_rready = 1;
            do @(posedge clk); while (!ocl_arready);
            @(negedge clk) ocl_arvalid = 0;
            while (!ocl_rvalid) @(negedge clk);
            data = ocl_rdata;
            @(negedge clk) ocl_rready = 0;
        end
    endtask
    task automatic ocl_read64(input [31:0] address, output [63:0] data);
        begin
            ocl_read(address, data[31:0]);
            ocl_read(address + 4, data[63:32]);
        end
    endtask

    integer sent = 0, answered = 0;
    always @(posedge clk) if (!reset && pcis_bvalid && pcis_bready) begin
        if (pcis_bresp !== 0 || pcis_bid !== answered[15:0]) $fatal(1, "PCIS write response");
        answered = answered + 1;
    end
    reg [511:0] line [0:63];
    reg [63:0] strobe [0:63];
    initial for (int n = 0; n < 64; n = n + 1) strobe[n] = '1;
    // One burst of `beats` from line[], address 64-byte aligned.
    task automatic pcis_write(input [63:0] address, input integer beats);
        integer b;
        begin
            @(negedge clk);
            pcis_awaddr = address; pcis_awlen = beats - 1; pcis_awid = sent[15:0]; pcis_awvalid = 1;
            sent = sent + 1;
            do @(posedge clk); while (!pcis_awready);
            @(negedge clk) pcis_awvalid = 0;
            for (b = 0; b < beats; b = b + 1) begin
                pcis_wdata = line[b]; pcis_wstrb = strobe[b]; pcis_wlast = b == beats - 1; pcis_wvalid = 1;
                do @(posedge clk); while (!pcis_wready);
                @(negedge clk);
            end
            pcis_wvalid = 0;
        end
    endtask
    task automatic pcis_settle;
        while (answered != sent) @(posedge clk);
    endtask
    task automatic pcis_read(input [63:0] address, input integer beats);
        integer b;
        begin
            @(negedge clk);
            pcis_araddr = address; pcis_arlen = beats - 1; pcis_arid = address[27:12]; pcis_arvalid = 1;
            do @(posedge clk); while (!pcis_arready);
            @(negedge clk) pcis_arvalid = 0; pcis_rready = 1;
            for (b = 0; b < beats; b = b + 1) begin
                do @(posedge clk); while (!pcis_rvalid);
                if (pcis_rresp !== 0 || pcis_rid !== address[27:12] || pcis_rlast !== (b == beats - 1))
                    $fatal(1, "PCIS read beat %0d", b);
                line[b] = pcis_rdata;
            end
            @(negedge clk) pcis_rready = 0;
        end
    endtask

    // ----- Fixture -----
    string prefix;
    reg [31:0] sizes [0:3];
    reg [31:0] image [0:WORDS-1];
    reg [127:0] program_words [0:PROGRAM_WORDS-1];
    reg [63:0] checks [0:CHECK_WORDS-1];
    integer commands, words, check_count, syncs, ring_base, spare;
    task automatic need(input string suffix);
        integer handle;
        begin
            handle = $fopen({prefix, suffix}, "r");
            if (!handle) $fatal(1, "missing fixture %s%s", prefix, suffix);
            $fclose(handle);
        end
    endtask
    task automatic load_memory;
        integer w, b, k;
        begin
            for (w = 0; w < words; w = w + 1024) begin
                for (b = 0; b < 64; b = b + 1)
                    for (k = 0; k < 16; k = k + 1)
                        line[b][32*k +: 32] = w + 16*b + k < words ? image[w + 16*b + k] : 0;
                pcis_write(4 * w, 64);
            end
            pcis_settle();
        end
    endtask

    // ----- Timeline -----
    string timeline_path;
    integer timeline = 0, line_start = 0, line_beats = 0;
    reg line_open = 0;
    reg [127:0] line_command;
    initial if ($value$plusargs("timeline=%s", timeline_path)) timeline = $fopen(timeline_path, "w");
    always @(posedge clk) if (timeline != 0 && !reset) begin
        if (dut.core.weight_beats_now != 0) line_beats = line_beats + 1;
        if (line_open && dut.core.state == 0) begin
            $fdisplay(timeline, "%0d %0d %0d %032x", line_start, cycle, line_beats, line_command);
            line_open = 0;
        end
        if (dut.core.dispatch) begin
            line_open = 1; line_start = cycle; line_beats = 0; line_command = dut.core.cmd;
        end
    end

    // ----- One run -----
    reg [31:0] value, consumer;
    integer producer, issued;
    // The producer cursor moves only after the commands are written and answered.
    task automatic publish;
        integer room, slot, n;
        begin
            ocl_read(32'h02c, consumer);
            room = SLOTS - ((producer - consumer) & (2 * SLOTS - 1));
            n = 0;
            while (room > 0 && issued < commands) begin
                // Two slots per 64-byte beat; write the untouched half with strobes off.
                slot = producer % SLOTS;
                @(negedge clk);
                pcis_awaddr = ring_base + 32 * slot; pcis_awlen = 0; pcis_awid = sent[15:0]; pcis_awvalid = 1;
                sent = sent + 1;
                do @(posedge clk); while (!pcis_awready);
                @(negedge clk) pcis_awvalid = 0;
                pcis_wdata = slot[0] ? {128'd0, program_words[issued], 256'd0} : {256'd0, 128'd0, program_words[issued]};
                pcis_wstrb = slot[0] ? 64'hffffffff00000000 : 64'h00000000ffffffff;
                pcis_wlast = 1; pcis_wvalid = 1;
                do @(posedge clk); while (!pcis_wready);
                @(negedge clk) pcis_wvalid = 0;
                issued = issued + 1;
                producer = (producer + 1) % (2 * SLOTS);
                room = room - 1;
                n = n + 1;
            end
            pcis_settle();
            if (n != 0) ocl_write(32'h028, producer);
        end
    endtask
    task automatic start;
        integer tries;
        begin
            ocl_write(32'h020, ring_base);
            ocl_write(32'h024, 0);
            ocl_write(32'h014, 0);
            tries = 0;
            do begin ocl_read(32'h018, value); tries = tries + 1; end while (value[1] && tries < 100);
            if (value !== 32'h1) $fatal(1, "status after start %h", value);
            producer = 0;
            issued = 0;
        end
    endtask
    task automatic stop_core;
        integer tries;
        begin
            ocl_write(32'h014, 1);
            tries = 0;
            do begin ocl_read(32'h018, value); tries = tries + 1; end while (!value[1] && tries < 2000);
            if (!value[1]) $fatal(1, "core reset never took effect, status %h", value);
            if (value[6:2] !== 0) $fatal(1, "status in reset %h", value);
        end
    endtask

    // ----- Operations from a host program -----
    //   w OFFSET VALUE | r OFFSET | t CYCLES | q
    //   W ADDRESS BEATS, then BEATS lines of DATA STROBES | R ADDRESS BEATS
    task automatic serve(input string path);
        integer from_host, to_host, n, b;
        string op;
        reg [63:0] a, v;
        begin
            from_host = $fopen({path, ".in"}, "r");
            to_host = $fopen({path, ".out"}, "w");
            if (!from_host || !to_host) $fatal(1, "cannot open host pipes");
            forever begin
                if ($fscanf(from_host, "%s", op) != 1) $fatal(1, "host closed the pipe");
                n = 1;
                case (op)
                    "w": begin n = $fscanf(from_host, "%h %h", a, v); ocl_write(a[31:0], v[31:0]); n = n - 1; end
                    "r": begin
                        n = $fscanf(from_host, "%h", a);
                        ocl_read(a[31:0], value);
                        $fdisplay(to_host, "%08x", value);
                    end
                    "t": begin n = $fscanf(from_host, "%h", v); repeat (int'(v)) @(posedge clk); end
                    "W": begin
                        n = $fscanf(from_host, "%h %h", a, v) - 1;
                        for (b = 0; b < v; b = b + 1)
                            if ($fscanf(from_host, "%h %h", line[b], strobe[b]) != 2) $fatal(1, "host write data");
                        pcis_write(a, int'(v));
                    end
                    "R": begin
                        n = $fscanf(from_host, "%h %h", a, v) - 1;
                        pcis_read(a, int'(v));
                        for (b = 0; b < v; b = b + 1) $fdisplay(to_host, "%0128x", line[b]);
                    end
                    "q": begin
                        pcis_settle();
                        $display("HOST done after %0d cycles", cycle);
                        $finish;
                    end
                    default: $fatal(1, "unknown host operation %s", op);
                endcase
                if (n != 1) $fatal(1, "malformed host operation %s", op);
                $fflush(to_host);
            end
        end
    endtask

    integer i, j, k, unit, aborts, fault, begin_cycle, abort_at, page;
    reg [63:0] stamp, doorbell, previous;
    reg [511:0] pattern;
    initial #2000000000 $fatal(1, "f2_core timeout: status %h, %0d of %0d commands issued", value, issued, commands);
    initial begin
        aborts = 0;
        fault = $test$plusargs("hbm_fault_port");
        void'($value$plusargs("stall=%d", stall));
        if ($value$plusargs("host=%s", prefix)) begin
            repeat (5) @(negedge clk);
            reset = 0;
            repeat (50) @(negedge clk);
            hbm_ready = 1;
            serve(prefix);
        end
        if (!$value$plusargs("decoder=%s", prefix)) $fatal(1, "+decoder=PREFIX needed");
        void'($value$plusargs("aborts=%d", aborts));
        need(".sizes"); need(".commands"); need(".memory"); need(".checks");
        $readmemh({prefix, ".sizes"}, sizes);
        commands = sizes[0]; words = sizes[1]; check_count = sizes[2];
        ring_base = ((4 * words + 4095) / 4096) * 4096;
        spare = ring_base + ((32 * SLOTS + 4095) / 4096) * 4096;
        if (commands < 1 || commands > PROGRAM_WORDS || check_count < 1 || check_count > CHECK_WORDS ||
            sizes[3] > SCRATCH_WORDS || spare + 4096 > 4 * WORDS) $fatal(1, "fixture does not fit");
        $readmemh({prefix, ".commands"}, program_words, 0, commands - 1);
        $readmemh({prefix, ".memory"}, image, 0, words - 1);
        $readmemh({prefix, ".checks"}, checks, 0, check_count - 1);
        syncs = 0;
        for (i = 0; i < commands; i = i + 1) if (program_words[i][7:0] == 5) syncs = syncs + 1;
        if (program_words[commands-1][7:0] != 5) $fatal(1, "program must end in SYNC");

        repeat (5) @(negedge clk);
        reset = 0;
        ocl_read(32'h000, value); if (value !== 32'h4d4c4132) $fatal(1, "identity %h", value);
        ocl_read(32'h004, value); if (value !== (SIDES != 1 && BATCHED != 0 ? (PICK != 0 ? (HEAD_DIM % STREAM_BYTES == 0 ? (SIDES > 2 ? 7 : 6) : 5) : 4) : KV8 != 0 ? 3 : 2)) $fatal(1, "version %h", value);
        ocl_read(32'h008, value); if (value !== {8'(RING_LG), 8'd10, 16'd8}) $fatal(1, "shape %h", value);
        ocl_read(32'h00c, value); if (value !== SCRATCH_WORDS) $fatal(1, "scratch size %h", value);
        ocl_write(32'h010, 32'hc001d00d);
        ocl_read(32'h010, value); if (value !== 32'hc001d00d) $fatal(1, "link test %h", value);
        ocl_read(32'h018, value); if (value !== 32'h2) $fatal(1, "status before HBM %h", value);
        ocl_read(32'h07c, value); if (value !== 0) $fatal(1, "unused register %h", value);
        hbm_ready = 1;
        repeat (4) @(negedge clk);
        ocl_read(32'h018, value); if (value !== 32'h3) $fatal(1, "status with HBM %h", value);

        for (j = 0; j <= aborts + fault; j = j + 1) begin
            load_memory();
            start();
            begin_cycle = cycle;
            abort_at = 200 + $urandom % 20000;
            value = 0;
            while (value != syncs && !(j < aborts && cycle - begin_cycle > abort_at)) begin
                publish();
                // The host may use memory while the core runs.
                pattern = {16{$urandom}};
                line[0] = pattern;
                pcis_write(spare + 64 * (cycle % 64), 1);
                pcis_settle();
                pcis_read(pcis_awaddr, 1);
                if (line[0] !== pattern) $fatal(1, "host access during a run");
                if (j < aborts + fault || issued == commands) begin
                    ocl_read(32'h018, value);
                    if (value[6:4] != 0 || value[2]) begin
                        if (j < aborts || !fault || j > aborts) $fatal(1, "run failed, status %h", value);
                        break;
                    end
                end
                ocl_read(32'h034, value);
            end
            if (j < aborts) $display("ABORT %0d after %0d cycles, %0d commands issued", j, cycle - begin_cycle, issued);
            else if (j < aborts + fault) begin
                ocl_read(32'h018, value);
                if (!value[6]) $fatal(1, "HBM fault not reported, status %h", value);
                ocl_read(32'h038, value);
                // Bit 11 is any weight read; units have the bits below it. A port
                // shared with a unit may meet the bad beat on either side.
                case (hbm.fault_port)
                    14: unit = 8;
                    15: unit = 9;
                    18: unit = 10;
                    default: unit = hbm.fault_port % 4 == 0 ? hbm.fault_port / 4 : 11;
                endcase
                if (value !== 1 << 11 && value !== 1 << unit) $fatal(1, "fault on wrong port %h", value);
                $display("FAULT reported by port mask %h", value);
            end
            if (j < aborts + fault) stop_core();
        end

        ocl_read(32'h018, value); if (value[2:0] !== 1 || value[6:4] !== 0) $fatal(1, "final status %h", value);
        ocl_read(32'h030, value); if (value !== commands) $fatal(1, "%0d completions of %0d", value, commands);
        ocl_read(32'h02c, value); if (value !== producer) $fatal(1, "consumer cursor %h", value);
        ocl_read64(32'h048, doorbell);
        previous = 0;
        for (i = 0; i < syncs; i = i + 1) begin
            ocl_write(32'h050, i);
            ocl_read64(32'h054, stamp);
            if (stamp <= previous) $fatal(1, "SYNC stamp %0d", i);
            $display("TOKEN step=%0d cycles=%0d", i, stamp - previous);
            previous = stamp;
        end
        if (doorbell == 0 || doorbell > previous) $fatal(1, "doorbell stamp %0d", doorbell);

        for (page = 0; page < (words + 1023) / 1024; page = page + 1) begin
            pcis_read(4096 * page, 64);
            for (k = 0; k < 1024 && 1024 * page + k < words; k = k + 1)
                image[1024 * page + k] = line[k / 16][32 * (k % 16) +: 32];
        end
        for (i = 0; i < check_count; i = i + 1)
            if (image[checks[i][63:32]] !== checks[i][31:0])
                $fatal(1, "word %0d: %h, expected %h", checks[i][63:32], image[checks[i][63:32]], checks[i][31:0]);
        $display("PASS: F2 core, 32 weight ports, %0d-byte lanes, %0d-slot ring, stall %0d: %0d commands, %0d tokens, %0d checked words, %0d aborted runs%s",
                 STREAM_BYTES, SLOTS, stall, commands, syncs, check_count, aborts, fault ? ", 1 HBM fault" : "");
        $finish;
    end
endmodule
