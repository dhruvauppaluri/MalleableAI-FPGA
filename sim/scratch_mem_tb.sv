`timescale 1ns/1ps

// Randomised check of scratch_mem against a flat reference: multi-word writes,
// single-word writes, many simultaneous reads, out-of-range reads.
// Stimulus changes just after the rising edge; reads are checked mid-cycle
// against the state committed by earlier edges.
module scratch_mem_tb #(parameter integer SYNC_READ = 0, parameter integer WRITE_STAGE = 0,
                         parameter integer ULTRA = 0);
    localparam integer WORDS = 1024, BANKS = 8, RPORTS = 5;
    reg clk = 0;
    always #5 clk = !clk;
    reg [BANKS-1:0] we = 0;
    reg [16*BANKS-1:0] wa = 0;
    reg [32*BANKS-1:0] wd = 0;
    reg [16*RPORTS-1:0] ra = 0;
    wire [32*RPORTS-1:0] rd;
    scratch_mem #(.WORDS(WORDS), .BANKS(BANKS), .RPORTS(RPORTS), .SYNC_READ(SYNC_READ),
                  .WRITE_STAGE(WRITE_STAGE), .ULTRA(ULTRA)) dut (
        .clk(clk), .write_enable(we), .write_address(wa), .write_data(wd),
        .read_address(ra), .read_data(rd));

    reg [31:0] reference [0:WORDS-1];
    reg known [0:WORDS-1];
    reg [BANKS-1:0] pending_we;
    reg [15:0] pending_wa [0:BANKS-1];
    reg [31:0] pending_wd [0:BANKS-1];
    integer i, j, cycle, errors = 0, base = 0, previous_base = 0, lanes, reads_checked = 0;
    // Expected value of each port's read presented this cycle (computed after the
    // previous cycle's writes are applied: read-first), and of the previous cycle.
    reg [31:0] expect_now [0:RPORTS-1], expect_prev [0:RPORTS-1];
    reg [1:0] kind_now [0:RPORTS-1], kind_prev [0:RPORTS-1];   // 0 unknown, 1 known, 2 out of range
    reg [63:0] rnd = 64'h9e3779b97f4a7c15;
    function [63:0] next(input [63:0] x);
        reg [63:0] y;
        begin y = x ^ (x << 13); y = y ^ (y >> 7); y = y ^ (y << 17); next = y; end
    endfunction

    initial begin
        for (i = 0; i < WORDS; i = i + 1) known[i] = 0;
        pending_we = 0;
        for (cycle = 0; cycle < 6000; cycle = cycle + 1) begin
            @(posedge clk);
            #1;
            // Writes driven in the previous cycle were committed by this edge.
            for (i = 0; i < BANKS; i = i + 1)
                if (pending_we[i]) begin
                    reference[pending_wa[i]] = pending_wd[i];
                    known[pending_wa[i]] = 1;
                end
            pending_we = 0;
            previous_base = base;
            // New write: a run of consecutive words (a vector or wide DMA write).
            we = 0;
            rnd = next(rnd);
            if (rnd[2:0] != 0) begin
                base = rnd[20:8] % WORDS;
                lanes = 1 + rnd[26:24] % BANKS;
                rnd = next(rnd);
                for (i = 0; i < lanes; i = i + 1)
                    if (base + i < WORDS) begin
                        we[(base + i) % BANKS] = 1;
                        wa[16*((base + i) % BANKS) +: 16] = base + i;
                        wd[32*((base + i) % BANKS) +: 32] = rnd[31:0] + i * 32'h01010101;
                        pending_we[(base + i) % BANKS] = 1;
                        pending_wa[(base + i) % BANKS] = base + i;
                        pending_wd[(base + i) % BANKS] = rnd[31:0] + i * 32'h01010101;
                    end
            end
            // Random reads, including out of range and just-written words.
            for (j = 0; j < RPORTS; j = j + 1) begin
                rnd = next(rnd);
                // Also read the words written in the previous cycle (staged-write forwarding).
                ra[16*j +: 16] = (rnd[3:0] == 0) ? WORDS + rnd[15:4] :
                                 (rnd[5:4] == 0 && pending_we != 0) ? base % WORDS :
                                 rnd[5:4] == 1 ? (previous_base + rnd[8:6] % BANKS) % WORDS : rnd[25:16] % WORDS;
            end
            for (j = 0; j < RPORTS; j = j + 1) begin
                kind_prev[j] = kind_now[j];
                expect_prev[j] = expect_now[j];
                kind_now[j] = ra[16*j +: 16] >= WORDS ? 2 : known[ra[16*j +: 16]] ? 1 : 0;
                expect_now[j] = ra[16*j +: 16] >= WORDS ? 32'd0 : reference[ra[16*j +: 16]];
            end
            @(negedge clk);
            for (j = 0; j < RPORTS; j = j + 1) begin
                if (SYNC_READ == 0 || cycle > 0) begin
                    if ((SYNC_READ ? kind_prev[j] : kind_now[j]) != 0) begin
                        reads_checked = reads_checked + 1;
                        if (rd[32*j +: 32] !== (SYNC_READ ? expect_prev[j] : expect_now[j])) begin
                            errors = errors + 1;
                            if (errors < 5)
                                $display("port %0d got %h expected %h", j, rd[32*j +: 32],
                                         SYNC_READ ? expect_prev[j] : expect_now[j]);
                        end
                    end
                end
            end
        end
        we = 0;
        @(negedge clk);
        if (errors == 0 && reads_checked > 10000)
            $display("PASS: scratch_mem (sync_read=%0d write_stage=%0d ultra=%0d) banked writes and %0d replicated read ports match the reference (%0d reads)", SYNC_READ, WRITE_STAGE, ULTRA, RPORTS, reads_checked);
        else
            $fatal(1, "scratch_mem mismatches: %0d (reads checked %0d)", errors, reads_checked);
        $finish;
    end
endmodule
