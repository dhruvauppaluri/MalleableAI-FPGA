`timescale 1ns/1ps

// Banked scratch memory built for FPGA mapping.
//
// Word address `a` lives in bank a % BANKS at index a / BANKS. Each bank has
// ONE write port, so up to BANKS consecutive words can be written per cycle
// (a vector write or a wide DMA beat) when the writers never target one bank
// twice in a cycle. Every read port gets its own replica of every bank,
// written in lockstep, so each (port, bank) memory has exactly one write port
// and one read port. Reads beyond the memory return zero.
//
// SYNC_READ = 0: combinational reads (distributed RAM / LUTRAM).
// SYNC_READ = 1: registered reads (block RAM): an address presented in cycle
//   t returns its data in cycle t+1.
// ULTRA = 1 (with SYNC_READ and WRITE_STAGE) stores two words per 64-bit row so
//   each 4096 x 72 UltraRAM holds 8192 words. The staged-write forwarding covers
//   a read of the word being written, so the RAM's collision behaviour is unused.
// WRITE_STAGE = 1 registers the write port for timing; a forwarding path
//   keeps the stage invisible to readers.
// In every configuration a write presented in cycle t is visible to any read
// presented in cycle t+1 or later and to no read presented in cycle t
// ("read-first").
//
// Simulation only: a flat shadow array backs `peek`, and every read is checked
// against it, so a banking, staging or replication mistake fails immediately.
module scratch_mem #(
    parameter integer WORDS = 256,
    parameter integer BANKS = 8,
    parameter integer RPORTS = 4,
    parameter integer SYNC_READ = 0,
    parameter integer WRITE_STAGE = 0,
    parameter integer ULTRA = 0
) (
    input wire clk,
    input wire [BANKS-1:0] write_enable,
    input wire [16*BANKS-1:0] write_address,
    input wire [32*BANKS-1:0] write_data,
    input wire [16*RPORTS-1:0] read_address,
    output wire [32*RPORTS-1:0] read_data
);
    localparam integer DEPTH = WORDS / BANKS;
    localparam integer BB = BANKS > 1 ? $clog2(BANKS) : 1;

    initial begin
        if (BANKS < 1 || (BANKS & (BANKS - 1)) != 0)
            $fatal(1, "scratch_mem BANKS must be a power of two");
        if (WORDS % BANKS != 0 || WORDS > 65536)
            $fatal(1, "scratch_mem WORDS must be a multiple of BANKS and at most 65536");
        if (ULTRA != 0 && (SYNC_READ == 0 || WRITE_STAGE == 0 || DEPTH % 2 != 0))
            $fatal(1, "scratch_mem ULTRA needs SYNC_READ, WRITE_STAGE and an even bank depth");
    end

    function automatic integer bank_of(input [15:0] address);
        bank_of = BANKS == 1 ? 0 : address[BB-1:0];
    endfunction

    // ----- Write port (optionally staged) -----
    wire [BANKS-1:0] mem_we;
    wire [16*BANKS-1:0] mem_wa;
    wire [32*BANKS-1:0] mem_wd;
    generate if (WRITE_STAGE != 0) begin : staged
        reg [BANKS-1:0] stage_we = 0;
        reg [16*BANKS-1:0] stage_wa = 0;
        reg [32*BANKS-1:0] stage_wd = 0;
        always @(posedge clk) begin
            stage_we <= write_enable;
            stage_wa <= write_address;
            stage_wd <= write_data;
        end
        assign mem_we = stage_we;
        assign mem_wa = stage_wa;
        assign mem_wd = stage_wd;
    end else begin : direct
        assign mem_we = write_enable;
        assign mem_wa = write_address;
        assign mem_wd = write_data;
    end endgenerate

    // ----- Replicated banks and read ports -----
    genvar r, b;
    generate for (r = 0; r < RPORTS; r = r + 1) begin : port
        wire [15:0] address = read_address[16*r +: 16];
        wire [32*BANKS-1:0] bank_word;
        for (b = 0; b < BANKS; b = b + 1) begin : bank
            wire [15:0] wa = mem_wa[16*b +: 16];
            if (SYNC_READ != 0 && ULTRA != 0) begin : ultra
                (* ram_style = "ultra" *) reg [63:0] memory [0:DEPTH/2-1];
                reg [63:0] q;
                reg half;
                wire [15:0] wi = wa >> BB;
                wire [15:0] ri = address >> BB;
                always @(posedge clk) begin
                    if (mem_we[b] && !wi[0]) memory[wi >> 1][31:0] <= mem_wd[32*b +: 32];
                    if (mem_we[b] && wi[0]) memory[wi >> 1][63:32] <= mem_wd[32*b +: 32];
                end
                always @(posedge clk) begin
                    q <= memory[ri >> 1];
                    half <= ri[0];
                end
                assign bank_word[32*b +: 32] = half ? q[63:32] : q[31:0];
            end else if (SYNC_READ != 0) begin : block
                (* ram_style = "block" *) reg [31:0] memory [0:DEPTH-1];
                reg [31:0] q;
                always @(posedge clk)
                    if (mem_we[b])
                        memory[wa >> BB] <= mem_wd[32*b +: 32];
                always @(posedge clk)
                    q <= memory[address >> BB];
                assign bank_word[32*b +: 32] = q;
            end else begin : distributed
                (* ram_style = "distributed" *) reg [31:0] memory [0:DEPTH-1];
                always @(posedge clk)
                    if (mem_we[b])
                        memory[wa >> BB] <= mem_wd[32*b +: 32];
                assign bank_word[32*b +: 32] = memory[address >> BB];
            end
        end

        // The word a staged write is about to commit, if it is this address.
        wire [31:0] stage_word;
        wire stage_hit;
        if (WRITE_STAGE != 0) begin : forward
            assign stage_hit = mem_we[bank_of(address)] &&
                               mem_wa[16*bank_of(address) +: 16] == address;
            assign stage_word = mem_wd[32*bank_of(address) +: 32];
        end else begin : no_forward
            assign stage_hit = 1'b0;
            assign stage_word = 32'd0;
        end

        if (SYNC_READ != 0) begin : registered_select
            reg in_range_q = 0, hit_q = 0;
            reg [BB-1:0] select_q = 0;
            reg [31:0] forward_q = 0;
            always @(posedge clk) begin
                in_range_q <= address < WORDS;
                select_q <= address[BB-1:0];
                hit_q <= stage_hit;
                forward_q <= stage_word;
            end
            assign read_data[32*r +: 32] = !in_range_q ? 32'd0 : hit_q ? forward_q :
                bank_word[32*(BANKS == 1 ? 0 : select_q) +: 32];
        end else begin : combinational_select
            assign read_data[32*r +: 32] = address >= WORDS ? 32'd0 : stage_hit ? stage_word :
                bank_word[32*bank_of(address) +: 32];
        end
    end endgenerate

`ifndef SYNTHESIS
    reg [31:0] shadow [0:WORDS-1];
    reg [31:0] expected_q [0:RPORTS-1];
    reg checked_q [0:RPORTS-1];
    integer i, rr;
    initial begin
        for (i = 0; i < WORDS; i = i + 1) shadow[i] = 32'bx;
        for (i = 0; i < RPORTS; i = i + 1) checked_q[i] = 0;
    end

    always @(posedge clk)
        for (i = 0; i < BANKS; i = i + 1)
            if (write_enable[i]) begin
                if (write_address[16*i +: 16] % BANKS != i)
                    $fatal(1, "scratch_mem write of word %0d sent to bank %0d", write_address[16*i +: 16], i);
                if (write_address[16*i +: 16] >= WORDS)
                    $fatal(1, "scratch_mem write beyond %0d words", WORDS);
                shadow[write_address[16*i +: 16]] <= write_data[32*i +: 32];
            end

    // Every read must equal the flat reference (read-first).
    always @(posedge clk)
        for (rr = 0; rr < RPORTS; rr = rr + 1) begin
            checked_q[rr] <= read_address[16*rr +: 16] < WORDS && ^read_address[16*rr +: 16] !== 1'bx;
            expected_q[rr] <= read_address[16*rr +: 16] < WORDS ? shadow[read_address[16*rr +: 16]] : 32'd0;
        end
    always @(negedge clk)
        for (rr = 0; rr < RPORTS; rr = rr + 1)
            if (SYNC_READ != 0) begin
                if (checked_q[rr] && read_data[32*rr +: 32] !== expected_q[rr])
                    $fatal(1, "scratch_mem port %0d registered read got %h expected %h", rr,
                           read_data[32*rr +: 32], expected_q[rr]);
            end else if (read_address[16*rr +: 16] < WORDS && ^read_address[16*rr +: 16] !== 1'bx &&
                         read_data[32*rr +: 32] !== shadow[read_address[16*rr +: 16]])
                $fatal(1, "scratch_mem port %0d read of word %0d got %h expected %h", rr,
                       read_address[16*rr +: 16], read_data[32*rr +: 32], shadow[read_address[16*rr +: 16]]);

    function automatic [31:0] peek(input [15:0] address);
        peek = address < WORDS ? shadow[address] : 32'bx;
    endfunction
`endif
endmodule
