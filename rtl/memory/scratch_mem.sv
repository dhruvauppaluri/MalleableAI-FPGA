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
// SHARE > 1 (= BANKS, with SYNC_READ and WRITE_STAGE): the read ports come in
//   groups of SHARE lanes. The lanes of a group read consecutive words, which lie
//   in different banks, so one copy of the memory serves the group. With 16 lanes
//   such a group is rotated by lane 0's address, whatever the other lanes ask for. The last
//   group has COPIES copies: its first COPIES lanes may read any words, provided
//   that lane l + COPIES reads the word COPIES after lane l or, for two lanes a
//   copy, the word at address ^ COPIES. A lane outside this pattern reads
//   another word; lane 0 of a group is always served.
// PIPE = 1 (with SHARE > 1) registers each bank's word: data comes in cycle t+2.
// PIPE = 2 also registers row and write port beside every bank: data comes in cycle t+3. The
//   memories of a group fill much of a die region, too far for one cycle from a reader.
// BLOCK_COPIES (with ULTRA and SHARE > 1): the last group's last BLOCK_COPIES copies are block RAM, so that a
//   memory can take some of both kinds where a die has too little left of either.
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
    parameter integer ULTRA = 0,
    parameter integer SHARE = 1,
    parameter integer COPIES = 1,
    parameter integer PIPE = 0,
    parameter integer BLOCK_COPIES = 0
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
        if (SHARE != 1 && (SHARE != BANKS || SYNC_READ == 0 || WRITE_STAGE == 0 || RPORTS % SHARE != 0 ||
                           COPIES < 1 || SHARE % COPIES != 0))
            $fatal(1, "scratch_mem SHARE needs one lane a bank, SYNC_READ, WRITE_STAGE and whole groups");
        if (PIPE != 0 && SHARE == 1) $fatal(1, "scratch_mem PIPE needs SHARE");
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
    genvar r, b, c;
    generate if (SHARE > 1) begin : shared
        wire [32*BANKS-1:0] bank_wd;
        if (PIPE > 1) begin : late_data
            reg [32*BANKS-1:0] wd_q;
            always @(posedge clk) wd_q <= mem_wd;
            assign bank_wd = wd_q;
        end else begin : data
            assign bank_wd = mem_wd;
        end
        for (r = 0; r < RPORTS / SHARE; r = r + 1) begin : group
            localparam integer C = r == RPORTS / SHARE - 1 ? COPIES : 1;
            for (c = 0; c < C; c = c + 1) begin : copy
                localparam integer U = ULTRA != 0 && (r != RPORTS / SHARE - 1 || c < COPIES - BLOCK_COPIES);
                // Lanes c, c + C, ... A bank at or after the first lane's holds a
                // word of that lane's row, a bank before it one of the last lane's.
                wire [15:0] first = read_address[16*(SHARE*r + c) +: 16];
                wire [15:0] final_address = read_address[16*(SHARE*r + SHARE - C + c) +: 16];
                wire [32*BANKS-1:0] word, word_now;
                if (PIPE != 0) begin : piped
                    reg [32*BANKS-1:0] word_q;
                    always @(posedge clk) word_q <= word_now;
                    assign word = word_q;
                end else begin : direct_word
                    assign word = word_now;
                end
                for (b = 0; b < BANKS; b = b + 1) begin : bank
                    wire [15:0] row_now = b / C >= 32'(first[BB-1:0]) / C ? first >> BB : final_address >> BB;
                    wire [15:0] row, wa;
                    wire we;
                    if (PIPE > 1) begin : beside
                        (* keep = "true" *) reg [15-BB:0] row_q, wa_q;
                        (* keep = "true" *) reg we_q = 0;
                        always @(posedge clk) begin
                            row_q <= row_now[15-BB:0];
                            wa_q <= mem_wa[16*b + BB +: 16-BB];
                            we_q <= mem_we[b];
                        end
                        assign row = 16'(row_q);
                        assign wa = 16'(wa_q);
                        assign we = we_q;
                    end else begin : at_once
                        assign row = row_now;
                        assign wa = mem_wa[16*b +: 16] >> BB;
                        assign we = mem_we[b];
                    end
                    reg hit;
                    reg [31:0] staged_word;
                    always @(posedge clk) begin
                        hit <= we && wa == row;
                        staged_word <= bank_wd[32*b +: 32];
                    end
                    if (U != 0) begin : ultra
                        (* ram_style = "ultra" *) reg [63:0] memory [0:DEPTH/2-1];
                        reg [63:0] q;
                        reg half;
                        always @(posedge clk) begin
                            if (we && !wa[0]) memory[wa >> 1][31:0] <= bank_wd[32*b +: 32];
                            if (we && wa[0]) memory[wa >> 1][63:32] <= bank_wd[32*b +: 32];
                        end
                        always @(posedge clk) begin
                            q <= memory[row >> 1];
                            half <= row[0];
                        end
                        assign word_now[32*b +: 32] = hit ? staged_word : half ? q[63:32] : q[31:0];
                    end else begin : block
                        (* ram_style = "block" *) reg [31:0] memory [0:DEPTH-1];
                        reg [31:0] q;
                        always @(posedge clk) if (we) memory[wa] <= bank_wd[32*b +: 32];
                        always @(posedge clk) q <= memory[row];
                        assign word_now[32*b +: 32] = hit ? staged_word : q;
                    end
                end
            end
            // With one copy, lane l reads the word l after lane 0's, so the row only has to be
            // rotated. Two steps of four-way choices need a quarter of the wires of a
            // free choice for each lane, in what was the most crowded part of the die.
            wire [32*BANKS-1:0] turned;
            if (C == 1 && BANKS == 16) begin : rotate
                (* max_fanout = 64 *) reg [3:0] turn [0:PIPE];
                integer tp;
                always @(posedge clk) begin
                    turn[0] <= read_address[16*SHARE*r +: 4];
                    for (tp = 1; tp <= PIPE; tp = tp + 1) turn[tp] <= turn[tp-1];
                end
                wire [32*BANKS-1:0] near;
                for (b = 0; b < BANKS; b = b + 1) begin : word
                    assign near[32*b +: 32] = copy[0].word[32*4'(b + turn[PIPE][1:0]) +: 32];
                    assign turned[32*b +: 32] = near[32*4'(b + {turn[PIPE][3:2], 2'b00}) +: 32];
                end
            end else begin : no_rotate
                assign turned = '0;
            end
            for (c = 0; c < SHARE; c = c + 1) begin : lane
                wire [15:0] address = read_address[16*(SHARE*r + c) +: 16];
                reg [PIPE:0] in_range_q = 0;
                reg [BB-1:0] select_q [0:PIPE];
                integer sp;
                always @(posedge clk) begin
                    in_range_q <= (PIPE+1)'({in_range_q, {16'd0, address} < WORDS});
                    select_q[0] <= address[BB-1:0];
                    for (sp = 1; sp <= PIPE; sp = sp + 1) select_q[sp] <= select_q[sp-1];
                end
                assign read_data[32*(SHARE*r + c) +: 32] = !in_range_q[PIPE] ? 32'd0 :
                    C == 1 && BANKS == 16 ? turned[32*c +: 32] : copy[c % C].word[32*select_q[PIPE] +: 32];
            end
        end
    end else for (r = 0; r < RPORTS; r = r + 1) begin : port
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
    reg [31:0] expected [0:PIPE][0:RPORTS-1];     // by age of the read
    reg checked [0:PIPE][0:RPORTS-1];
    reg [16*RPORTS-1:0] asked [0:PIPE];
    integer i, rr;
    // Shared copies: whether this lane's bank reads this lane's row.
    function automatic served(input integer lane);
        integer copies, base, of;
        reg [15:0] mine, first, last;
        begin
            copies = lane / SHARE == RPORTS / SHARE - 1 ? COPIES : 1;
            base = lane / SHARE * SHARE;
            of = (lane - base) % copies;
            mine = read_address[16*lane +: 16];
            first = read_address[16*(base + of) +: 16];
            last = read_address[16*(base + SHARE - copies + of) +: 16];
            if (SHARE > 1 && copies == 1 && BANKS == 16)
                // A rotated row: lane 0's word and the ones after it. The other lanes may hold
                // old addresses while a one-word reader uses lane 0; their data is unused.
                served = mine == first + 16'(lane - base);
            else
                served = SHARE == 1 || mine / BANKS == ((mine % BANKS) / copies >= (first % BANKS) / copies ?
                                                        first / BANKS : last / BANKS);
        end
    endfunction
    initial begin
        for (i = 0; i < WORDS; i = i + 1) shadow[i] = 32'bx;
        for (i = 0; i < RPORTS; i = i + 1) begin
            for (rr = 0; rr <= PIPE; rr = rr + 1) checked[rr][i] = 0;
        end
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

    integer age, ra;
    always @(posedge clk)
        for (age = 0; age <= PIPE; age = age + 1) begin
            asked[age] <= age == 0 ? read_address : asked[age-1];
            if (age > 0)
                for (ra = 0; ra < RPORTS; ra = ra + 1) begin
                    checked[age][ra] <= checked[age-1][ra];
                    expected[age][ra] <= expected[age-1][ra];
                end
        end

    // Every read must equal the flat reference (read-first).
    always @(posedge clk)
        for (rr = 0; rr < RPORTS; rr = rr + 1) begin
            checked[0][rr] <= read_address[16*rr +: 16] < WORDS && ^read_address[16*rr +: 16] !== 1'bx && served(rr) === 1'b1;
            expected[0][rr] <= read_address[16*rr +: 16] < WORDS ? shadow[read_address[16*rr +: 16]] : 32'd0;
        end
    always @(negedge clk)
        for (rr = 0; rr < RPORTS; rr = rr + 1)
            if (SYNC_READ != 0) begin
                if (checked[PIPE][rr] && read_data[32*rr +: 32] !== expected[PIPE][rr])
                    $fatal(1, "scratch_mem port %0d registered read got %h expected %h (addresses %h)", rr,
                           read_data[32*rr +: 32], expected[PIPE][rr], asked[PIPE][16*(rr/SHARE*SHARE) +: 64]);
            end else if (read_address[16*rr +: 16] < WORDS && ^read_address[16*rr +: 16] !== 1'bx &&
                         read_data[32*rr +: 32] !== shadow[read_address[16*rr +: 16]])
                $fatal(1, "scratch_mem port %0d read of word %0d got %h expected %h", rr,
                       read_address[16*rr +: 16], read_data[32*rr +: 32], shadow[read_address[16*rr +: 16]]);

    function automatic [31:0] peek(input [15:0] address);
        peek = address < WORDS ? shadow[address] : 32'bx;
    endfunction
`endif
endmodule
