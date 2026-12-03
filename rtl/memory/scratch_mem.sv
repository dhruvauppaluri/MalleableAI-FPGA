`timescale 1ns/1ps

// Banked scratch memory built for FPGA mapping.
//
// Word address `a` lives in bank a % BANKS at index a / BANKS. Each bank has
// ONE write port, so up to BANKS consecutive words can be written per cycle
// (a vector write or a wide DMA beat) when the writers never target one bank
// twice in a cycle. Every read port is combinational and gets its own replica
// of every bank, written in lockstep. Each (port, bank) memory has exactly one
// write port and one asynchronous read port, which maps to distributed RAM
// (LUTRAM). Reads beyond the memory return zero.
//
// Simulation only: a flat shadow array backs `peek`, and every read is checked
// against it, so a banking or replication mistake fails immediately.
module scratch_mem #(
    parameter integer WORDS = 256,
    parameter integer BANKS = 8,
    parameter integer RPORTS = 4
) (
    input wire clk,
    input wire [BANKS-1:0] write_enable,
    input wire [16*BANKS-1:0] write_address,
    input wire [32*BANKS-1:0] write_data,
    input wire [16*RPORTS-1:0] read_address,
    output wire [32*RPORTS-1:0] read_data
);
    localparam integer DEPTH = WORDS / BANKS;
    localparam integer BB = $clog2(BANKS);

    initial begin
        if (BANKS < 1 || (BANKS & (BANKS - 1)) != 0)
            $fatal(1, "scratch_mem BANKS must be a power of two");
        if (WORDS % BANKS != 0 || WORDS > 65536)
            $fatal(1, "scratch_mem WORDS must be a multiple of BANKS and at most 65536");
    end

    wire [32*BANKS*RPORTS-1:0] bank_word;

    genvar r, b;
    generate for (r = 0; r < RPORTS; r = r + 1) begin : port
        for (b = 0; b < BANKS; b = b + 1) begin : bank
            (* ram_style = "distributed" *) reg [31:0] memory [0:DEPTH-1];
            wire [15:0] wa = write_address[16*b +: 16];
            always @(posedge clk)
                if (write_enable[b])
                    memory[wa >> BB] <= write_data[32*b +: 32];
            wire [15:0] ra = read_address[16*r +: 16];
            assign bank_word[32*(r*BANKS + b) +: 32] = memory[ra >> BB];
        end
        wire [15:0] address = read_address[16*r +: 16];
        wire [BB:0] select = address[BB-1:0];
        assign read_data[32*r +: 32] = address < WORDS ?
            bank_word[32*(r*BANKS + (BANKS == 1 ? 0 : address[(BB > 0 ? BB - 1 : 0):0])) +: 32] : 32'd0;
    end endgenerate

`ifndef SYNTHESIS
    reg [31:0] shadow [0:WORDS-1];
    integer i, rr;
    initial for (i = 0; i < WORDS; i = i + 1) shadow[i] = 32'bx;

    always @(posedge clk)
        for (i = 0; i < BANKS; i = i + 1)
            if (write_enable[i]) begin
                if (write_address[16*i +: 16] % BANKS != i)
                    $fatal(1, "scratch_mem write of word %0d sent to bank %0d", write_address[16*i +: 16], i);
                if (write_address[16*i +: 16] >= WORDS)
                    $fatal(1, "scratch_mem write beyond %0d words", WORDS);
                shadow[write_address[16*i +: 16]] <= write_data[32*i +: 32];
            end

    // Every combinational read must equal the flat reference.
    always @(negedge clk)
        for (rr = 0; rr < RPORTS; rr = rr + 1)
            if (read_address[16*rr +: 16] < WORDS && ^read_address[16*rr +: 16] !== 1'bx &&
                read_data[32*rr +: 32] !== shadow[read_address[16*rr +: 16]])
                $fatal(1, "scratch_mem port %0d read of word %0d got %h expected %h", rr,
                       read_address[16*rr +: 16], read_data[32*rr +: 32], shadow[read_address[16*rr +: 16]]);

    function automatic [31:0] peek(input [15:0] address);
        peek = address < WORDS ? shadow[address] : 32'bx;
    endfunction
`endif
endmodule
