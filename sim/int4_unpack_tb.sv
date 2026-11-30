`timescale 1ns/1ps
module int4_unpack_tb;
reg [7:0] packed_byte;
wire signed [7:0] lo, hi;
integer i, errors, elo, ehi, nlo, nhi;

int4_unpack dut(.packed_byte(packed_byte), .lo(lo), .hi(hi));

initial
begin
    errors = 0;
    for (i = 0; i < 256; i = i + 1)
    begin
        packed_byte = i;
        nlo = packed_byte[3:0];
        nhi = packed_byte[7:4];
        if (nlo >= 8) elo = nlo - 16; else elo = nlo;
        if (nhi >= 8) ehi = nhi - 16; else ehi = nhi;
        #1;
        if (lo !== elo || hi !== ehi)
        begin
            $display("ERROR pack=%0d lo=%0d/%0d hi=%0d/%0d", i, lo, elo, hi, ehi);
            errors = errors + 1;
        end
    end
    if (errors) $fatal(1, "FAIL int4 unpack");
    $display("PASS: int4 unpack 256 packed bytes");
    $finish;
end
endmodule
