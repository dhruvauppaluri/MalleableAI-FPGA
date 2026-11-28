`timescale 1ns/1ps
module dma_overlap_tb;
reg clk, reset, start;
reg [15:0] tiles, fill_lat, compute_lat;
reg [7:0] depth;
wire busy, done;
wire [31:0] cycles, fill_cycles, compute_cycles, stall_cycles, overlap_cycles;
integer timeout;

dma_overlap dut (
    .clk(clk), .reset(reset), .start(start),
    .tiles(tiles), .fill_lat(fill_lat), .compute_lat(compute_lat), .depth(depth),
    .busy(busy), .done(done),
    .cycles(cycles), .fill_cycles(fill_cycles), .compute_cycles(compute_cycles),
    .stall_cycles(stall_cycles), .overlap_cycles(overlap_cycles)
);

always #5 clk = ~clk;

task run;
    input integer n;
    input integer f;
    input integer c;
    input integer d;
    begin
        tiles = n;
        fill_lat = f;
        compute_lat = c;
        depth = d;
        @(negedge clk);
        start = 1;
        @(negedge clk);
        start = 0;
        timeout = 0;
        while (!done && timeout < 100000)
        begin
            @(posedge clk);
            timeout = timeout + 1;
        end
        if (!done) $fatal(1, "dma overlap timeout");
    end
endtask

integer c_serial, o_serial, c_pp, o_pp;

initial
begin
    clk = 0;
    reset = 1;
    start = 0;
    repeat (2) @(posedge clk);
    reset = 0;

    run(4, 8, 8, 1);
    c_serial = cycles;
    o_serial = overlap_cycles;
    if (fill_cycles == 0 || compute_cycles == 0)
        $fatal(1, "serial run produced no fill/compute");

    reset = 1;
    repeat (2) @(posedge clk);
    reset = 0;
    run(4, 8, 8, 2);
    c_pp = cycles;
    o_pp = overlap_cycles;
    if (c_pp >= c_serial)
        $fatal(1, "ping-pong did not reduce cycles (%0d vs serial %0d)", c_pp, c_serial);
    if (o_pp == 0)
        $fatal(1, "ping-pong reported zero overlap");
    $display("PASS: dma overlap serial=%0d pingpong=%0d overlap=%0d", c_serial, c_pp, o_pp);
    $finish;
end
endmodule
