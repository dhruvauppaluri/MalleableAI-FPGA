`timescale 1ns/1ps

module pingpong_scratchpad_tb;
reg clk;
reg reset;
reg swap_valid;
wire swap_ready;
reg compute_we;
reg [3:0] compute_addr;
reg [7:0] compute_wdata;
wire [7:0] compute_rdata;
reg fill_we;
reg [3:0] fill_addr;
reg [7:0] fill_wdata;
wire [7:0] fill_rdata;
wire bank_a_compute;
wire [31:0] swaps;
integer errors;

pingpong_scratchpad #(.WIDTH(8), .DEPTH(16)) dut (
    .clk(clk),
    .reset(reset),
    .swap_valid(swap_valid),
    .swap_ready(swap_ready),
    .compute_we(compute_we),
    .compute_addr(compute_addr),
    .compute_wdata(compute_wdata),
    .compute_rdata(compute_rdata),
    .fill_we(fill_we),
    .fill_addr(fill_addr),
    .fill_wdata(fill_wdata),
    .fill_rdata(fill_rdata),
    .bank_a_compute(bank_a_compute),
    .swaps(swaps)
);

always #5 clk = ~clk;

initial
begin
    clk = 0;
    reset = 1;
    swap_valid = 0;
    compute_we = 0;
    fill_we = 0;
    compute_addr = 0;
    fill_addr = 0;
    compute_wdata = 0;
    fill_wdata = 0;
    errors = 0;
    repeat (2) @(posedge clk);
    reset = 0;

    @(negedge clk);
    fill_addr = 3;
    fill_wdata = 8'hA5;
    fill_we = 1;
    @(negedge clk);
    fill_we = 0;
    compute_addr = 1;
    compute_wdata = 8'h11;
    compute_we = 1;
    @(negedge clk);
    compute_we = 0;

    @(negedge clk);
    fill_addr = 3;
    compute_addr = 1;
    @(posedge clk);
    #1;
    if (fill_rdata !== 8'hA5)
    begin
        $display("ERROR: fill bank lost prefetch data");
        errors = errors + 1;
    end
    if (compute_rdata !== 8'h11)
    begin
        $display("ERROR: compute bank lost owned data");
        errors = errors + 1;
    end

    @(negedge clk);
    swap_valid = 1;
    compute_we = 1;
    @(posedge clk);
    #1;
    if (swap_ready)
    begin
        $display("ERROR: swap was ready during a compute write");
        errors = errors + 1;
    end
    @(negedge clk);
    compute_we = 0;
    swap_valid = 1;
    @(negedge clk);
    swap_valid = 0;
    if (swaps != 32'd1 || bank_a_compute)
    begin
        $display("ERROR: expected one swap onto bank B");
        errors = errors + 1;
    end

    @(negedge clk);
    compute_addr = 3;
    @(posedge clk);
    #1;
    if (compute_rdata !== 8'hA5)
    begin
        $display("ERROR: compute did not see prefetched bank after swap");
        errors = errors + 1;
    end

    if (errors == 0)
        $display("PASS: ping-pong scratchpad preserves exclusive bank ownership");
    else
        $fatal(1, "FAIL: pingpong errors=%0d", errors);
    $finish;
end
endmodule
