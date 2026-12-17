`timescale 1ns/1ps
module command_ring_tb;
    reg clk=0,reset=1, arready=0,rlast=1,rvalid=0,command_ready=0;
    reg completion_valid=0, completion_error=0;
    reg [7:0] completion_tag=0;
    reg [33:0] base=0;
    reg [3:0] producer=0;
    reg [255:0] rdata=0;
    reg [1:0] rresp=0;
    wire [3:0] consumer;
    wire [33:0] araddr;
    wire [7:0] arlen;
    wire [2:0] arsize;
    wire [1:0] arburst;
    wire [127:0] command;
    wire arvalid,rready,command_valid,completion_ready,sync_pulse,fault;
    always #5 clk=!clk;
    command_ring #(.LG(3)) dut(.*);
    task automatic start;
        begin
            reset=1; producer=1; rlast=1; rresp=0; rvalid=0;
            rdata=16'h1205; completion_valid=0; command_ready=0; base=32;
            @(negedge clk); reset=0;
        end
    endtask
    task automatic fetch;
        begin
            while(!arvalid) @(negedge clk);
            repeat(3) begin
                @(negedge clk);
                if (!arvalid || araddr!==base || arlen!=0 || arsize!=5 || arburst!=1) $fatal;
            end
            arready=1; @(negedge clk); arready=0;
            if (!rready) $fatal;
            rvalid=1; @(negedge clk); rvalid=0;
        end
    endtask
    task automatic failed;
        begin
            repeat (4) @(negedge clk);
            if (fault!==1 || command_valid || sync_pulse) $fatal;
        end
    endtask
    initial begin
        start(); base=4; failed();
        start(); producer=9; failed();
        start(); rresp=2; fetch(); failed();
        start(); rdata[128]=1; fetch(); failed();
        start(); rlast=0; fetch();
        if (!rready) $fatal;
        rlast=1; rvalid=1; @(negedge clk); rvalid=0; failed();
        start(); fetch();
        repeat(4) begin
            @(negedge clk);
            if (!command_valid || command!==16'h1205) $fatal;
        end
        command_ready=1; @(negedge clk); command_ready=0;
        completion_tag=8'h13; completion_valid=1; failed();
        start(); fetch(); command_ready=1; @(negedge clk);
        completion_tag=8'h12; completion_error=1; completion_valid=1; failed();
        $display("PASS: ring address, producer overrun, malformed beat, AXI errors, tag, completion and stalls");
        $finish;
    end
    initial #10000 $fatal;
endmodule
