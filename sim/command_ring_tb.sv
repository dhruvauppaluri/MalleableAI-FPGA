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
            rdata=16'h1205; completion_valid=0; completion_error=0; command_ready=0; base=32;
            @(negedge clk); reset=0;
        end
    endtask
    task automatic fetch;
        begin
            while(!arvalid) @(negedge clk);
            repeat(3) begin
                @(negedge clk);
                if (!arvalid || araddr!==base+32*consumer[2:0] || arlen!=0 || arsize!=5 || arburst!=1) $fatal;
            end
            arready=1; @(negedge clk); arready=0;
            if (!rready) $fatal;
            rvalid=1; @(negedge clk); rvalid=0;
            if (command_valid && command===rdata[127:0]) $fatal(1,"command issued before its check");
            @(negedge clk);                    // the slot is checked, then stored
        end
    endtask
    task automatic failed;
        begin
            repeat (4) @(negedge clk);
            if (fault!==1 || command_valid || sync_pulse) $fatal;
        end
    endtask
    task automatic issue(input [15:0] word);
        begin
            if (!command_valid || command!==word) $fatal(1,"missing command %h",word);
            command_ready=1; @(negedge clk); command_ready=0;
        end
    endtask
    task automatic retire(input [7:0] tag, input pulse);
        begin
            completion_tag=tag; completion_valid=1;
            @(negedge clk); completion_valid=0; #1;
            if (sync_pulse!==pulse || fault) $fatal(1,"unexpected retirement %h",tag);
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
        start(); producer=4;
        rdata=16'h1818; fetch(); issue(16'h1818);
        rdata=16'h1903; fetch(); issue(16'h1903);
        rdata=16'h1802; fetch();
        if (command_valid) $fatal(1,"full scoreboard");
        retire(8'h19,0);
        if (command_valid) $fatal(1,"tag reused before completion");
        retire(8'h18,0); issue(16'h1802);
        rdata=16'h2005; fetch();
        if (command_valid) $fatal(1,"SYNC bypassed older work");
        retire(8'h18,0); issue(16'h2005);
        producer=5; rdata=16'h2102; fetch();
        if (command_valid) $fatal(1,"SYNC barrier released early");
        retire(8'h20,1); issue(16'h2102);
        retire(8'h21,0);
        completion_valid=1; failed();
        start(); producer=2; rdata=16'h3018; fetch(); issue(16'h3018);
        rdata=16'h3103; fetch(); issue(16'h3103);
        completion_tag=8'h30; completion_error=1; completion_valid=1; failed();
        start(); producer=2; rdata=16'h4018; fetch(); issue(16'h4018);
        rdata=16'h4103; fetch();
        command_ready=1; completion_tag=8'h40; completion_valid=1; completion_error=1;
        #1;
        if (command_valid) $fatal(1,"new issue on a fault");
        failed();
        $display("PASS: ring out-of-order completion, tag reuse, fences, stray and failed responses");
        $display("PASS: ring address, producer overrun, malformed beat, AXI errors, tag, completion and stalls");
        $finish;
    end
    initial #10000 $fatal;
endmodule
