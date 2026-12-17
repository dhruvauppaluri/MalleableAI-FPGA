`timescale 1ns/1ps
module expert_rank_tb;
    reg clk=0, reset=1, start=0, in_valid=0, out_ready=0;
    always #5 clk=!clk;
    reg [31:0] base=32, stride=256;
    reg signed [31:0] logit;
    wire ready, error, in_ready, out_valid, last;
    wire [5:0] expert;
    wire [12:0] exp_bin;
    wire [31:0] address;
    expert_rank dut(.*);
    reg [31:0] trace [0:512*68-1];
    reg [2047:0] filename;
    integer i,j;
    initial begin
        if (!$value$plusargs("trace=%s",filename)) $fatal;
        $readmemh(filename,trace);
        repeat(3) @(negedge clk);
        reset=0; start=1; base=32'hffffffe0;
        @(negedge clk);
        if(!error || !ready) $fatal;
        base=32;
        for(i=0;i<512;i=i+1) begin
            start=1;
            @(negedge clk);
            start=0;
            for(j=0;j<64;j=j+1) begin
                if (!in_ready || error) $fatal;
                logit=trace[i*68+j];
                in_valid=1;
                @(negedge clk);
                in_valid=0;
                if (j%9==0) @(negedge clk);
            end
            for(j=0;j<4;j=j+1) begin
                repeat(j+1) @(negedge clk);
                if (!out_valid || {10'd0,expert,3'd0,exp_bin}!==trace[i*68+64+j] ||
                    address!==base+expert*stride || last!==(j==3)) $fatal(1,"case %d rank %d",i,j);
                out_ready=1;
                @(negedge clk);
                out_ready=0;
            end
            if (!ready) $fatal;
        end
        $display("PASS: 512 router cases, 2048 IDs, table indices and indirect addresses");
        $finish;
    end
    initial #1000000 $fatal;
endmodule
