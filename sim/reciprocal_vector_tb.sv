`timescale 1ns/1ps
module reciprocal_vector_tb #(parameter integer NW=64,DW=32,QB=32);
    reg clk=0, reset=1, flush=0, cfg_valid=0, in_valid=0;
    always #5 clk=!clk;
    wire cfg_ready,cfg_error,in_ready,out_valid;
    reg [DW-1:0] divisor;
    reg [4*NW-1:0] num;
    wire [4*QB-1:0] quotient;
    wire [3:0] overflow;
    reciprocal_vector #(.NW(NW),.DW(DW),.QB(QB)) dut(.*);
    reg [NW-1:0] expected [0:8191];
    integer i,j,k,issued=0,received=0;
    reg [NW-1:0] x;
    always @(posedge clk) if (out_valid) begin
        for(k=0;k<4;k=k+1) begin
            if (overflow[k] !== (expected[received] > {QB{1'b1}}) ||
                quotient[k*QB +: QB] !== (overflow[k] ? {QB{1'b1}} : expected[received][QB-1:0]))
                $fatal(1,"bad quotient %d",received);
            received=received+1;
        end
    end
    initial begin
        repeat(3) @(negedge clk);
        reset=0;
        for(i=0;i<64;i=i+1) begin
            while (!cfg_ready) @(negedge clk);
            divisor = {$urandom,$urandom};
            if (i==0) divisor=1;
            if (i==1) divisor='1;
            if (i==2) divisor=3;
            if (i==3) divisor=127;
            cfg_valid=1;
            @(negedge clk);
            cfg_valid=0;
            while(!in_ready) @(negedge clk);
            for(j=0;j<128;j=j+1) begin
                x={$urandom,$urandom,$urandom};
                case(j%8)
                    0: x='1;
                    1: x=0;
                    2: x=divisor;
                    3: x=divisor-1;
                    4: x=divisor*NW'($urandom);
                    5: x=(NW'(divisor)<<QB)-1;
                    6: x=NW'(divisor)<<QB;
                endcase
                num[(j%4)*NW +: NW]=x;
                expected[issued]=x/divisor;
                issued=issued+1;
                if (j%4==3) begin
                    in_valid=1;
                    @(negedge clk);
                end
            end
            in_valid=0;
        end
        while(!cfg_ready) @(negedge clk);
        if (received!=issued) $fatal;
        in_valid=1;
        @(negedge clk);
        in_valid=0; flush=1;
        @(negedge clk);
        flush=0; divisor=0; cfg_valid=1;
        @(negedge clk);
        cfg_valid=0;
        if (!cfg_error || in_ready) $fatal;
        repeat(4) @(negedge clk);
        if (received!=issued) $fatal;
        $display("PASS: %0d reciprocal quotients NW=%0d DW=%0d QB=%0d",received,NW,DW,QB);
        $finish;
    end
    initial #1000000 $fatal;
endmodule
