`timescale 1ns/1ps
module reciprocal_pipe_tb #(
    parameter integer NW=64,DW=32,QB=32
);
    reg clk=0,reset=1,flush=0,in_valid=0;
    always #5 clk=!clk;
    reg [NW-1:0] num;
    reg [DW-1:0] den;
    reg [15:0] in_side;
    wire out_valid, overflow, past_word;
    wire [QB-1:0] quotient;
    wire [15:0] out_side;
    reciprocal_pipe #(.NW(NW),.DW(DW),.QB(QB),.SIDE(16)) dut(.*);
    localparam integer LAT=11+5*(QB<=7 ? 0 : QB<=17 ? 2 : 3);
    reg [LAT-1:0] pending=0;
    reg [QB+16:0] expected [0:LAT-1];
    reg [NW-1:0] answer;
    integer i,j,checked=0,edges=0;
    reg past_expected;
    always @(posedge clk) begin
        if (!reset) begin
            if (out_valid!==pending[LAT-1]) $fatal(1,"valid mismatch");
            if (out_valid) begin
                if ({out_side,overflow,quotient}!==expected[LAT-1])
                    $fatal(1,"tag %d got %b %h expected %h",out_side,overflow,quotient,expected[LAT-1]);
                // Only quotients wider than a word have the flag.
                past_expected=QB>32 && (expected[LAT-1][QB] ||
                    64'(expected[LAT-1][QB-1:0])>64'd2147483647+64'(expected[LAT-1][QB+1]));
                if (past_word!==past_expected) $fatal(1,"tag %d: past_word %b for %h",out_side,past_word,quotient);
                if (quotient[QB-1:0]==QB'(64'd2147483647)+QB'(out_side[0]) || quotient==QB'(64'd2147483648)+QB'(out_side[0]))
                    edges=edges+1;
                checked=checked+1;
            end
        end
        if (reset || flush) pending<=0;
        else begin
            pending<={pending[LAT-2:0],in_valid};
            answer=num/den;
            expected[0]<={in_side,|answer[NW-1:QB],(|answer[NW-1:QB] ? {QB{1'b1}} : answer[QB-1:0])};
            for (j=1;j<LAT;j=j+1) expected[j]<=expected[j-1];
        end
    end
    initial begin
        repeat(3) @(negedge clk);
        reset=0;
        for (i=0;i<22000;i=i+1) begin
            in_side=i;
            flush=(i%257==33);
            in_valid=(i%31!=1);
            den={$urandom,$urandom};
            case (i%5)
                0: den=DW'(1)<<(i%DW);
                1: den=(DW'(1)<<(i%DW))-1;
                2: den=DW'(256+(i%256))<<(DW-9);
                3: den=den>>(i%DW);
            endcase
            if (!den) den=1;
            case (i%7)
                0: num=(NW'(den)<<QB)-1;
                1: num=NW'(den)<<QB;
                2: num=NW'(den)*{QB{1'b1}};
                3: num=den-1;
                4: num=den;
                5: num=NW'(den)*QB'({$urandom,$urandom})+(den>>1);
                6: num={$urandom,$urandom,$urandom};
            endcase
            // Quotients on both sides of the largest word, with any remainder.
            if (QB>32 && i%3==0) begin
                if (i%2==0) den=DW'(1)+DW'($urandom%1000);
                num=NW'(den)*NW'(64'd2147483646+64'(i%4))+NW'({$urandom,$urandom}%64'(den));
            end
            @(negedge clk);
        end
        flush=0; in_valid=0;
        repeat (LAT+1) @(negedge clk);
        if (checked<18000 || pending!=0) $fatal(1,"missing results");
        if (QB>32 && edges<2000) $fatal(1,"only %0d quotients at the word's edge",edges);
        $display("PASS: reciprocal %0d/%0d -> %0d checked %0d cases, latency %0d",NW,DW,QB,checked,LAT);
        $finish;
    end
endmodule
