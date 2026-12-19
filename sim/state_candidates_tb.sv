`timescale 1ns/1ps
module state_candidates_tb;
    reg clk=0,reset=1,start=0;
    always #5 clk=!clk;
    reg [255:0] query,key,slot16=0,expected16;
    reg [511:0] slot30=0,expected30;
    reg [31:0] value,decay,beta,y,older=0,prev=0,out16,out30;
    reg [95:0] taps;
    wire [31:0] conv,a,b;
    wire overflow,done16,done30,err16,err30;
    wire [255:0] new16;
    wire [511:0] new30;
    delta_column #(.F(16)) a16(.slot(slot16),.shadow(new16),.result(a),.done(done16),.error(err16),.busy(),.*);
    delta_column #(.F(30)) b30(.slot(slot30),.shadow(new30),.result(b),.done(done30),.error(err30),.busy(),.*);
    conv3_candidate c(older,prev,value,taps[31:0],taps[63:32],taps[95:64],conv,overflow);
    reg [2047:0] filename;
    integer fd,i,commit,n;
    initial begin
        if (!$value$plusargs("trace=%s",filename)) $fatal;
        fd=$fopen(filename,"r");
        if (!fd) $fatal;
        repeat(3) @(negedge clk);
        reset=0;
        for(i=0;i<512;i=i+1) begin
            n=$fscanf(fd,"%h %h %h %h %h %h %h %h %h %h %h %h\n",query,key,value,decay,beta,taps,y,commit,out16,expected16,out30,expected30);
            if(n!=12) $fatal;
            start=1;
            @(negedge clk); start=0;
            while(!done16 && !done30) @(negedge clk);
            if(!done16 || !done30 || err16 || err30 || a!==out16 || b!==out30 ||
               new16!==expected16 || new30!==expected30 || conv!==y || overflow)
                $fatal(1,"STATE mismatch step %0d a=%h/%h b=%h/%h conv=%h/%h",i,a,out16,b,out30,conv,y);
            if(commit) begin
                slot16=new16;
                slot30=new30;
                older=prev;
                prev=value;
            end
        end
        query[31:0]=65537; start=1;
        @(negedge clk); start=0;
        @(negedge clk);
        if (!done16 || !done30 || !err16 || !err30) $fatal(1,"unnormalized input accepted");
        older=32'h7fff_ffff; prev=older; value=older;
        taps={3{32'h4000_0000}};
        @(negedge clk);
        if(!overflow) $fatal(1,"convolution overflow missed");
        $display("PASS: 512 steps of Q16 convolution, Q16/Q30 DeltaNet column and discarded updates");
        $finish;
    end
    initial #1000000 $fatal;
endmodule
