`timescale 1ns/1ps
module scaled_requantize_tb;
 reg clk=0; always #5 clk=~clk;
 reg reset=1, start=0;
 wire done,error,we; wire [15:0] ra,rb,rc,wa; wire [31:0] wd;
 reg [31:0] memory[0:31];
 v2_transformer_ops dut(.clk(clk),.reset(reset),.start(start),.operation(8'd10),
 .source(16'd0),.destination(16'd12),.auxiliary(16'd4),.extra(16'd8),.count(16'd4),
 .done(done),.error(error),.read_a(ra),.read_b(rb),.read_c(rc),
 .data_a(memory[ra]),.data_b(memory[rb]),.data_c(memory[rc]),
 .write_enable(we),.write_address(wa),.write_data(wd));
 always @(posedge clk) if(we) memory[wa]<=wd;
 task run;
 begin
 @(negedge clk); start=1; @(negedge clk); start=0;
 wait(done); @(negedge clk);
 end
 endtask
 initial begin
 memory[0]=3; memory[1]=-3; memory[2]=2147483647; memory[3]=-2147483648;
 memory[4]=536870912; memory[5]=536870912; memory[6]=1073741824; memory[7]=1073741824;
 memory[8]=1;
 #12; reset=0; run;
 if(error || memory[12]!==2 || $signed(memory[13])!==-2 || memory[14]!==32'h7fffffff || memory[15]!==32'h80000000)
 $fatal(1,"scale restoration mismatch");
 memory[8]=2; run;
 if(!error) $fatal(1,"missing overflow rejection");
 memory[8]=0; run;
 if(!error) $fatal(1,"missing invalid scale rejection");
 $display("PASS: scale restoration ties, signed boundaries, overflow and invalid scale"); $finish;
 end
 initial begin #2000; $fatal(1,"timeout"); end
endmodule
