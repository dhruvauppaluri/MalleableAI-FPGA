`timescale 1ns/1ps
module page_axi_fault_tb;
    reg clk=0,reset=1,valid=0,rvalid=0,rlast=0;
    reg [1:0] rresp=0;
    always #5 clk=!clk;
    wire done,error,arvalid,rready;
    wire [63:0] araddr;
    wire [1:0] bad_done,bad_error,bad_ar,bad_aw,bad_w;
    for (genvar i=0;i<2;i=i+1) begin: bad
        page_axi #(.BASE(i ? 64'hffffffffffffffe0 : 64'd1)) invalid(
            .clk(clk),.reset(reset),.valid(valid),.write(1'b1),.page(6'd0),
            .done(bad_done[i]),.error(bad_error[i]),.arvalid(bad_ar[i]),
            .awvalid(bad_aw[i]),.wvalid(bad_w[i]));
    end
    page_axi #(.BASE(64'hfffffffffffff800)) dut(
        .clk(clk),.reset(reset),.valid(valid),.write(1'b0),.page(6'd63),
        .done(done),.error(error),.arvalid(arvalid),.araddr(araddr),
        .arready(1'b1),.rready(rready),.rvalid(rvalid),.rlast(rlast),.rresp(rresp));
    always @(posedge clk) if (!reset && valid)
        if ({bad_done,bad_error,bad_ar,bad_aw,bad_w}!==10'b1111000000)
            $fatal(1,"invalid pool access");
    task automatic read_page(input bit extra, input [1:0] resp);
        begin
            valid=1;
            @(negedge clk);
            if (!arvalid || araddr!==64'hffffffffffffffe0) $fatal(1,"address");
            @(negedge clk);
            if (!rready) $fatal(1,"read not armed");
            if (extra) begin
                rvalid=1;
                #1;
                if (done) $fatal(1,"early completion");
                @(negedge clk);
                rvalid=0;
                @(negedge clk);
                if (!rready || done) $fatal(1,"drain");
            end
            rvalid=1; rlast=1; rresp=resp;
            #1;
            if (done!==1 || error!==(extra || |resp)) $fatal(1,"response");
            @(negedge clk);
            valid=0; rvalid=0; rlast=0; rresp=0;
            @(negedge clk);
            if (done || rready || arvalid) $fatal(1,"duplicate");
        end
    endtask
    initial begin
        repeat (3) @(negedge clk);
        reset=0;
        read_page(1,0);
        read_page(0,2);
        read_page(0,3);
        read_page(0,0);
        $display("PASS: page AXI invalid pools, final aligned beat, late RLAST drain, read errors and recovery");
        $finish;
    end
endmodule
