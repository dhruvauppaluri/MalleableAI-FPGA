`timescale 1ns/1ps
module sequence_pages_tb;
    reg clk=0, reset=1, seed_valid=0, valid=0;
    always #5 clk=!clk;
    reg [5:0] seed_id;
    wire mem_prefetch, seed_ready, ready, done, error, mem_valid, mem_write;
    wire [31:0] result;
    wire [5:0] mem_page;
    wire [255:0] mem_wdata;
    wire [255:0] ddr_wdata;
    wire [5:0] ddr_page;
    wire ddr_valid, ddr_write;
    reg [255:0] ddr [0:63];
    reg ddr_error=0;
    reg [255:0] backing [0:63];
    reg [31:0] arg, expected;
    integer fd, op, id, fail, n, i, consumed;
    reg inject=0;
    integer warm_reads=0;
    reg expect_hit=0;
    reg [15:0] lfsr=16'h9323;
    wire [255:0] mem_rdata,ddr_rdata;
    wire mem_error,ddr_fault;
`ifdef PAGE_AXI
    wire mem_done,ddr_done;
    page_axi_ram #(.BASE(64'h10000800),.SEED(16'h9323)) hbm(
        clk,reset,mem_valid,mem_write,mem_prefetch,inject,mem_page,mem_wdata,mem_done,mem_error,mem_rdata);
    page_axi_ram #(.BASE(64'h200000000),.SEED(16'h1327)) spill(
        clk,reset,ddr_valid,ddr_write,1'b0,ddr_error,ddr_page,ddr_wdata,ddr_done,ddr_fault,ddr_rdata);
`else
    assign mem_rdata=backing[mem_page];
    assign ddr_rdata=ddr[ddr_page];
    assign mem_error=inject;
    assign ddr_fault=ddr_error;
    wire mem_done = mem_valid && lfsr[2];
    wire ddr_done = ddr_valid && lfsr[5];
`endif
    always @(posedge clk) begin
        lfsr <= {lfsr[14:0],lfsr[15]^lfsr[13]^lfsr[12]^lfsr[10]};
        if (mem_valid && mem_done && mem_prefetch) warm_reads <= warm_reads+1;
        if (expect_hit && mem_valid) $fatal(1,"warmed demand missed");
`ifndef PAGE_AXI
        if (ddr_write && ddr_done && !ddr_error) ddr[ddr_page] <= ddr_wdata;
        if (mem_write && mem_done && !inject) backing[mem_page] <= mem_wdata;
`endif
    end
    sequence_pages dut(.op(op[3:0]), .id(id[1:0]), .dest(arg[1:0]), .token(arg),
        .position(arg), .window_size(arg),  .ddr_error(ddr_fault), .*);
    task automatic send;
        begin
            valid=1;
            @(negedge clk);
            valid=0;
            while (!done) @(negedge clk);
            if (error !== fail[0] || (!fail && op==5 && result !== expected))
                $fatal(1,"transaction %0d op=%0d id=%0d arg=%h err=%b/%d got=%h expected=%h",
                    n,op,id,arg,error,fail,result,expected);
            expect_hit=(op==8);
            n=n+1;
        end
    endtask
    reg [2047:0] filename;
    initial begin
        if (!$value$plusargs("trace=%s",filename)) $fatal;
        fd=$fopen(filename,"r");
        if (!fd) $fatal;
        n=0;
        repeat (3) @(negedge clk);
        reset=0;
        seed_valid=1;
        for(i=0;i<64;i=i+1) begin
            seed_id=i;
            @(negedge clk);
        end
        seed_valid=0;
        id=0; op=0; arg=0; fail=0; send();
        op=2; for(i=0;i<8;i=i+1) begin arg=i; send(); end
        fail=1; send();
        inject=1; op=3; send();
        inject=0; fail=0; send();
        op=5; arg=7; expected=7; send();
        op=7; arg=0; fail=1; ddr_error=1; send();
        ddr_error=0; fail=0; send();
        op=5; arg=7; fail=1; send();
        op=7; arg=1; inject=1; send();
        inject=0; fail=0; send();
        op=5; arg=7; expected=7; send();
        op=1; send();
        while (!$feof(fd)) begin
            consumed=$fscanf(fd,"%d %d %h %d %h\n",op,id,arg,fail,expected);
            if (consumed!=5) $fatal(1,"bad trace");
            send();
        end
        if (warm_reads<100 || n<10000 || dut.free_count !== 64) $fatal(1,"page leak");
`ifdef PAGE_AXI
        if (!hbm.early_aw || !hbm.early_w || !spill.early_aw || !spill.early_w) $fatal(1,"uncovered channel order");
        $display("AXI split cycles AW-first/W-first HBM=%0d/%0d DDR=%0d/%0d",hbm.early_aw,hbm.early_w,spill.early_aw,spill.early_w);
`endif
        $display("Warmed page reads=%0d",warm_reads);
        $display("PASS: %0d page transactions, FULL/WINDOW, rollback, copy, DDR spill/restore, stalls and failed write retry",n);
        $finish;
    end
    initial #10000000 $fatal(1,"page timeout");
endmodule
