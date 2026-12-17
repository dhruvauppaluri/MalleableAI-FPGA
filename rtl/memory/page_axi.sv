// One aligned 256-bit page per transaction, fixed ID 0. The page manager
// holds its request until done. BASE must leave room for the entire pool.
module page_axi #(
    parameter integer PID=6,
    parameter [63:0] BASE=0
)(
    input wire clk, reset, valid, write, prefetch,
    input wire [PID-1:0] page, input wire [255:0] wdata,
    output wire done, error, output wire [255:0] rdata,
    output wire [63:0] araddr, awaddr,
    output wire [7:0] arlen, awlen,
    output wire [2:0] arsize, awsize,
    output wire [1:0] arburst, awburst,
    output wire [3:0] arqos,
    output wire arvalid, awvalid, wvalid, wlast, bready, rready,
    output wire [31:0] wstrb, output wire [255:0] axi_wdata,
    input wire arready, awready, wready, bvalid, rvalid, rlast,
    input wire [1:0] bresp, rresp, input wire [255:0] axi_rdata
);
    localparam [2:0] IDLE=0, AR=1, R=2, AW_W=3, B=4, DRAIN=5;
    reg [2:0] state;
    reg addr_sent, data_sent;
    localparam BAD_POOL = BASE[4:0]!=0 || BASE > (64'hffffffffffffffff - ((64'd1 << (PID+5))-1));
    assign araddr=BASE+{{(59-PID){1'b0}},page,5'b0};
    assign awaddr=araddr;
    assign arlen=0;
    assign awlen=0;
    assign arsize=5;
    assign awsize=5;
    assign arburst=1;
    assign awburst=1;
    assign arqos=prefetch ? 0 : 1;
    assign wstrb='1;
    assign wlast=1;
    assign axi_wdata=wdata;
    assign arvalid=state==AR;
    assign awvalid=state==AW_W && !addr_sent;
    assign wvalid=state==AW_W && !data_sent;
    assign bready=state==B;
    assign rready=state==R || state==DRAIN;
    assign rdata=axi_rdata;
    assign done=!reset && ((BAD_POOL && valid) || (bready && bvalid) ||
                           (rready && rvalid && rlast));
    assign error=done && (BAD_POOL || state==DRAIN || (bready ? |bresp : |rresp));
    always @(posedge clk) begin
        if (reset) begin
            state<=IDLE;
            addr_sent<=0;
            data_sent<=0;
        end else case (state)
            IDLE: if (valid && !BAD_POOL) begin
                state<=write ? AW_W : AR;
                addr_sent<=0;
                data_sent<=0;
            end
            AR: if (arready) state<=R;
            R, DRAIN: if (rvalid) state<=rlast ? IDLE : DRAIN;
            AW_W: begin
                if (awready) addr_sent<=1;
                if (wready) data_sent<=1;
                if ((addr_sent || awready) && (data_sent || wready)) state<=B;
            end
            B: if (bvalid) state<=IDLE;
            default: state<=IDLE;
        endcase
    end
endmodule
