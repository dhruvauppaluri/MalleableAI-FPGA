// Independent one-deep address and data queues. Check the bus against
// the original page request before using the accepted address.
module page_axi_ram #(parameter [63:0] BASE=0, parameter [15:0] SEED=1)(
    input wire clk,reset,valid,write,prefetch,inject,
    input wire [5:0] page, input wire [255:0] wdata,
    output wire done,error, output wire [255:0] rdata
);
    wire [63:0] araddr,awaddr;
    wire [7:0] arlen,awlen;
    wire [2:0] arsize,awsize;
    wire [1:0] arburst,awburst;
    wire [3:0] arqos;
    wire arvalid,awvalid,wvalid,wlast,bready,rready;
    wire [31:0] wstrb;
    wire [255:0] axi_wdata;
    reg [255:0] ram[0:63], data;
    reg [15:0] randbits=SEED;
    reg [5:0] index;
    reg aw=0,w=0,ar=0,bvalid=0,rvalid=0;
    wire arready=randbits[0] && !ar;
    wire awready=randbits[3] && !aw;
    wire wready=randbits[6] && !w;
    wire rlast=1;
    wire [1:0] bresp=inject ? 2 : 0, rresp=inject ? 3 : 0;
    wire [255:0] axi_rdata=ram[index];
    integer early_aw=0,early_w=0;
    page_axi #(.BASE(BASE)) bridge(.*);
    always @(posedge clk) if (!reset) begin
        randbits<={randbits[14:0],randbits[15]^randbits[13]^randbits[12]^randbits[10]};
        if (arvalid) begin
            if (ar || !valid || write || araddr!==BASE+32*page || arlen!==0 ||
                arsize!==5 || arburst!==1 || arqos!==(prefetch ? 0 : 1)) $fatal(1,"AR");
            if (arready) begin ar<=1; index<=araddr[10:5]; end
        end
        if (awvalid) begin
            if (aw || !valid || !write || awaddr!==BASE+32*page || awlen!==0 ||
                awsize!==5 || awburst!==1) $fatal(1,"AW");
            if (awready) begin aw<=1; index<=awaddr[10:5]; end
        end
        if (wvalid) begin
            if (w || !valid || !write || axi_wdata!==wdata ||
                wstrb!==32'hffffffff || !wlast) $fatal(1,"W");
            if (wready) begin w<=1; data<=axi_wdata; end
        end
        if (aw && !w) early_aw<=early_aw+1;
        if (w && !aw) early_w<=early_w+1;
        if (ar && randbits[7]) rvalid<=1;
        if (aw && w && randbits[9]) bvalid<=1;
        if (rvalid && rready) begin ar<=0; rvalid<=0; end
        if (bvalid && bready) begin
            if (!inject) ram[index]<=data;
            aw<=0; w<=0; bvalid<=0;
        end
        if (done && (error!==inject || !valid)) $fatal(1,"response");
    end
endmodule
