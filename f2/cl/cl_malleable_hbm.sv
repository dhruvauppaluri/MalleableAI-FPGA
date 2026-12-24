// HBM for the F2 design: AWS's `cl_hbm` IP (16 GiB, two stacks, 32 AXI3 ports,
// global switch on). Port i of the design is port i of the IP, next to
// pseudo-channel i, where its share of the weights lies (ADR-0018).
//
// All AXI ports run on the 250 MHz main clock, AWS recipe H0's rate. The IP
// needs the 100 MHz reference for its own PLLs and APB port. The two monitor
// APB buses must reach the shell or AFI creation fails.
module cl_malleable_hbm (
    input  logic clk,
    input  logic reset,
    input  logic clk_hbm_ref,
    output logic ready,

    input  logic [32*34-1:0] araddr,
    input  logic [32*4-1:0] arlen,
    input  logic [31:0] arid,
    input  logic [31:0] arvalid,
    output logic [31:0] arready,
    output logic [32*256-1:0] rdata,
    output logic [32*2-1:0] rresp,
    output logic [31:0] rid,
    output logic [31:0] rlast,
    output logic [31:0] rvalid,
    input  logic [31:0] rready,
    input  logic [32*34-1:0] awaddr,
    input  logic [32*4-1:0] awlen,
    input  logic [31:0] awvalid,
    output logic [31:0] awready,
    input  logic [32*256-1:0] wdata,
    input  logic [32*32-1:0] wstrb,
    input  logic [31:0] wlast,
    input  logic [31:0] wvalid,
    output logic [31:0] wready,
    output logic [32*2-1:0] bresp,
    output logic [31:0] bvalid,
    input  logic [31:0] bready,

    input  logic [1:0] mon_preset_n,
    output logic [21:0] mon_paddr [0:1],
    output logic [31:0] mon_pwdata [0:1],
    output logic [31:0] mon_prdata [0:1],
    output logic [1:0] mon_penable,
    output logic [1:0] mon_psel,
    output logic [1:0] mon_pwrite,
    output logic [1:0] mon_pready,
    output logic [1:0] mon_pslverr
);
    logic [5:0] full_rid [0:31];                   // only bit 0 is used
    for (genvar h = 0; h < 32; h++) begin : read_id
        assign rid[h] = full_rid[h][0];
    end

    // The IP trains its memory after the APB reset; ready is both stacks done.
    logic apb_reset_n, axi_reset_n;
    logic [1:0] trained, trained_sync;
    xpm_cdc_async_rst #(.DEST_SYNC_FF(4), .INIT_SYNC_FF(0), .RST_ACTIVE_HIGH(0)) apb_reset_sync (
        .src_arst(!reset), .dest_clk(clk_hbm_ref), .dest_arst(apb_reset_n));
    always_ff @(posedge clk) axi_reset_n <= !reset;
    xpm_cdc_array_single #(.DEST_SYNC_FF(4), .INIT_SYNC_FF(0), .SIM_ASSERT_CHK(0), .SRC_INPUT_REG(0), .WIDTH(2))
        trained_cdc (.src_clk(1'b0), .src_in(trained), .dest_clk(clk), .dest_out(trained_sync));
    always_ff @(posedge clk) ready <= !reset && &trained_sync;

`define HBM_PORT(N, I) \
        .AXI_``N``_ACLK(clk), .AXI_``N``_ARESET_N(axi_reset_n), \
        .AXI_``N``_ARADDR(araddr[34*(I) +: 34]), .AXI_``N``_ARBURST(2'b01), .AXI_``N``_ARID({5'd0, arid[I]}), .AXI_``N``_ARLEN(arlen[4*(I) +: 4]), \
        .AXI_``N``_ARSIZE(3'd5), .AXI_``N``_ARVALID(arvalid[I]), .AXI_``N``_ARREADY(arready[I]), \
        .AXI_``N``_AWADDR(awaddr[34*(I) +: 34]), .AXI_``N``_AWBURST(2'b01), .AXI_``N``_AWID(6'd0), .AXI_``N``_AWLEN(awlen[4*(I) +: 4]), \
        .AXI_``N``_AWSIZE(3'd5), .AXI_``N``_AWVALID(awvalid[I]), .AXI_``N``_AWREADY(awready[I]), \
        .AXI_``N``_WDATA(wdata[256*(I) +: 256]), .AXI_``N``_WDATA_PARITY(32'd0), .AXI_``N``_WSTRB(wstrb[32*(I) +: 32]), \
        .AXI_``N``_WLAST(wlast[I]), .AXI_``N``_WVALID(wvalid[I]), .AXI_``N``_WREADY(wready[I]), \
        .AXI_``N``_RDATA(rdata[256*(I) +: 256]), .AXI_``N``_RDATA_PARITY(), .AXI_``N``_RID(full_rid[I]), .AXI_``N``_RLAST(rlast[I]), \
        .AXI_``N``_RRESP(rresp[2*(I) +: 2]), .AXI_``N``_RVALID(rvalid[I]), .AXI_``N``_RREADY(rready[I]), \
        .AXI_``N``_BID(), .AXI_``N``_BRESP(bresp[2*(I) +: 2]), .AXI_``N``_BVALID(bvalid[I]), .AXI_``N``_BREADY(bready[I]),
`define HBM_STACK(S) \
        .HBM_REF_CLK_``S``(clk_hbm_ref), \
        .APB_``S``_PCLK(clk_hbm_ref), .APB_``S``_PRESET_N(apb_reset_n), .APB_``S``_PADDR(22'd0), .APB_``S``_PWDATA(32'd0), \
        .APB_``S``_PENABLE(1'b0), .APB_``S``_PSEL(1'b0), .APB_``S``_PWRITE(1'b0), .APB_``S``_PRDATA(), \
        .APB_``S``_PREADY(), .APB_``S``_PSLVERR(), .apb_complete_``S``(trained[S]), \
        .MON_APB_``S``_PRESET_N(mon_preset_n[S]), .APB_``S``_PADDR_MON(mon_paddr[S]), .APB_``S``_PWDATA_MON(mon_pwdata[S]), \
        .APB_``S``_PRDATA_MON(mon_prdata[S]), .APB_``S``_PENABLE_MON(mon_penable[S]), .APB_``S``_PSEL_MON(mon_psel[S]), \
        .APB_``S``_PWRITE_MON(mon_pwrite[S]), .APB_``S``_PREADY_MON(mon_pready[S]), .APB_``S``_PSLVERR_MON(mon_pslverr[S]),
    cl_hbm HBM_CORE_I (
        `HBM_PORT(00, 0) `HBM_PORT(01, 1) `HBM_PORT(02, 2) `HBM_PORT(03, 3)
        `HBM_PORT(04, 4) `HBM_PORT(05, 5) `HBM_PORT(06, 6) `HBM_PORT(07, 7)
        `HBM_PORT(08, 8) `HBM_PORT(09, 9) `HBM_PORT(10, 10) `HBM_PORT(11, 11)
        `HBM_PORT(12, 12) `HBM_PORT(13, 13) `HBM_PORT(14, 14) `HBM_PORT(15, 15)
        `HBM_PORT(16, 16) `HBM_PORT(17, 17) `HBM_PORT(18, 18) `HBM_PORT(19, 19)
        `HBM_PORT(20, 20) `HBM_PORT(21, 21) `HBM_PORT(22, 22) `HBM_PORT(23, 23)
        `HBM_PORT(24, 24) `HBM_PORT(25, 25) `HBM_PORT(26, 26) `HBM_PORT(27, 27)
        `HBM_PORT(28, 28) `HBM_PORT(29, 29) `HBM_PORT(30, 30) `HBM_PORT(31, 31)
        `HBM_STACK(0) `HBM_STACK(1)
        .DRAM_0_STAT_CATTRIP(), .DRAM_0_STAT_TEMP(), .DRAM_1_STAT_CATTRIP(), .DRAM_1_STAT_TEMP());
`undef HBM_PORT
`undef HBM_STACK
endmodule
