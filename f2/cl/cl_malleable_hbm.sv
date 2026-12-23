// HBM for the F2 design: AWS's `cl_hbm` IP (16 GiB, two stacks, 32 AXI3 ports,
// global switch on) with the design's PORTS ports placed by hand (ADR-0017).
// AWS's own wrapper joins ports 0..N-1; here lane i sits on port 4i, the first
// of the four pseudo-channels that hold its data, so lane traffic stays local.
//
// All AXI ports run on the 250 MHz main clock, AWS recipe H0's rate. The IP
// needs the 100 MHz reference for its own PLLs and APB port. The two monitor
// APB buses must reach the shell or AFI creation fails.
module cl_malleable_hbm #(
    parameter int PORTS = 11
) (
    input  logic clk,
    input  logic reset,
    input  logic clk_hbm_ref,
    output logic ready,

    input  logic [PORTS*34-1:0] araddr,
    input  logic [PORTS*4-1:0] arlen,
    input  logic [PORTS-1:0] arvalid,
    output logic [PORTS-1:0] arready,
    output logic [PORTS*256-1:0] rdata,
    output logic [PORTS*2-1:0] rresp,
    output logic [PORTS-1:0] rlast,
    output logic [PORTS-1:0] rvalid,
    input  logic [PORTS-1:0] rready,
    input  logic [PORTS*34-1:0] awaddr,
    input  logic [PORTS*4-1:0] awlen,
    input  logic [PORTS-1:0] awvalid,
    output logic [PORTS-1:0] awready,
    input  logic [PORTS*256-1:0] wdata,
    input  logic [PORTS*32-1:0] wstrb,
    input  logic [PORTS-1:0] wlast,
    input  logic [PORTS-1:0] wvalid,
    output logic [PORTS-1:0] wready,
    output logic [PORTS*2-1:0] bresp,
    output logic [PORTS-1:0] bvalid,
    input  logic [PORTS-1:0] bready,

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
    // Design port on each HBM port, or -1. Host, words and ring take free
    // ports in the middle, where the crossing to the rest of the chip is short.
    function automatic int source(input int port);
        case (port)
            14: source = 8;                        // host
            15: source = 9;                        // 32-bit data port
            18: source = 10;                       // command ring
            default: source = port % 4 == 0 ? port / 4 : -1;
        endcase
    endfunction

    logic [33:0] h_araddr [0:31], h_awaddr [0:31];
    logic [3:0] h_arlen [0:31], h_awlen [0:31];
    logic [255:0] h_rdata [0:31], h_wdata [0:31];
    logic [31:0] h_wstrb [0:31];
    logic [1:0] h_rresp [0:31], h_bresp [0:31];
    logic [31:0] h_arvalid, h_arready, h_rlast, h_rvalid, h_rready;
    logic [31:0] h_awvalid, h_awready, h_wlast, h_wvalid, h_wready, h_bvalid, h_bready;
    for (genvar h = 0; h < 32; h++) begin : hbm_port
        localparam int P = source(h);
        if (P >= 0) begin : used
            assign h_araddr[h] = araddr[34*P +: 34];
            assign h_arlen[h] = arlen[4*P +: 4];
            assign h_arvalid[h] = arvalid[P];
            assign arready[P] = h_arready[h];
            assign rdata[256*P +: 256] = h_rdata[h];
            assign rresp[2*P +: 2] = h_rresp[h];
            assign rlast[P] = h_rlast[h];
            assign rvalid[P] = h_rvalid[h];
            assign h_rready[h] = rready[P];
            assign h_awaddr[h] = awaddr[34*P +: 34];
            assign h_awlen[h] = awlen[4*P +: 4];
            assign h_awvalid[h] = awvalid[P];
            assign awready[P] = h_awready[h];
            assign h_wdata[h] = wdata[256*P +: 256];
            assign h_wstrb[h] = wstrb[32*P +: 32];
            assign h_wlast[h] = wlast[P];
            assign h_wvalid[h] = wvalid[P];
            assign wready[P] = h_wready[h];
            assign bresp[2*P +: 2] = h_bresp[h];
            assign bvalid[P] = h_bvalid[h];
            assign h_bready[h] = bready[P];
        end else begin : idle
            assign h_araddr[h] = '0;
            assign h_arlen[h] = '0;
            assign h_arvalid[h] = 1'b0;
            assign h_rready[h] = 1'b0;
            assign h_awaddr[h] = '0;
            assign h_awlen[h] = '0;
            assign h_awvalid[h] = 1'b0;
            assign h_wdata[h] = '0;
            assign h_wstrb[h] = '0;
            assign h_wlast[h] = 1'b0;
            assign h_wvalid[h] = 1'b0;
            assign h_bready[h] = 1'b0;
        end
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
        .AXI_``N``_ARADDR(h_araddr[I]), .AXI_``N``_ARBURST(2'b01), .AXI_``N``_ARID(6'd0), .AXI_``N``_ARLEN(h_arlen[I]), \
        .AXI_``N``_ARSIZE(3'd5), .AXI_``N``_ARVALID(h_arvalid[I]), .AXI_``N``_ARREADY(h_arready[I]), \
        .AXI_``N``_AWADDR(h_awaddr[I]), .AXI_``N``_AWBURST(2'b01), .AXI_``N``_AWID(6'd0), .AXI_``N``_AWLEN(h_awlen[I]), \
        .AXI_``N``_AWSIZE(3'd5), .AXI_``N``_AWVALID(h_awvalid[I]), .AXI_``N``_AWREADY(h_awready[I]), \
        .AXI_``N``_WDATA(h_wdata[I]), .AXI_``N``_WDATA_PARITY(32'd0), .AXI_``N``_WSTRB(h_wstrb[I]), \
        .AXI_``N``_WLAST(h_wlast[I]), .AXI_``N``_WVALID(h_wvalid[I]), .AXI_``N``_WREADY(h_wready[I]), \
        .AXI_``N``_RDATA(h_rdata[I]), .AXI_``N``_RDATA_PARITY(), .AXI_``N``_RID(), .AXI_``N``_RLAST(h_rlast[I]), \
        .AXI_``N``_RRESP(h_rresp[I]), .AXI_``N``_RVALID(h_rvalid[I]), .AXI_``N``_RREADY(h_rready[I]), \
        .AXI_``N``_BID(), .AXI_``N``_BRESP(h_bresp[I]), .AXI_``N``_BVALID(h_bvalid[I]), .AXI_``N``_BREADY(h_bready[I]),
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
