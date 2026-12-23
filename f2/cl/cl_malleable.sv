// AWS F2 custom logic top (Small Shell). Everything that computes is in
// rtl/f2/f2_core.sv, which is verified in simulation; this file joins it to the
// shell's ports and the HBM IP and ties off what the design does not use.
// Port names come from the AWS HDK's cl_ports.vh; no AWS source is copied here.
module cl_malleable (
    `include "cl_ports.vh"
);
`include "cl_id_defines.vh"

    localparam int PORTS = 32;

    // ----- Not used: status, DMA hints, PCIM, SDA, interrupts, JTAG, PCIe pins -----
    always_comb begin
        cl_sh_flr_done = 1'b1;
        cl_sh_status0 = '0;
        cl_sh_status1 = '0;
        cl_sh_status2 = '0;
        cl_sh_id0 = `CL_SH_ID0;
        cl_sh_id1 = `CL_SH_ID1;
        cl_sh_dma_wr_full = 1'b0;
        cl_sh_dma_rd_full = 1'b0;
        cl_sh_apppf_irq_req = '0;
        tdo = 1'b0;
        PCIE_EP_TXP = '0;
        PCIE_EP_TXN = '0;
        PCIE_RP_PERSTN = 1'b0;
        PCIE_RP_TXP = '0;
        PCIE_RP_TXN = '0;
    end
    always_comb begin
        cl_sh_pcim_awid = '0;
        cl_sh_pcim_awaddr = '0;
        cl_sh_pcim_awlen = '0;
        cl_sh_pcim_awsize = '0;
        cl_sh_pcim_awburst = '0;
        cl_sh_pcim_awcache = '0;
        cl_sh_pcim_awlock = '0;
        cl_sh_pcim_awprot = '0;
        cl_sh_pcim_awqos = '0;
        cl_sh_pcim_awuser = '0;
        cl_sh_pcim_awvalid = 1'b0;
        cl_sh_pcim_wid = '0;
        cl_sh_pcim_wdata = '0;
        cl_sh_pcim_wstrb = '0;
        cl_sh_pcim_wlast = 1'b0;
        cl_sh_pcim_wuser = '0;
        cl_sh_pcim_wvalid = 1'b0;
        cl_sh_pcim_bready = 1'b0;
        cl_sh_pcim_arid = '0;
        cl_sh_pcim_araddr = '0;
        cl_sh_pcim_arlen = '0;
        cl_sh_pcim_arsize = '0;
        cl_sh_pcim_arburst = '0;
        cl_sh_pcim_arcache = '0;
        cl_sh_pcim_arlock = '0;
        cl_sh_pcim_arprot = '0;
        cl_sh_pcim_arqos = '0;
        cl_sh_pcim_aruser = '0;
        cl_sh_pcim_arvalid = 1'b0;
        cl_sh_pcim_rready = 1'b0;
    end
    always_comb begin
        cl_sda_awready = 1'b0;
        cl_sda_wready = 1'b0;
        cl_sda_bresp = '0;
        cl_sda_bvalid = 1'b0;
        cl_sda_arready = 1'b0;
        cl_sda_rdata = '0;
        cl_sda_rresp = '0;
        cl_sda_rvalid = 1'b0;
    end

    // The shell needs its DDR block instantiated even with no DIMM in use.
    sh_ddr #(.DDR_PRESENT(0)) SH_DDR (
        .clk(clk_main_a0), .rst_n(), .stat_clk(clk_main_a0), .stat_rst_n(),
        .CLK_DIMM_DP(CLK_DIMM_DP), .CLK_DIMM_DN(CLK_DIMM_DN), .M_ACT_N(M_ACT_N), .M_MA(M_MA), .M_BA(M_BA),
        .M_BG(M_BG), .M_CKE(M_CKE), .M_ODT(M_ODT), .M_CS_N(M_CS_N), .M_CLK_DN(M_CLK_DN), .M_CLK_DP(M_CLK_DP),
        .M_PAR(M_PAR), .M_DQ(M_DQ), .M_ECC(M_ECC), .M_DQS_DP(M_DQS_DP), .M_DQS_DN(M_DQS_DN),
        .cl_RST_DIMM_N(RST_DIMM_N),
        .cl_sh_ddr_axi_awid(), .cl_sh_ddr_axi_awaddr(), .cl_sh_ddr_axi_awlen(), .cl_sh_ddr_axi_awsize(),
        .cl_sh_ddr_axi_awvalid(), .cl_sh_ddr_axi_awburst(), .cl_sh_ddr_axi_awuser(), .cl_sh_ddr_axi_awready(),
        .cl_sh_ddr_axi_wdata(), .cl_sh_ddr_axi_wstrb(), .cl_sh_ddr_axi_wlast(), .cl_sh_ddr_axi_wvalid(),
        .cl_sh_ddr_axi_wready(), .cl_sh_ddr_axi_bid(), .cl_sh_ddr_axi_bresp(), .cl_sh_ddr_axi_bvalid(),
        .cl_sh_ddr_axi_bready(), .cl_sh_ddr_axi_arid(), .cl_sh_ddr_axi_araddr(), .cl_sh_ddr_axi_arlen(),
        .cl_sh_ddr_axi_arsize(), .cl_sh_ddr_axi_arvalid(), .cl_sh_ddr_axi_arburst(), .cl_sh_ddr_axi_aruser(),
        .cl_sh_ddr_axi_arready(), .cl_sh_ddr_axi_rid(), .cl_sh_ddr_axi_rdata(), .cl_sh_ddr_axi_rresp(),
        .cl_sh_ddr_axi_rlast(), .cl_sh_ddr_axi_rvalid(), .cl_sh_ddr_axi_rready(),
        .sh_ddr_stat_bus_addr(), .sh_ddr_stat_bus_wdata(), .sh_ddr_stat_bus_wr(), .sh_ddr_stat_bus_rd(),
        .sh_ddr_stat_bus_ack(), .sh_ddr_stat_bus_rdata(), .ddr_sh_stat_int(), .sh_cl_ddr_is_ready());
    always_comb begin
        cl_sh_ddr_stat_ack = 1'b0;
        cl_sh_ddr_stat_rdata = '0;
        cl_sh_ddr_stat_int = '0;
    end

    // ----- Reset, registered along the way to the core -----
    logic [2:0] reset_pipe;
    logic core_reset_in, hbm_reset_in;
    always_ff @(posedge clk_main_a0) begin
        reset_pipe <= {reset_pipe[1:0], !rst_main_n};
        core_reset_in <= reset_pipe[2];
        hbm_reset_in <= reset_pipe[2];
    end

    // ----- HBM -----
    logic [PORTS*34-1:0] araddr, awaddr;
    logic [PORTS*4-1:0] arlen, awlen;
    logic [PORTS*256-1:0] rdata, wdata;
    logic [PORTS*32-1:0] wstrb;
    logic [PORTS*2-1:0] rresp, bresp;
    logic [PORTS-1:0] arid, rid, arvalid, arready, rlast, rvalid, rready;
    logic [PORTS-1:0] awvalid, awready, wlast, wvalid, wready, bvalid, bready;
    logic hbm_ready;
    logic [21:0] mon_paddr [0:1];
    logic [31:0] mon_pwdata [0:1], mon_prdata [0:1];
    logic [1:0] mon_penable, mon_psel, mon_pwrite, mon_pready, mon_pslverr;
    cl_malleable_hbm CL_HBM (
        .clk(clk_main_a0), .reset(hbm_reset_in), .clk_hbm_ref(clk_hbm_ref), .ready(hbm_ready),
        .araddr(araddr), .arlen(arlen), .arid(arid), .arvalid(arvalid), .arready(arready), .rdata(rdata), .rresp(rresp),
        .rid(rid), .rlast(rlast), .rvalid(rvalid), .rready(rready), .awaddr(awaddr), .awlen(awlen), .awvalid(awvalid),
        .awready(awready), .wdata(wdata), .wstrb(wstrb), .wlast(wlast), .wvalid(wvalid), .wready(wready),
        .bresp(bresp), .bvalid(bvalid), .bready(bready),
        .mon_preset_n({hbm_apb_preset_n_1, hbm_apb_preset_n_0}), .mon_paddr(mon_paddr), .mon_pwdata(mon_pwdata),
        .mon_prdata(mon_prdata), .mon_penable(mon_penable), .mon_psel(mon_psel), .mon_pwrite(mon_pwrite),
        .mon_pready(mon_pready), .mon_pslverr(mon_pslverr));
    always_comb begin
        hbm_apb_paddr_0 = mon_paddr[0];
        hbm_apb_pprot_0 = '0;
        hbm_apb_psel_0 = mon_psel[0];
        hbm_apb_penable_0 = mon_penable[0];
        hbm_apb_pwrite_0 = mon_pwrite[0];
        hbm_apb_pwdata_0 = mon_pwdata[0];
        hbm_apb_pstrb_0 = '0;
        hbm_apb_pready_0 = mon_pready[0];
        hbm_apb_prdata_0 = mon_prdata[0];
        hbm_apb_pslverr_0 = mon_pslverr[0];
        hbm_apb_paddr_1 = mon_paddr[1];
        hbm_apb_pprot_1 = '0;
        hbm_apb_psel_1 = mon_psel[1];
        hbm_apb_penable_1 = mon_penable[1];
        hbm_apb_pwrite_1 = mon_pwrite[1];
        hbm_apb_pwdata_1 = mon_pwdata[1];
        hbm_apb_pstrb_1 = '0;
        hbm_apb_pready_1 = mon_pready[1];
        hbm_apb_prdata_1 = mon_prdata[1];
        hbm_apb_pslverr_1 = mon_pslverr[1];
    end

    // ----- The design -----
    f2_core #(.PORTS(PORTS), .KV8(1), .INPUTS(4), .SIDES(2), .BATCHED(1), .PICK(1)) CORE (
        .clk(clk_main_a0), .reset(core_reset_in), .hbm_ready(hbm_ready),
        .ocl_awaddr(ocl_cl_awaddr), .ocl_awvalid(ocl_cl_awvalid), .ocl_awready(cl_ocl_awready),
        .ocl_wdata(ocl_cl_wdata), .ocl_wstrb(ocl_cl_wstrb), .ocl_wvalid(ocl_cl_wvalid), .ocl_wready(cl_ocl_wready),
        .ocl_bresp(cl_ocl_bresp), .ocl_bvalid(cl_ocl_bvalid), .ocl_bready(ocl_cl_bready),
        .ocl_araddr(ocl_cl_araddr), .ocl_arvalid(ocl_cl_arvalid), .ocl_arready(cl_ocl_arready),
        .ocl_rdata(cl_ocl_rdata), .ocl_rresp(cl_ocl_rresp), .ocl_rvalid(cl_ocl_rvalid), .ocl_rready(ocl_cl_rready),
        .pcis_awid(sh_cl_dma_pcis_awid), .pcis_awaddr(sh_cl_dma_pcis_awaddr), .pcis_awlen(sh_cl_dma_pcis_awlen),
        .pcis_awvalid(sh_cl_dma_pcis_awvalid), .pcis_awready(cl_sh_dma_pcis_awready),
        .pcis_wdata(sh_cl_dma_pcis_wdata), .pcis_wstrb(sh_cl_dma_pcis_wstrb), .pcis_wlast(sh_cl_dma_pcis_wlast),
        .pcis_wvalid(sh_cl_dma_pcis_wvalid), .pcis_wready(cl_sh_dma_pcis_wready), .pcis_bid(cl_sh_dma_pcis_bid),
        .pcis_bresp(cl_sh_dma_pcis_bresp), .pcis_bvalid(cl_sh_dma_pcis_bvalid), .pcis_bready(sh_cl_dma_pcis_bready),
        .pcis_arid(sh_cl_dma_pcis_arid), .pcis_araddr(sh_cl_dma_pcis_araddr), .pcis_arlen(sh_cl_dma_pcis_arlen),
        .pcis_arvalid(sh_cl_dma_pcis_arvalid), .pcis_arready(cl_sh_dma_pcis_arready), .pcis_rid(cl_sh_dma_pcis_rid),
        .pcis_rdata(cl_sh_dma_pcis_rdata), .pcis_rresp(cl_sh_dma_pcis_rresp), .pcis_rlast(cl_sh_dma_pcis_rlast),
        .pcis_rvalid(cl_sh_dma_pcis_rvalid), .pcis_rready(sh_cl_dma_pcis_rready),
        .hbm_araddr(araddr), .hbm_arlen(arlen), .hbm_arid(arid), .hbm_arvalid(arvalid), .hbm_arready(arready), .hbm_rdata(rdata),
        .hbm_rresp(rresp), .hbm_rid(rid), .hbm_rlast(rlast), .hbm_rvalid(rvalid), .hbm_rready(rready), .hbm_awaddr(awaddr),
        .hbm_awlen(awlen), .hbm_awvalid(awvalid), .hbm_awready(awready), .hbm_wdata(wdata), .hbm_wstrb(wstrb),
        .hbm_wlast(wlast), .hbm_wvalid(wvalid), .hbm_wready(wready), .hbm_bresp(bresp), .hbm_bvalid(bvalid),
        .hbm_bready(bready));
    assign cl_sh_dma_pcis_ruser = '0;
    // Virtual LED 0 lights when HBM has trained.
    always_ff @(posedge clk_main_a0) cl_sh_status_vled <= {15'd0, hbm_ready};
endmodule
