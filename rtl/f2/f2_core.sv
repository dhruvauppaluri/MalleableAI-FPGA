`timescale 1ns/1ps

// Everything between the AWS shell and the HBM ports (ADR-0017), with no vendor
// primitive so that it simulates as is. One 250 MHz clock and all 32 HBM ports,
// 256-bit AXI3 with physical addresses. Every port feeds the weight engine from its
// own pseudo-channel (ADR-0018). Eleven of them also serve a unit:
//   0 .. LANES-1   the core's sequence-state lanes
//   LANES          host memory access (PCIS)
//   LANES+1        the core's 32-bit data port
//   LANES+2        command ring fetch
// HBM's switch lets every unit reach the memory it needs. The host may use
// memory while the core is held in reset.
module f2_core #(
    parameter integer HBM_LANES = 8,
    parameter integer STREAM_BYTES = 128,          // sequence-state beats
    parameter integer HEAD_DIM = 128,
    parameter integer LOCAL_WORDS = 65536,
    parameter integer SCORE_WORDS = 4096,
    parameter integer INPUTS = 2,                  // vectors a weight pass serves, 2, 4 or 6
    parameter integer SIDES = 1,                   // position lanes (ADR-0021)
    parameter integer BATCHED = 0,                 // batched vector commands (ADR-0022)
    parameter integer PICK = 0,                    // two-stage output head (ADR-0024)
    parameter integer KV8 = 0,                     // byte key and value cache (ADR-0019)
    parameter integer SEQ_LAYERS = 28,
    parameter integer VECTOR_LANES = 16,
    parameter integer SCRATCH_ULTRA = 1,
    parameter integer RING_LG = 10,
    parameter integer ID_BITS = 16,
    parameter integer PORTS = 32
) (
    input wire clk,
    input wire reset,
    input wire hbm_ready,

    // OCL, AXI4-Lite.
    input wire [31:0] ocl_awaddr,
    input wire ocl_awvalid,
    output wire ocl_awready,
    input wire [31:0] ocl_wdata,
    input wire [3:0] ocl_wstrb,
    input wire ocl_wvalid,
    output wire ocl_wready,
    output wire [1:0] ocl_bresp,
    output wire ocl_bvalid,
    input wire ocl_bready,
    input wire [31:0] ocl_araddr,
    input wire ocl_arvalid,
    output wire ocl_arready,
    output wire [31:0] ocl_rdata,
    output wire [1:0] ocl_rresp,
    output wire ocl_rvalid,
    input wire ocl_rready,

    // PCIS, AXI4, 512 bits.
    input wire [ID_BITS-1:0] pcis_awid,
    input wire [63:0] pcis_awaddr,
    input wire [7:0] pcis_awlen,
    input wire pcis_awvalid,
    output wire pcis_awready,
    input wire [511:0] pcis_wdata,
    input wire [63:0] pcis_wstrb,
    input wire pcis_wlast,
    input wire pcis_wvalid,
    output wire pcis_wready,
    output wire [ID_BITS-1:0] pcis_bid,
    output wire [1:0] pcis_bresp,
    output wire pcis_bvalid,
    input wire pcis_bready,
    input wire [ID_BITS-1:0] pcis_arid,
    input wire [63:0] pcis_araddr,
    input wire [7:0] pcis_arlen,
    input wire pcis_arvalid,
    output wire pcis_arready,
    output wire [ID_BITS-1:0] pcis_rid,
    output wire [511:0] pcis_rdata,
    output wire [1:0] pcis_rresp,
    output wire pcis_rlast,
    output wire pcis_rvalid,
    input wire pcis_rready,

    // HBM ports. Every burst is INCR with 32-byte beats. Writes use AXI ID 0.
    output wire [PORTS*34-1:0] hbm_araddr,
    output wire [PORTS*4-1:0] hbm_arlen,
    output wire [PORTS-1:0] hbm_arid,
    output wire [PORTS-1:0] hbm_arvalid,
    input wire [PORTS-1:0] hbm_arready,
    input wire [PORTS*256-1:0] hbm_rdata,
    input wire [PORTS*2-1:0] hbm_rresp,
    input wire [PORTS-1:0] hbm_rid,
    input wire [PORTS-1:0] hbm_rlast,
    input wire [PORTS-1:0] hbm_rvalid,
    output wire [PORTS-1:0] hbm_rready,
    output wire [PORTS*34-1:0] hbm_awaddr,
    output wire [PORTS*4-1:0] hbm_awlen,
    output wire [PORTS-1:0] hbm_awvalid,
    input wire [PORTS-1:0] hbm_awready,
    output wire [PORTS*256-1:0] hbm_wdata,
    output wire [PORTS*32-1:0] hbm_wstrb,
    output wire [PORTS-1:0] hbm_wlast,
    output wire [PORTS-1:0] hbm_wvalid,
    input wire [PORTS-1:0] hbm_wready,
    input wire [PORTS*2-1:0] hbm_bresp,
    input wire [PORTS-1:0] hbm_bvalid,
    output wire [PORTS-1:0] hbm_bready
);
    `include "f2_address_map.svh"
    localparam integer L = HBM_LANES;
    localparam integer HOST = L, WORD = L + 1, RING = L + 2, UNITS = L + 3;
    localparam integer WEIGHT_BYTES = 32 * PORTS;
    localparam integer RATIO = STREAM_BYTES / 32;
    localparam integer CORE_MAX_BURST = 128;
    localparam [31:0] SHAPE = {8'(RING_LG), 8'($clog2(WEIGHT_BYTES)), 16'(HBM_LANES)};

    // The map gives each of eight lanes 4 KB stripes and its own 2 GB.
    initial if (PORTS != 32 || HBM_LANES != 8 || (STREAM_BYTES != 32 && STREAM_BYTES != 64 && STREAM_BYTES != 128))
        $fatal(1, "f2_core needs 32 ports, 8 HBM lanes and 32, 64 or 128 stream bytes");

    // ----- Port wiring before the register slices, logical addresses -----
    wire [33:0] p_araddr [0:UNITS-1], p_awaddr [0:UNITS-1];
    wire [3:0] p_arlen [0:UNITS-1], p_awlen [0:UNITS-1];
    wire [255:0] p_rdata [0:UNITS-1], p_wdata [0:UNITS-1];
    wire [31:0] p_wstrb [0:UNITS-1];
    wire [1:0] p_rresp [0:UNITS-1], p_bresp [0:UNITS-1];
    wire [UNITS-1:0] p_arvalid, p_arready, p_rlast, p_rvalid, p_rready;
    wire [UNITS-1:0] p_awvalid, p_awready, p_wlast, p_wvalid, p_wready, p_bvalid, p_bready;
    reg [UNITS-1:0] port_error;
    // The same after the slices, physical addresses.
    wire [UNITS*34-1:0] q_araddr, q_awaddr;
    wire [UNITS*4-1:0] q_arlen, q_awlen;
    wire [UNITS*256-1:0] q_rdata, q_wdata;
    wire [UNITS*32-1:0] q_wstrb;
    wire [UNITS*2-1:0] q_rresp, q_bresp;
    wire [UNITS-1:0] q_arvalid, q_arready, q_rlast, q_rvalid, q_rready;
    wire [UNITS-1:0] q_awvalid, q_awready, q_wlast, q_wvalid, q_wready, q_bvalid, q_bready;

    // ----- Resets -----
    // Host memory access runs whenever HBM does. A core reset first drains the core's
    // ports: no new address is accepted, the data owed to accepted writes still
    // goes out, and late read data is dropped. Otherwise an answer to the old run
    // could reach the next one. The host can force the reset if HBM never answers.
    wire reset_request, reset_force;
    reg memory_open, memory_reset, core_hold, drain;
    reg [4:0] drained;                             // covers the delay of memory_open
    (* max_fanout = 512 *) reg core_reset;
    always @(posedge clk) begin
        memory_reset <= reset || !hbm_ready;
        drain <= reset_request && !core_hold && !memory_reset;
        drained <= drain ? {drained[3:0], 1'b1} : 5'd0;
        core_hold <= memory_reset || (reset_request &&
                     (core_hold || reset_force || (drained[4] && !memory_open)));
        core_reset <= core_hold;
    end

    wire [UNITS-1:0] opens;
    genvar g;
    generate for (g = 0; g < UNITS; g = g + 1) begin : port
        // The host port outlives a core reset; the others start over with it.
        // Each has its own copy of the reset, in step with core_reset.
        wire port_reset;
        if (g == HOST) begin : host_reset
            assign port_reset = memory_reset;
        end else begin : unit_reset
            (* keep = "true" *) reg near_reset;
            always @(posedge clk) near_reset <= core_hold;
            assign port_reset = near_reset;
        end
        wire aw_valid, aw_taken, w_valid, w_taken;
        wire [37:0] aw_data;
        wire [288:0] w_data;
        reg stop;
        always @(posedge clk) stop <= g != HOST && drain;
        reg [7:0] reads, writes, owed;             // open bursts; writes still owed data
        reg open, data_ok;
        wire ar_ready, aw_ready, w_ready, r_valid, b_valid;
        wire ar_go = p_arvalid[g] && p_arready[g];
        wire aw_go = p_awvalid[g] && p_awready[g];
        wire w_go = p_wvalid[g] && p_wready[g];
        wire r_go = r_valid && (p_rready[g] || stop);
        wire b_go = b_valid && (p_bready[g] || stop);
        assign p_arready[g] = ar_ready && !stop;
        assign p_awready[g] = aw_ready && !stop;
        assign p_wready[g] = w_ready && data_ok;
        assign p_rvalid[g] = r_valid && !stop;
        assign p_bvalid[g] = b_valid && !stop;
        axi_slice #(38) ar (.clk(clk), .reset(port_reset), .s_valid(p_arvalid[g] && !stop), .s_ready(ar_ready),
            .s_data({p_arlen[g], f2_physical(p_araddr[g])}), .m_valid(q_arvalid[g]), .m_ready(q_arready[g]),
            .m_data({q_arlen[4*g +: 4], q_araddr[34*g +: 34]}));
        axi_slice #(38) aw (.clk(clk), .reset(port_reset), .s_valid(p_awvalid[g] && !stop), .s_ready(aw_ready),
            .s_data({p_awlen[g], f2_physical(p_awaddr[g])}), .m_valid(aw_valid), .m_ready(aw_taken), .m_data(aw_data));
        axi_end #(38) aw_end (.clk(clk), .reset(port_reset), .s_valid(aw_valid), .s_ready(aw_taken), .s_data(aw_data),
            .m_valid(q_awvalid[g]), .m_ready(q_awready[g]), .m_data({q_awlen[4*g +: 4], q_awaddr[34*g +: 34]}));
        axi_slices #(289, g == HOST ? 3 : 1) w (.clk(clk), .reset(port_reset), .s_valid(p_wvalid[g] && data_ok), .s_ready(w_ready),
            .s_data({p_wlast[g], p_wstrb[g], p_wdata[g]}), .m_valid(w_valid), .m_ready(w_taken), .m_data(w_data));
        axi_end #(289) w_end (.clk(clk), .reset(port_reset), .s_valid(w_valid), .s_ready(w_taken), .s_data(w_data),
            .m_valid(q_wvalid[g]), .m_ready(q_wready[g]), .m_data({q_wlast[g], q_wstrb[32*g +: 32], q_wdata[256*g +: 256]}));
        // Read data: one stage at the HBM port, two at a unit, so the two dies can differ.
        axi_slices #(259, g == HOST ? 1 : 2) r (.clk(clk), .reset(port_reset), .s_valid(q_rvalid[g]), .s_ready(q_rready[g]),
            .s_data({q_rlast[g], q_rresp[2*g +: 2], q_rdata[256*g +: 256]}), .m_valid(r_valid),
            .m_ready(p_rready[g] || stop), .m_data({p_rlast[g], p_rresp[g], p_rdata[g]}));
        axi_slice #(2) b (.clk(clk), .reset(port_reset), .s_valid(q_bvalid[g]), .s_ready(q_bready[g]),
            .s_data(q_bresp[2*g +: 2]), .m_valid(b_valid), .m_ready(p_bready[g] || stop), .m_data(p_bresp[g]));

        // Data never goes out ahead of its address, so a drain leaves none behind.
        wire [7:0] owed_next = owed + 8'(aw_go) - 8'(w_go && p_wlast[g]);
        assign opens[g] = open;
        always @(posedge clk) begin
            port_error[g] <= !port_reset && ((r_go && p_rresp[g] != 0) || (b_go && p_bresp[g] != 0));
            if (port_reset) begin
                reads <= 0;
                writes <= 0;
                owed <= 0;
                data_ok <= 0;
                open <= 0;
            end else begin
                reads <= reads + 8'(ar_go) - 8'(r_go && p_rlast[g]);
                writes <= writes + 8'(aw_go) - 8'(b_go);
                owed <= owed_next;
                data_ok <= owed_next != 0;
                open <= reads != 0 || writes != 0;
            end
        end
    end endgenerate

    // ----- HBM ports: a weight slice on each, some shared with a unit -----
    // Lane i sits on port 4i, the first of its four pseudo-channels. Host, words
    // and ring take ports in the middle, close to the rest of the chip.
    function automatic integer unit_at(input integer port_index);
        case (port_index)
            14: unit_at = HOST;
            15: unit_at = WORD;
            18: unit_at = RING;
            default: unit_at = port_index % 4 == 0 ? port_index / 4 : -1;
        endcase
    endfunction
    wire [PORTS*29-1:0] w_araddr;
    wire [PORTS*4-1:0] w_arlen;
    wire [PORTS-1:0] w_arvalid, w_arready, w_rerror, w_rlast, w_rvalid, weight_open, weight_error;
    wire [PORTS*256-1:0] w_rdata;
    reg weight_stop, weights_open, weights_error;
    generate for (g = 0; g < PORTS; g = g + 1) begin : hbm_port
        localparam integer U = unit_at(g);
        localparam integer V = U < 0 ? 0 : U;
        wire a_arready, a_rvalid;
        wire [258:0] a_r;
        hbm_port_share #(.PORT(g), .UNIT(U >= 0 ? 1 : 0)) share (
            .clk(clk), .reset(memory_reset), .weight_stop(weight_stop), .weight_open(weight_open[g]),
            .weight_error(weight_error[g]),
            .a_ar({q_arlen[4*V +: 4], q_araddr[34*V +: 34]}), .a_arvalid(U >= 0 && q_arvalid[V]), .a_arready(a_arready),
            .a_r(a_r), .a_rvalid(a_rvalid), .a_rready(q_rready[V]),
            .b_araddr(w_araddr[29*g +: 29]), .b_arlen(w_arlen[4*g +: 4]), .b_arvalid(w_arvalid[g]),
            .b_arready(w_arready[g]), .b_rdata(w_rdata[256*g +: 256]), .b_rerror(w_rerror[g]), .b_rlast(w_rlast[g]),
            .b_rvalid(w_rvalid[g]),
            .m_araddr(hbm_araddr[34*g +: 34]), .m_arlen(hbm_arlen[4*g +: 4]), .m_arid(hbm_arid[g]),
            .m_arvalid(hbm_arvalid[g]), .m_arready(hbm_arready[g]), .m_rdata(hbm_rdata[256*g +: 256]),
            .m_rresp(hbm_rresp[2*g +: 2]), .m_rid(hbm_rid[g]), .m_rlast(hbm_rlast[g]), .m_rvalid(hbm_rvalid[g]),
            .m_rready(hbm_rready[g]));
        if (U >= 0) begin : used
            assign q_arready[U] = a_arready;
            assign q_rvalid[U] = a_rvalid;
            assign {q_rlast[U], q_rresp[2*U +: 2], q_rdata[256*U +: 256]} = a_r;
            assign hbm_awaddr[34*g +: 34] = q_awaddr[34*U +: 34];
            assign hbm_awlen[4*g +: 4] = q_awlen[4*U +: 4];
            assign hbm_awvalid[g] = q_awvalid[U];
            assign q_awready[U] = hbm_awready[g];
            assign hbm_wdata[256*g +: 256] = q_wdata[256*U +: 256];
            assign hbm_wstrb[32*g +: 32] = q_wstrb[32*U +: 32];
            assign hbm_wlast[g] = q_wlast[U];
            assign hbm_wvalid[g] = q_wvalid[U];
            assign q_wready[U] = hbm_wready[g];
            assign q_bresp[2*U +: 2] = hbm_bresp[2*g +: 2];
            assign q_bvalid[U] = hbm_bvalid[g];
            assign hbm_bready[g] = q_bready[U];
        end else begin : reads_only
            assign hbm_awaddr[34*g +: 34] = '0;
            assign hbm_awlen[4*g +: 4] = '0;
            assign hbm_awvalid[g] = 1'b0;
            assign hbm_wdata[256*g +: 256] = '0;
            assign hbm_wstrb[32*g +: 32] = '0;
            assign hbm_wlast[g] = 1'b0;
            assign hbm_wvalid[g] = 1'b0;
            assign hbm_bready[g] = 1'b0;
        end
    end endgenerate
    // The host's own traffic does not hold up a core reset.
    always @(posedge clk) begin
        // The weight ports hold their own copy of the reset, a cycle late, so the stop lasts
        // as long as the reset. Otherwise each could send one more read as the reset begins.
        weight_stop <= drain || core_hold;
        weights_open <= |weight_open;
        weights_error <= |weight_error;
        memory_open <= weights_open || |(opens & ~(UNITS'(1) << HOST));
    end

`ifndef SYNTHESIS
    always @(posedge clk)
        if (core_reset && |(w_arvalid & w_arready)) $fatal(1, "weight read accepted during a core reset");
`endif

    // ----- Host -----
    // Register slices next to the shell's PCIS port, then the bridge.
    localparam integer AX = ID_BITS + 72;
    wire [AX-1:0] h_aw, h_ar;
    wire [576:0] h_w;
    wire [ID_BITS+1:0] h_b;
    wire [ID_BITS+514:0] h_r;
    wire h_awvalid, h_awready, h_wvalid, h_wready, h_bvalid, h_bready;
    wire h_arvalid, h_arready, h_rvalid, h_rready;
    axi_slices #(AX) pcis_aw (.clk(clk), .reset(memory_reset), .s_valid(pcis_awvalid), .s_ready(pcis_awready),
        .s_data({pcis_awid, pcis_awlen, pcis_awaddr}), .m_valid(h_awvalid), .m_ready(h_awready), .m_data(h_aw));
    axi_slices #(577, 5) pcis_w (.clk(clk), .reset(memory_reset), .s_valid(pcis_wvalid), .s_ready(pcis_wready),
        .s_data({pcis_wlast, pcis_wstrb, pcis_wdata}), .m_valid(h_wvalid), .m_ready(h_wready), .m_data(h_w));
    axi_slices #(ID_BITS+2) pcis_b (.clk(clk), .reset(memory_reset), .s_valid(h_bvalid), .s_ready(h_bready),
        .s_data(h_b), .m_valid(pcis_bvalid), .m_ready(pcis_bready), .m_data({pcis_bid, pcis_bresp}));
    axi_slices #(AX) pcis_ar (.clk(clk), .reset(memory_reset), .s_valid(pcis_arvalid), .s_ready(pcis_arready),
        .s_data({pcis_arid, pcis_arlen, pcis_araddr}), .m_valid(h_arvalid), .m_ready(h_arready), .m_data(h_ar));
    axi_slices #(ID_BITS+515) pcis_r (.clk(clk), .reset(memory_reset), .s_valid(h_rvalid), .s_ready(h_rready),
        .s_data(h_r), .m_valid(pcis_rvalid), .m_ready(pcis_rready),
        .m_data({pcis_rid, pcis_rresp, pcis_rlast, pcis_rdata}));

    wire range_error;
    f2_host_bridge #(.ID_BITS(ID_BITS)) host (
        .clk(clk), .reset(memory_reset), .range_error(range_error),
        .s_awid(h_aw[AX-1 -: ID_BITS]), .s_awaddr(h_aw[63:0]), .s_awlen(h_aw[71:64]), .s_awvalid(h_awvalid),
        .s_awready(h_awready), .s_wdata(h_w[511:0]), .s_wstrb(h_w[575:512]), .s_wlast(h_w[576]),
        .s_wvalid(h_wvalid), .s_wready(h_wready), .s_bid(h_b[ID_BITS+1:2]), .s_bresp(h_b[1:0]),
        .s_bvalid(h_bvalid), .s_bready(h_bready), .s_arid(h_ar[AX-1 -: ID_BITS]), .s_araddr(h_ar[63:0]),
        .s_arlen(h_ar[71:64]), .s_arvalid(h_arvalid), .s_arready(h_arready), .s_rid(h_r[ID_BITS+514:515]),
        .s_rdata(h_r[511:0]), .s_rresp(h_r[514:513]), .s_rlast(h_r[512]), .s_rvalid(h_rvalid),
        .s_rready(h_rready),
        .m_araddr(p_araddr[HOST]), .m_arlen(p_arlen[HOST]), .m_arvalid(p_arvalid[HOST]), .m_arready(p_arready[HOST]),
        .m_rdata(p_rdata[HOST]), .m_rresp(p_rresp[HOST]), .m_rlast(p_rlast[HOST]), .m_rvalid(p_rvalid[HOST]),
        .m_rready(p_rready[HOST]), .m_awaddr(p_awaddr[HOST]), .m_awlen(p_awlen[HOST]), .m_awvalid(p_awvalid[HOST]),
        .m_awready(p_awready[HOST]), .m_wdata(p_wdata[HOST]), .m_wstrb(p_wstrb[HOST]), .m_wlast(p_wlast[HOST]),
        .m_wvalid(p_wvalid[HOST]), .m_wready(p_wready[HOST]), .m_bresp(p_bresp[HOST]), .m_bvalid(p_bvalid[HOST]),
        .m_bready(p_bready[HOST]));

    wire [33:0] ring_base;
    wire [RING_LG:0] producer, consumer;
    wire ring_fault, sync_pulse;
    wire command_valid, command_ready, completion_valid, completion_ready, completion_error;
    wire [127:0] command;
    wire [7:0] completion_tag;
    // The registers sit near the core and the shell's port is at the edge of the device.
    wire [31:0] o_awaddr, o_wdata, o_araddr, o_rdata;
    wire [3:0] o_wstrb;
    wire [1:0] o_bresp, o_rresp;
    wire o_awvalid, o_awready, o_wvalid, o_wready, o_bvalid, o_bready, o_arvalid, o_arready, o_rvalid, o_rready;
    axi_slices #(32) ocl_aw (.clk(clk), .reset(reset), .s_valid(ocl_awvalid), .s_ready(ocl_awready),
        .s_data(ocl_awaddr), .m_valid(o_awvalid), .m_ready(o_awready), .m_data(o_awaddr));
    axi_slices #(36) ocl_w (.clk(clk), .reset(reset), .s_valid(ocl_wvalid), .s_ready(ocl_wready),
        .s_data({ocl_wstrb, ocl_wdata}), .m_valid(o_wvalid), .m_ready(o_wready), .m_data({o_wstrb, o_wdata}));
    axi_slices #(2) ocl_b (.clk(clk), .reset(reset), .s_valid(o_bvalid), .s_ready(o_bready),
        .s_data(o_bresp), .m_valid(ocl_bvalid), .m_ready(ocl_bready), .m_data(ocl_bresp));
    axi_slices #(32) ocl_ar (.clk(clk), .reset(reset), .s_valid(ocl_arvalid), .s_ready(ocl_arready),
        .s_data(ocl_araddr), .m_valid(o_arvalid), .m_ready(o_arready), .m_data(o_araddr));
    axi_slices #(34) ocl_r (.clk(clk), .reset(reset), .s_valid(o_rvalid), .s_ready(o_rready),
        .s_data({o_rresp, o_rdata}), .m_valid(ocl_rvalid), .m_ready(ocl_rready), .m_data({ocl_rresp, ocl_rdata}));
    f2_regs #(.LG(RING_LG), .PORTS(UNITS+1), .SHAPE(SHAPE), .VERSION(SIDES != 1 && BATCHED != 0 ? (PICK != 0 ? (HEAD_DIM % STREAM_BYTES == 0 ? (SIDES > 2 ? 32'd7 : 32'd6) : 32'd5) : 32'd4) : KV8 != 0 ? 32'd3 : 32'd2), .SCRATCH(LOCAL_WORDS)) regs (
        .clk(clk), .reset(reset),
        .s_awaddr(o_awaddr), .s_awvalid(o_awvalid), .s_awready(o_awready), .s_wdata(o_wdata),
        .s_wstrb(o_wstrb), .s_wvalid(o_wvalid), .s_wready(o_wready), .s_bresp(o_bresp),
        .s_bvalid(o_bvalid), .s_bready(o_bready), .s_araddr(o_araddr), .s_arvalid(o_arvalid),
        .s_arready(o_arready), .s_rdata(o_rdata), .s_rresp(o_rresp), .s_rvalid(o_rvalid),
        .s_rready(o_rready),
        .reset_request(reset_request), .reset_force(reset_force), .ring_base(ring_base), .producer(producer),
        .hbm_ready(!memory_reset), .core_reset(core_reset), .ring_fault(ring_fault), .memory_open(memory_open),
        .consumer(consumer), .completed(completion_valid && completion_ready), .completed_error(completion_error),
        .completed_tag(completion_tag), .sync_pulse(sync_pulse), .range_error(range_error), .port_error({weights_error, port_error}));

    // ----- Command ring -----
    wire [7:0] ring_arlen;
    wire [127:0] ring_command;
    wire ring_command_valid, ring_command_ready;
    command_ring #(.LG(RING_LG)) ring (
        .clk(clk), .reset(core_reset), .base(ring_base), .producer(producer), .consumer(consumer),
        .araddr(p_araddr[RING]), .arlen(ring_arlen), .arsize(), .arburst(), .arvalid(p_arvalid[RING]),
        .arready(p_arready[RING]), .rdata(p_rdata[RING]), .rresp(p_rresp[RING]), .rlast(p_rlast[RING]),
        .rvalid(p_rvalid[RING]), .rready(p_rready[RING]), .command(ring_command), .command_valid(ring_command_valid),
        .command_ready(ring_command_ready), .completion_valid(completion_valid), .completion_error(completion_error),
        .completion_tag(completion_tag), .completion_ready(completion_ready), .sync_pulse(sync_pulse),
        .fault(ring_fault));
    // The ring reads its FIFO and checks tags in one cycle and the core decodes in
    // the next. A command counts as issued once it enters this slice, so after a
    // ring fault one that is already here still runs.
    axi_slice #(.W(128)) command_slice (
        .clk(clk), .reset(core_reset),
        .s_valid(ring_command_valid), .s_ready(ring_command_ready), .s_data(ring_command),
        .m_valid(command_valid), .m_ready(command_ready), .m_data(command));
    assign p_arlen[RING] = ring_arlen[3:0];
    assign p_awaddr[RING] = 34'd0;
    assign p_awlen[RING] = 4'd0;
    assign p_awvalid[RING] = 1'b0;
    assign p_wdata[RING] = 256'd0;
    assign p_wstrb[RING] = 32'd0;
    assign p_wlast[RING] = 1'b0;
    assign p_wvalid[RING] = 1'b0;
    assign p_bready[RING] = 1'b1;

    // ----- Core -----
    wire [31:0] d_araddr, d_rdata, d_awaddr, d_wdata;
    wire [7:0] d_arlen, d_awlen;
    wire [3:0] d_wstrb;
    wire [1:0] d_rresp, d_bresp;
    wire d_arvalid, d_arready, d_rlast, d_rvalid, d_rready;
    wire d_awvalid, d_awready, d_wlast, d_wvalid, d_wready, d_bvalid, d_bready;
    // The bridge's read and write data channels, one register slice away from the core.
    wire [31:0] br_rdata, bw_wdata;
    wire [3:0] bw_wstrb;
    wire [1:0] br_rresp;
    wire br_rlast, br_rvalid, br_rready, bw_wlast, bw_wvalid, bw_wready;
    wire [L*34-1:0] l_araddr, l_awaddr;
    wire [L*8-1:0] l_arlen, l_awlen;
    wire [L-1:0] l_arvalid, l_arready, l_rlast, l_rvalid, l_rready;
    wire [L-1:0] l_awvalid, l_awready, l_wlast, l_wvalid, l_wready, l_bvalid, l_bready;
    wire [L*8*STREAM_BYTES-1:0] l_rdata, l_wdata;
    wire [L*STREAM_BYTES-1:0] l_wstrb;
    wire [L*2-1:0] l_rresp, l_bresp;
    v2_axi_top #(.LANES(16), .MATRIX_COLUMNS(8), .LOCAL_WORDS(LOCAL_WORDS), .HEAD_DIM(HEAD_DIM),
                 .STREAM_BYTES(STREAM_BYTES), .STREAM_TOKENS(INPUTS), .WIDE_PORTS(PORTS), .VECTOR_LANES(VECTOR_LANES),
                 .SCRATCH_BANKS(VECTOR_LANES > 8 ? VECTOR_LANES : 8), .LEGACY_OPS(0),
                 .SCRATCH_ULTRA(SCRATCH_ULTRA), .SEQ_LAYERS(SEQ_LAYERS), .SCORE_WORDS(SCORE_WORDS), .KV8(KV8), .SIDES(SIDES), .BATCHED(BATCHED), .PICK(PICK),
                 .HBM_LANES(HBM_LANES), .LANE_STRIPE(4096), .LANE_MAX_BURST(CORE_MAX_BURST),
                 .NARROW_WRITES(1)) core (
        .clk(clk), .reset(core_reset),
        .command_valid(command_valid), .command_ready(command_ready), .command(command),
        .completion_valid(completion_valid), .completion_ready(completion_ready),
        .completion_error(completion_error), .completion_tag(completion_tag),
        .m_axi_araddr(d_araddr), .m_axi_arlen(d_arlen), .m_axi_arsize(), .m_axi_arburst(),
        .m_axi_arvalid(d_arvalid), .m_axi_arready(d_arready), .m_axi_rdata(d_rdata), .m_axi_rresp(d_rresp),
        .m_axi_rlast(d_rlast), .m_axi_rvalid(d_rvalid), .m_axi_rready(d_rready),
        .m_axi_awaddr(d_awaddr), .m_axi_awlen(d_awlen), .m_axi_awsize(), .m_axi_awburst(),
        .m_axi_awvalid(d_awvalid), .m_axi_awready(d_awready), .m_axi_wdata(d_wdata), .m_axi_wstrb(d_wstrb),
        .m_axi_wlast(d_wlast), .m_axi_wvalid(d_wvalid), .m_axi_wready(d_wready), .m_axi_bresp(d_bresp),
        .m_axi_bvalid(d_bvalid), .m_axi_bready(d_bready),
        .wide_araddr(w_araddr), .wide_arlen(w_arlen), .wide_arvalid(w_arvalid), .wide_arready(w_arready),
        .wide_rdata(w_rdata), .wide_rerror(w_rerror), .wide_rlast(w_rlast), .wide_rvalid(w_rvalid),
        .hbm_araddr(l_araddr), .hbm_arlen(l_arlen), .hbm_arsize(), .hbm_arburst(), .hbm_arvalid(l_arvalid),
        .hbm_arready(l_arready), .hbm_rdata(l_rdata), .hbm_rresp(l_rresp), .hbm_rlast(l_rlast),
        .hbm_rvalid(l_rvalid), .hbm_rready(l_rready), .hbm_awaddr(l_awaddr), .hbm_awlen(l_awlen),
        .hbm_awsize(), .hbm_awburst(), .hbm_awvalid(l_awvalid), .hbm_awready(l_awready), .hbm_wdata(l_wdata),
        .hbm_wstrb(l_wstrb), .hbm_wlast(l_wlast), .hbm_wvalid(l_wvalid), .hbm_wready(l_wready),
        .hbm_bresp(l_bresp), .hbm_bvalid(l_bvalid), .hbm_bready(l_bready));

    // Register slices on the bridge's read and write data, so a ready or valid never
    // crosses the die boundary into the 256-bit side. Both keep the order of the beats.
    axi_slice #(35) bridge_r (.clk(clk), .reset(core_reset),
        .s_valid(br_rvalid), .s_ready(br_rready), .s_data({br_rlast, br_rresp, br_rdata}),
        .m_valid(d_rvalid), .m_ready(d_rready), .m_data({d_rlast, d_rresp, d_rdata}));
    axi_slice #(37) bridge_w (.clk(clk), .reset(core_reset),
        .s_valid(d_wvalid), .s_ready(d_wready), .s_data({d_wlast, d_wstrb, d_wdata}),
        .m_valid(bw_wvalid), .m_ready(bw_wready), .m_data({bw_wlast, bw_wstrb, bw_wdata}));

    f2_word_bridge words (
        .clk(clk), .reset(core_reset),
        .s_araddr(d_araddr), .s_arlen(d_arlen), .s_arvalid(d_arvalid), .s_arready(d_arready), .s_rdata(br_rdata),
        .s_rresp(br_rresp), .s_rlast(br_rlast), .s_rvalid(br_rvalid), .s_rready(br_rready), .s_awaddr(d_awaddr),
        .s_awlen(d_awlen), .s_awvalid(d_awvalid), .s_awready(d_awready), .s_wdata(bw_wdata), .s_wstrb(bw_wstrb),
        .s_wlast(bw_wlast), .s_wvalid(bw_wvalid), .s_wready(bw_wready), .s_bresp(d_bresp), .s_bvalid(d_bvalid),
        .s_bready(d_bready),
        .m_araddr(p_araddr[WORD]), .m_arlen(p_arlen[WORD]), .m_arvalid(p_arvalid[WORD]), .m_arready(p_arready[WORD]),
        .m_rdata(p_rdata[WORD]), .m_rresp(p_rresp[WORD]), .m_rlast(p_rlast[WORD]), .m_rvalid(p_rvalid[WORD]),
        .m_rready(p_rready[WORD]), .m_awaddr(p_awaddr[WORD]), .m_awlen(p_awlen[WORD]), .m_awvalid(p_awvalid[WORD]),
        .m_awready(p_awready[WORD]), .m_wdata(p_wdata[WORD]), .m_wstrb(p_wstrb[WORD]), .m_wlast(p_wlast[WORD]),
        .m_wvalid(p_wvalid[WORD]), .m_wready(p_wready[WORD]), .m_bresp(p_bresp[WORD]), .m_bvalid(p_bvalid[WORD]),
        .m_bready(p_bready[WORD]));

    generate for (g = 0; g < L; g = g + 1) begin : lane
        axi_lane_adapter #(.NARROW_BYTES(32), .RATIO(RATIO), .ADDR_BITS(34), .QUEUE(8), .NARROW_WRITES(1)) adapter (
            .clk(clk), .reset(core_reset),
            .s_araddr(l_araddr[34*g +: 34]), .s_arlen(l_arlen[8*g +: 8]), .s_arvalid(l_arvalid[g]),
            .s_arready(l_arready[g]), .s_rdata(l_rdata[8*STREAM_BYTES*g +: 8*STREAM_BYTES]),
            .s_rresp(l_rresp[2*g +: 2]), .s_rlast(l_rlast[g]), .s_rvalid(l_rvalid[g]), .s_rready(l_rready[g]),
            .s_awaddr(l_awaddr[34*g +: 34]), .s_awlen(l_awlen[8*g +: 8]), .s_awvalid(l_awvalid[g]),
            .s_awready(l_awready[g]), .s_wdata(l_wdata[8*STREAM_BYTES*g +: 8*STREAM_BYTES]),
            .s_wstrb(l_wstrb[STREAM_BYTES*g +: STREAM_BYTES]), .s_wlast(l_wlast[g]), .s_wvalid(l_wvalid[g]),
            .s_wready(l_wready[g]), .s_bresp(l_bresp[2*g +: 2]), .s_bvalid(l_bvalid[g]), .s_bready(l_bready[g]),
            .m_araddr(p_araddr[g]), .m_arlen(p_arlen[g]), .m_arsize(), .m_arburst(), .m_arvalid(p_arvalid[g]),
            .m_arready(p_arready[g]), .m_rdata(p_rdata[g]), .m_rresp(p_rresp[g]), .m_rlast(p_rlast[g]),
            .m_rvalid(p_rvalid[g]), .m_rready(p_rready[g]), .m_awaddr(p_awaddr[g]), .m_awlen(p_awlen[g]),
            .m_awsize(), .m_awburst(), .m_awvalid(p_awvalid[g]), .m_awready(p_awready[g]), .m_wdata(p_wdata[g]),
            .m_wstrb(p_wstrb[g]), .m_wlast(p_wlast[g]), .m_wvalid(p_wvalid[g]), .m_wready(p_wready[g]),
            .m_bresp(p_bresp[g]), .m_bvalid(p_bvalid[g]), .m_bready(p_bready[g]));
    end endgenerate
endmodule
