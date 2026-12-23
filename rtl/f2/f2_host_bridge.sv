`timescale 1ns/1ps

// Host memory access: the shell's 512-bit AXI4 PCIS port to one 256-bit AXI3
// HBM port (ADR-0017). Bursts are INCR, at most 4 KB, and may start at any byte:
// strobes select the bytes of a write, and a read returns whole aligned beats.
//
// Writes stream: up to QUEUE bursts wait for their responses while later ones
// are sent. Each burst is cut into AXI3 bursts of 16 beats. Both sides use one
// AXI ID towards HBM, so responses return in order.
//
// An address outside the 16 GB window writes nothing, returns SLVERR and pulses
// range_error; a read returns SLVERR with unspecified data.
module f2_host_bridge #(
    parameter integer ID_BITS = 16,
    parameter integer QUEUE = 16
) (
    input wire clk,
    input wire reset,
    output reg range_error,

    input wire [ID_BITS-1:0] s_awid,
    input wire [63:0] s_awaddr,
    input wire [7:0] s_awlen,
    input wire s_awvalid,
    output wire s_awready,
    input wire [511:0] s_wdata,
    input wire [63:0] s_wstrb,
    input wire s_wlast,
    input wire s_wvalid,
    output wire s_wready,
    output reg [ID_BITS-1:0] s_bid,
    output reg [1:0] s_bresp,
    output reg s_bvalid,
    input wire s_bready,
    input wire [ID_BITS-1:0] s_arid,
    input wire [63:0] s_araddr,
    input wire [7:0] s_arlen,
    input wire s_arvalid,
    output wire s_arready,
    output wire [ID_BITS-1:0] s_rid,
    output wire [511:0] s_rdata,
    output wire [1:0] s_rresp,
    output wire s_rlast,
    output wire s_rvalid,
    input wire s_rready,

    // Logical addresses; the parent applies the address map.
    output wire [33:0] m_araddr,
    output wire [3:0] m_arlen,
    output wire m_arvalid,
    input wire m_arready,
    input wire [255:0] m_rdata,
    input wire [1:0] m_rresp,
    input wire m_rlast,
    input wire m_rvalid,
    output wire m_rready,
    output reg [33:0] m_awaddr,
    output reg [3:0] m_awlen,
    output reg m_awvalid,
    input wire m_awready,
    output wire [255:0] m_wdata,
    output wire [31:0] m_wstrb,
    output wire m_wlast,
    output wire m_wvalid,
    input wire m_wready,
    input wire [1:0] m_bresp,
    input wire m_bvalid,
    output wire m_bready
);
    localparam integer QP = $clog2(QUEUE);

    // ----- Write: one burst sends its addresses and data at a time -----
    reg w_active, w_bad, w_data_left, high;
    reg [33:0] piece_address;
    reg [8:0] piece_left;                          // 64-byte beats without an address yet
    reg [2:0] beat_in_piece;
    reg [ID_BITS-1:0] wait_id [0:QUEUE-1];
    reg [5:0] wait_pieces [0:QUEUE-1];
    reg wait_bad [0:QUEUE-1];
    reg [QP-1:0] wait_head, wait_tail;
    reg [QP:0] wait_count;
    wire aw_bad = s_awaddr[63:34] != 0;
    assign s_awready = !w_active && wait_count < QUEUE;
    wire aw_take = s_awvalid && s_awready;
    wire [8:0] piece = piece_left < 9'd8 ? piece_left : 9'd8;
    wire piece_go = w_active && piece_left != 0 && (!m_awvalid || m_awready);

    assign m_wvalid = w_active && w_data_left && s_wvalid;
    assign m_wdata = high ? s_wdata[511:256] : s_wdata[255:0];
    assign m_wstrb = w_bad ? 32'd0 : high ? s_wstrb[63:32] : s_wstrb[31:0];
    assign m_wlast = high && (s_wlast || beat_in_piece == 3'd7);
    assign s_wready = w_active && w_data_left && high && m_wready;
    wire w_done = s_wvalid && s_wready && s_wlast;

    always @(posedge clk) begin
        if (aw_take) begin
            piece_address <= {s_awaddr[33:6], 6'd0};
            w_bad <= aw_bad;
        end else if (piece_go)
            piece_address <= piece_address + 34'd512;
        if (piece_go) begin
            m_awaddr <= piece_address;
            m_awlen <= 4'(piece * 2 - 1);
        end
        if (reset) begin
            w_active <= 0;
            w_data_left <= 0;
            high <= 0;
            piece_left <= 0;
            beat_in_piece <= 0;
            m_awvalid <= 0;
        end else begin
            if (aw_take) begin
                w_active <= 1;
                w_data_left <= 1;
                piece_left <= {1'b0, s_awlen} + 9'd1;
                beat_in_piece <= 0;
            end else begin
                if (piece_go) piece_left <= piece_left - piece;
                if (w_done) w_data_left <= 0;
                if (w_active && piece_left == 0 && !w_data_left) w_active <= 0;
            end
            if (piece_go) m_awvalid <= 1;
            else if (m_awready) m_awvalid <= 0;
            if (m_wvalid && m_wready) begin
                high <= !high;
                if (high) beat_in_piece <= beat_in_piece + 1'b1;
            end
        end
    end

    // ----- Write responses: one per host burst, after all its pieces -----
    reg [5:0] pieces_seen;
    reg piece_error;
    wire [5:0] pieces_next = pieces_seen + 1'b1;
    wire last_piece = pieces_next == wait_pieces[wait_head];
    assign m_bready = !s_bvalid;
    wire b_take = m_bvalid && m_bready;
    always @(posedge clk) begin
        if (aw_take) begin
            wait_id[wait_tail] <= s_awid;
            wait_pieces[wait_tail] <= 6'(s_awlen[7:3]) + 6'd1;
            wait_bad[wait_tail] <= aw_bad;
        end
        if (b_take && last_piece) begin
            s_bid <= wait_id[wait_head];
            s_bresp <= {piece_error || m_bresp != 0 || wait_bad[wait_head], 1'b0};
        end
        if (reset) begin
            wait_head <= 0;
            wait_tail <= 0;
            wait_count <= 0;
            pieces_seen <= 0;
            piece_error <= 0;
            s_bvalid <= 0;
        end else begin
            if (aw_take) wait_tail <= wait_tail + 1'b1;
            if (s_bvalid && s_bready) s_bvalid <= 0;
            if (b_take) begin
                pieces_seen <= last_piece ? 6'd0 : pieces_next;
                piece_error <= !last_piece && (piece_error || m_bresp != 0);
                if (last_piece) begin
                    s_bvalid <= 1;
                    wait_head <= wait_head + 1'b1;
                end
            end
            wait_count <= wait_count + (aw_take ? 1'b1 : 1'b0) - (b_take && last_piece ? 1'b1 : 1'b0);
        end
    end

    // ----- Read: the lane adapter splits and packs; IDs wait beside it -----
    localparam integer RQ = 8;
    reg [ID_BITS:0] read_id [0:RQ-1];
    reg [2:0] id_head, id_tail;
    reg [3:0] id_count;
    wire pack_arready;
    wire [1:0] pack_rresp;
    wire ar_bad = s_araddr[63:34] != 0;
    assign s_arready = pack_arready && id_count < RQ;
    wire ar_take = s_arvalid && s_arready;
    wire r_done = s_rvalid && s_rready && s_rlast;
    assign s_rid = read_id[id_head][ID_BITS-1:0];
    assign s_rresp = read_id[id_head][ID_BITS] ? 2'b10 : pack_rresp;
    always @(posedge clk) begin
        if (ar_take) read_id[id_tail] <= {ar_bad, s_arid};
        range_error <= !reset && ((aw_take && aw_bad) || (ar_take && ar_bad));
        if (reset) begin
            id_head <= 0;
            id_tail <= 0;
            id_count <= 0;
        end else begin
            if (ar_take) id_tail <= id_tail + 1'b1;
            if (r_done) id_head <= id_head + 1'b1;
            id_count <= id_count + (ar_take ? 1'b1 : 1'b0) - (r_done ? 1'b1 : 1'b0);
        end
    end
    axi_lane_adapter #(.NARROW_BYTES(32), .RATIO(2), .ADDR_BITS(34), .QUEUE(RQ)) reader (
        .clk(clk), .reset(reset),
        .s_araddr({s_araddr[33:6], 6'd0}), .s_arlen(s_arlen), .s_arvalid(s_arvalid && id_count < RQ),
        .s_arready(pack_arready), .s_rdata(s_rdata), .s_rresp(pack_rresp), .s_rlast(s_rlast),
        .s_rvalid(s_rvalid), .s_rready(s_rready),
        .s_awaddr(34'd0), .s_awlen(8'd0), .s_awvalid(1'b0), .s_awready(), .s_wdata(512'd0),
        .s_wstrb(64'd0), .s_wlast(1'b0), .s_wvalid(1'b0), .s_wready(), .s_bresp(), .s_bvalid(), .s_bready(1'b0),
        .m_araddr(m_araddr), .m_arlen(m_arlen), .m_arsize(), .m_arburst(), .m_arvalid(m_arvalid),
        .m_arready(m_arready), .m_rdata(m_rdata), .m_rresp(m_rresp), .m_rlast(m_rlast),
        .m_rvalid(m_rvalid), .m_rready(m_rready),
        .m_awaddr(), .m_awlen(), .m_awsize(), .m_awburst(), .m_awvalid(), .m_awready(1'b0), .m_wdata(),
        .m_wstrb(), .m_wlast(), .m_wvalid(), .m_wready(1'b0), .m_bresp(2'd0), .m_bvalid(1'b0), .m_bready());
endmodule
