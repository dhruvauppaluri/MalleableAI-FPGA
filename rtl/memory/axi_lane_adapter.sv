`timescale 1ns/1ps

// Width and protocol adapter for one HBM lane (ADR-0014, LANE_512_AXI4).
//
// Compute side: AXI4, 2*NARROW_BYTES-wide beats, bursts up to 4 KB.
// HBM side: AXI3, NARROW_BYTES-wide beats (256-bit for an F2 pseudo-channel),
// bursts of at most 16 beats.
//
// Reads: each wide burst becomes ceil(2*beats / 16) AXI3 bursts at consecutive
// addresses; pairs of narrow beats are packed into wide beats (low half first)
// and RLAST is raised on the original burst's last wide beat. Response codes
// are OR-ed over the pair. Bursts are queued in order (one AXI ID), so R data
// returns in issue order.
//
// Writes: each wide burst of up to 8 beats becomes one AXI3 burst of twice as
// many narrow beats, low half first, with the strobes split accordingly; B is
// passed back. AXI3 write interleaving is never used.
//
// The clock-domain crossing to the HBM port clock (up to 450 MHz on F2) is not
// here: it is the vendor/AWS clock converter between this adapter and the port.
module axi_lane_adapter #(
    parameter integer NARROW_BYTES = 32,
    parameter integer ADDR_BITS = 34,
    parameter integer QUEUE = 8
) (
    input wire clk,
    input wire reset,

    // Wide AXI4 slave (compute side).
    input wire [ADDR_BITS-1:0] s_araddr,
    input wire [7:0] s_arlen,
    input wire s_arvalid,
    output wire s_arready,
    output reg [16*NARROW_BYTES-1:0] s_rdata,
    output reg [1:0] s_rresp,
    output reg s_rlast,
    output reg s_rvalid,
    input wire s_rready,
    input wire [ADDR_BITS-1:0] s_awaddr,
    input wire [7:0] s_awlen,
    input wire s_awvalid,
    output wire s_awready,
    input wire [16*NARROW_BYTES-1:0] s_wdata,
    input wire [2*NARROW_BYTES-1:0] s_wstrb,
    input wire s_wlast,
    input wire s_wvalid,
    output wire s_wready,
    output wire [1:0] s_bresp,
    output wire s_bvalid,
    input wire s_bready,

    // Narrow AXI3 master (HBM side).
    output reg [ADDR_BITS-1:0] m_araddr,
    output reg [3:0] m_arlen,
    output wire [2:0] m_arsize,
    output wire [1:0] m_arburst,
    output reg m_arvalid,
    input wire m_arready,
    input wire [8*NARROW_BYTES-1:0] m_rdata,
    input wire [1:0] m_rresp,
    input wire m_rlast,
    input wire m_rvalid,
    output wire m_rready,
    output reg [ADDR_BITS-1:0] m_awaddr,
    output reg [3:0] m_awlen,
    output wire [2:0] m_awsize,
    output wire [1:0] m_awburst,
    output reg m_awvalid,
    input wire m_awready,
    output wire [8*NARROW_BYTES-1:0] m_wdata,
    output wire [NARROW_BYTES-1:0] m_wstrb,
    output wire m_wlast,
    output wire m_wvalid,
    input wire m_wready,
    input wire [1:0] m_bresp,
    input wire m_bvalid,
    output wire m_bready
);
    localparam integer QPTR = $clog2(QUEUE);
    assign m_arsize = $clog2(NARROW_BYTES);
    assign m_arburst = 2'b01;
    assign m_awsize = $clog2(NARROW_BYTES);
    assign m_awburst = 2'b01;

    // ----- Read: split -----
    reg splitting;
    reg [ADDR_BITS-1:0] split_address;
    reg [9:0] split_left;                          // narrow beats still to request
    reg [8:0] wide_q [0:QUEUE-1];                  // wide beats per original burst
    reg [QPTR-1:0] q_head, q_tail;
    reg [QPTR:0] q_count;
    assign s_arready = !splitting && q_count < QUEUE;
    wire [9:0] piece = split_left < 10'd16 ? split_left : 10'd16;
    always @(posedge clk) begin
        if (reset) begin
            splitting <= 0;
            m_arvalid <= 0;
            q_tail <= 0;
        end else begin
            if (s_arvalid && s_arready) begin
                splitting <= 1;
                split_address <= s_araddr;
                split_left <= ({2'b0, s_arlen} + 10'd1) << 1;
                wide_q[q_tail] <= {1'b0, s_arlen} + 9'd1;
                q_tail <= q_tail + 1'b1;
            end
            if (m_arvalid && m_arready)
                m_arvalid <= 0;
            if (splitting && (!m_arvalid || m_arready) && split_left != 0) begin
                m_arvalid <= 1;
                m_araddr <= split_address;
                m_arlen <= piece[3:0] - 4'd1;
                split_address <= split_address + piece * NARROW_BYTES;
                split_left <= split_left - piece;
                if (split_left == piece)
                    splitting <= 0;
            end
        end
    end

    // ----- Read: pack pairs of narrow beats into wide beats -----
    reg half;                                      // low half held
    reg [8*NARROW_BYTES-1:0] low;
    reg [1:0] low_resp;
    reg [8:0] wide_done;                           // wide beats delivered of the head burst
    // Ready for a narrow beat if the low half is free, or the wide output slot is.
    assign m_rready = !half || !s_rvalid || s_rready;
    wire narrow_beat = m_rvalid && m_rready;
    always @(posedge clk) begin
        if (reset) begin
            half <= 0;
            s_rvalid <= 0;
            q_head <= 0;
            wide_done <= 0;
        end else begin
            if (s_rvalid && s_rready)
                s_rvalid <= 0;
            if (narrow_beat) begin
                if (!half) begin
                    low <= m_rdata;
                    low_resp <= m_rresp;
                    half <= 1;
                end else begin
                    s_rdata <= {m_rdata, low};
                    s_rresp <= low_resp | m_rresp;
                    s_rvalid <= 1;
                    half <= 0;
                    s_rlast <= wide_done + 1'b1 == wide_q[q_head];
                    if (wide_done + 1'b1 == wide_q[q_head]) begin
                        wide_done <= 0;
                        q_head <= q_head + 1'b1;
                    end else
                        wide_done <= wide_done + 1'b1;
                end
            end
        end
    end
    always @(posedge clk) begin
        if (reset)
            q_count <= 0;
        else
            q_count <= q_count + ((s_arvalid && s_arready) ? 1'b1 : 1'b0) -
                       ((narrow_beat && half && wide_done + 1'b1 == wide_q[q_head]) ? 1'b1 : 1'b0);
    end

    // ----- Write: one AXI3 burst of 2*(len+1) narrow beats -----
    reg aw_busy;                                   // an AW was issued; W beats in progress
    reg wait_b;                                    // last data accepted, response pending
    reg w_high;                                    // sending the high half of a wide beat
    assign s_awready = !aw_busy && !m_awvalid;
    always @(posedge clk) begin
        if (reset) begin
            aw_busy <= 0;
            m_awvalid <= 0;
        end else begin
            if (s_awvalid && s_awready) begin
                m_awvalid <= 1;
                m_awaddr <= s_awaddr;
                m_awlen <= {s_awlen[2:0], 1'b1};      // 2*(len+1) - 1, len <= 7
                aw_busy <= 1;
            end else if (m_awvalid && m_awready)
                m_awvalid <= 0;
            if (m_bvalid && m_bready)
                aw_busy <= 0;
        end
    end
    always @(posedge clk) begin
        if (reset || (m_bvalid && m_bready))
            wait_b <= 0;
        else if (m_wvalid && m_wready && m_wlast)
            wait_b <= 1;
    end
    assign m_wvalid = s_wvalid && aw_busy && !wait_b;
    assign m_wdata = w_high ? s_wdata[8*NARROW_BYTES +: 8*NARROW_BYTES] : s_wdata[0 +: 8*NARROW_BYTES];
    assign m_wstrb = w_high ? s_wstrb[NARROW_BYTES +: NARROW_BYTES] : s_wstrb[0 +: NARROW_BYTES];
    assign m_wlast = w_high && s_wlast;
    assign s_wready = aw_busy && !wait_b && m_wready && w_high;
    always @(posedge clk) begin
        if (reset)
            w_high <= 0;
        else if (m_wvalid && m_wready)
            w_high <= !w_high;
    end
    assign s_bvalid = m_bvalid;
    assign s_bresp = m_bresp;
    assign m_bready = s_bready;

`ifdef FORMAL
    // Track accepted wide bursts independently of the output phase.
    reg [4:0] write_left;
    reg write_open, address_pending;
    reg [ADDR_BITS-1:0] write_address;
    reg [3:0] write_len;
    reg [8*NARROW_BYTES-1:0] low;
    reg [NARROW_BYTES-1:0] low_mask;
    always @(posedge clk) begin
        if (reset) begin
            write_left <= 0;
            write_open <= 0;
            address_pending <= 0;
        end else begin
            if (!$past(reset) && $past(s_wvalid && !s_wready))
                assume (s_wvalid && $stable({s_wdata,s_wstrb,s_wlast}));
            if (s_awvalid && s_awready) begin
                assume (s_awlen <= 7);
                assume (s_awaddr[11:0] + (s_awlen + 1)*2*NARROW_BYTES <= 4096);
                assert (!write_open);
                write_open <= 1;
                write_left <= (s_awlen + 1)*2;
                write_address <= s_awaddr;
                write_len <= 2*s_awlen + 1;
                address_pending <= 1;
            end
            assert (m_awvalid == address_pending);
            if (m_awvalid) begin
                assert (m_awaddr == write_address && m_awlen == write_len);
                if (m_awready) address_pending <= 0;
            end
            if (s_wvalid && write_left != 0)
                assume (s_wlast == (write_left <= 2));
            if (m_wvalid) begin
                assert (write_left != 0);
                assert (m_wlast == (write_left == 1));
            end
            assert ((s_wready && s_wvalid) == (m_wvalid && m_wready && write_left[0]));
            if (m_wvalid && m_wready) begin
                write_left <= write_left - 1;
                if (write_left[0]) begin
                    assert ({m_wdata,low} == s_wdata);
                    assert ({m_wstrb,low_mask} == s_wstrb);
                end else begin
                    low <= m_wdata;
                    low_mask <= m_wstrb;
                end
            end
            if (m_bvalid) begin
                assume (write_open && !address_pending && write_left == 0);
                if (m_bready) write_open <= 0;
            end
        end
    end

    // Fabric sinks always accept wide reads. Upstream bursts are AXI legal.
    reg [12:0] credit;
    reg [8*NARROW_BYTES-1:0] previous;
    reg odd;
    always @(posedge clk) begin
        if (reset) begin
            credit <= 0;
            odd <= 0;
        end else begin
            assume (s_rready);
            assert (m_rready);
            if (s_arvalid)
                assume (s_araddr[11:0] + (s_arlen + 1) * 2 * NARROW_BYTES <= 4096);
            if (m_arvalid)
                assert (m_araddr[11:0] + (m_arlen + 1) * NARROW_BYTES <= 4096);
            credit <= credit + ((m_arvalid && m_arready) ? m_arlen + 1 : 0) - narrow_beat;
            if (narrow_beat) begin
                assume (credit != 0);
                previous <= m_rdata;
                odd <= !odd;
            end
            if (!$past(reset)) begin
                assert (s_rvalid == $past(odd && narrow_beat));
                if (s_rvalid)
                    assert (s_rdata == {$past(m_rdata), $past(previous)});
            end
        end
    end
`endif
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && s_awvalid && s_awready && s_awlen > 7)
            $fatal(1, "axi_lane_adapter: write bursts are limited to 8 wide beats");
`endif
endmodule
