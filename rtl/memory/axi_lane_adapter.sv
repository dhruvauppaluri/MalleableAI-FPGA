`timescale 1ns/1ps

// Width and protocol adapter for one HBM lane (ADR-0014, LANE_512_AXI4).
//
// Compute side: AXI4, RATIO*NARROW_BYTES-wide beats, bursts up to 4 KB.
// HBM side: AXI3, NARROW_BYTES-wide beats (256-bit for an F2 pseudo-channel),
// bursts of at most 16 beats. RATIO is 1, 2 or 4.
//
// Reads: each wide burst becomes ceil(RATIO*beats / 16) AXI3 bursts at
// consecutive addresses; RATIO narrow beats are packed into a wide beat (lowest
// first) and RLAST is raised on the original burst's last wide beat. Response
// codes are OR-ed over the narrow beats. Bursts are queued in order (one AXI
// ID), so R data returns in issue order.
//
// Writes: each wide burst of up to 16/RATIO beats becomes one AXI3 burst,
// lowest part first, with the strobes split accordingly; B is passed back. AXI3
// write interleaving is never used. With NARROW_WRITES the address still counts wide
// beats, but the data comes as RATIO narrow beats for each, cut where it is made: a wide
// bus to every lane would only fill the wiring above the HBM.
//
// Both sides use one clock. The F2 shell runs the HBM ports at the 250 MHz core
// clock (ADR-0017); a faster port clock needs a converter after this adapter.
module axi_lane_adapter #(
    parameter integer NARROW_BYTES = 32,
    parameter integer RATIO = 2,
    parameter integer ADDR_BITS = 34,
    parameter integer QUEUE = 8,
    parameter integer NARROW_WRITES = 0            // W arrives in narrow beats already, in the low bits
) (
    input wire clk,
    input wire reset,

    // Wide AXI4 slave (compute side).
    input wire [ADDR_BITS-1:0] s_araddr,
    input wire [7:0] s_arlen,
    input wire s_arvalid,
    output wire s_arready,
    output reg [8*RATIO*NARROW_BYTES-1:0] s_rdata,
    output reg [1:0] s_rresp,
    output reg s_rlast,
    output reg s_rvalid,
    input wire s_rready,
    input wire [ADDR_BITS-1:0] s_awaddr,
    input wire [7:0] s_awlen,
    input wire s_awvalid,
    output wire s_awready,
    input wire [8*RATIO*NARROW_BYTES-1:0] s_wdata,
    input wire [RATIO*NARROW_BYTES-1:0] s_wstrb,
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
    localparam integer PB = RATIO > 1 ? $clog2(RATIO) : 1;
    localparam [PB-1:0] LAST_PART = PB'(RATIO - 1);
    localparam [PB-1:0] LAST_WRITE = NARROW_WRITES != 0 ? '0 : LAST_PART;
    initial if (RATIO != 1 && RATIO != 2 && RATIO != 4) $fatal(1, "RATIO must be 1, 2 or 4");
    assign m_arsize = $clog2(NARROW_BYTES);
    assign m_arburst = 2'b01;
    assign m_awsize = $clog2(NARROW_BYTES);
    assign m_awburst = 2'b01;

    // ----- Read: split -----
    reg splitting;
    reg [ADDR_BITS-1:0] split_address;
    reg [10:0] split_left;                         // narrow beats still to request
    reg [8:0] wide_q [0:QUEUE-1];                  // wide beats per original burst
    reg [QPTR-1:0] q_head, q_tail;
    reg [QPTR:0] q_count;
    assign s_arready = !splitting && q_count < QUEUE;
    wire [10:0] piece = split_left < 11'd16 ? split_left : 11'd16;
    always @(posedge clk) begin
        if (reset) begin
            splitting <= 0;
            m_arvalid <= 0;
            q_tail <= 0;
        end else begin
            if (s_arvalid && s_arready) begin
                splitting <= 1;
                split_address <= s_araddr;
                split_left <= ({3'b0, s_arlen} + 11'd1) * 11'(RATIO);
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

    // ----- Read: pack narrow beats into wide beats -----
    // Each narrow beat goes straight to its place in the output register, which is valid
    // for the cycle after the last one: no second copy of the wide beat.
    // The data bits load whenever m_rready is high, not only on a valid narrow beat, so
    // the enable does not depend on m_rvalid. This is safe because m_rready is high only
    // when s_rvalid is low or s_rready is high (the held wide beat is being taken this
    // cycle), and the part written is `part`, which is not yet part of any valid beat:
    // a real narrow beat overwrites it before its wide beat can become valid.
    reg [PB-1:0] part;                             // narrow beats held of the next wide beat
    reg [8:0] wide_done;                           // wide beats delivered of the head burst
    assign m_rready = !s_rvalid || s_rready;
    wire narrow_beat = m_rvalid && m_rready;
    wire wide_beat = narrow_beat && part == LAST_PART;
    always @(posedge clk) begin
        if (m_rready) s_rdata[part*8*NARROW_BYTES +: 8*NARROW_BYTES] <= m_rdata;
        if (narrow_beat) s_rresp <= part == 0 ? m_rresp : s_rresp | m_rresp;
        if (wide_beat) s_rlast <= wide_done + 1'b1 == wide_q[q_head];
        if (reset) begin
            part <= 0;
            s_rvalid <= 0;
            q_head <= 0;
            wide_done <= 0;
        end else begin
            if (s_rvalid && s_rready)
                s_rvalid <= 0;
            if (narrow_beat)
                part <= part == LAST_PART ? '0 : part + 1'b1;
            if (wide_beat) begin
                s_rvalid <= 1;
                if (wide_done + 1'b1 == wide_q[q_head]) begin
                    wide_done <= 0;
                    q_head <= q_head + 1'b1;
                end else
                    wide_done <= wide_done + 1'b1;
            end
        end
    end
    always @(posedge clk) begin
        if (reset)
            q_count <= 0;
        else
            q_count <= q_count + ((s_arvalid && s_arready) ? 1'b1 : 1'b0) -
                       ((wide_beat && wide_done + 1'b1 == wide_q[q_head]) ? 1'b1 : 1'b0);
    end

    // ----- Write: one AXI3 burst of RATIO*(len+1) narrow beats -----
    reg aw_busy;                                   // an AW was issued; W beats in progress
    reg wait_b;                                    // last data accepted, response pending
    reg [PB-1:0] w_part;                           // narrow beat of the wide beat being sent
    assign s_awready = !aw_busy && !m_awvalid;
    always @(posedge clk) begin
        if (reset) begin
            aw_busy <= 0;
            m_awvalid <= 0;
        end else begin
            if (s_awvalid && s_awready) begin
                m_awvalid <= 1;
                m_awaddr <= s_awaddr;
                m_awlen <= 4'((s_awlen + 8'd1) * RATIO - 1);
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
    assign m_wdata = s_wdata[w_part*8*NARROW_BYTES +: 8*NARROW_BYTES];
    assign m_wstrb = s_wstrb[w_part*NARROW_BYTES +: NARROW_BYTES];
    assign m_wlast = w_part == LAST_WRITE && s_wlast;
    assign s_wready = aw_busy && !wait_b && m_wready && w_part == LAST_WRITE;
    always @(posedge clk) begin
        if (reset)
            w_part <= 0;
        else if (m_wvalid && m_wready)
            w_part <= w_part == LAST_WRITE ? '0 : w_part + 1'b1;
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
    reg [1:0] write_phase;                         // narrow beats sent of the wide beat
    reg [8*RATIO*NARROW_BYTES-1:0] sent;
    reg [RATIO*NARROW_BYTES-1:0] sent_mask;
    reg [8*RATIO*NARROW_BYTES-1:0] sent_next;
    reg [RATIO*NARROW_BYTES-1:0] sent_mask_next;
    always @* begin
        sent_next = sent;
        sent_mask_next = sent_mask;
        sent_next[write_phase*8*NARROW_BYTES +: 8*NARROW_BYTES] = m_wdata;
        sent_mask_next[write_phase*NARROW_BYTES +: NARROW_BYTES] = m_wstrb;
    end
    always @(posedge clk) begin
        if (reset) begin
            write_left <= 0;
            write_open <= 0;
            write_phase <= 0;
            address_pending <= 0;
        end else begin
            if (!$past(reset) && $past(s_wvalid && !s_wready))
                assume (s_wvalid && $stable({s_wdata,s_wstrb,s_wlast}));
            if (s_awvalid && s_awready) begin
                assume ((s_awlen + 1)*RATIO <= 16);
                assume (s_awaddr[11:0] + (s_awlen + 1)*RATIO*NARROW_BYTES <= 4096);
                assert (!write_open);
                write_open <= 1;
                write_left <= (s_awlen + 1)*RATIO;
                write_address <= s_awaddr;
                write_len <= RATIO*(s_awlen + 1) - 1;
                address_pending <= 1;
            end
            assert (m_awvalid == address_pending);
            if (m_awvalid) begin
                assert (m_awaddr == write_address && m_awlen == write_len);
                if (m_awready) address_pending <= 0;
            end
            if (s_wvalid && write_left != 0)
                assume (s_wlast == (write_left <= (NARROW_WRITES != 0 ? 1 : RATIO)));
            if (m_wvalid) begin
                assert (write_left != 0);
                assert (m_wlast == (write_left == 1));
            end
            assert ((s_wready && s_wvalid) == (m_wvalid && m_wready &&
                    (NARROW_WRITES != 0 || write_phase == RATIO - 1)));
            if (NARROW_WRITES != 0 && m_wvalid)
                assert (m_wdata == s_wdata[8*NARROW_BYTES-1:0] && m_wstrb == s_wstrb[NARROW_BYTES-1:0]);
            if (m_wvalid && m_wready) begin
                write_left <= write_left - 1;
                sent <= sent_next;
                sent_mask <= sent_mask_next;
                write_phase <= write_phase == RATIO - 1 ? 0 : write_phase + 1;
                if (NARROW_WRITES == 0 && write_phase == RATIO - 1) begin
                    assert (sent_next == s_wdata);
                    assert (sent_mask_next == s_wstrb);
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
    reg [1:0] read_phase;                          // narrow beats received of the wide beat
    reg [8*RATIO*NARROW_BYTES-1:0] received, received_next;
    always @* begin
        received_next = received;
        received_next[read_phase*8*NARROW_BYTES +: 8*NARROW_BYTES] = m_rdata;
    end
    always @(posedge clk) begin
        if (reset) begin
            credit <= 0;
            read_phase <= 0;
        end else begin
            assume (s_rready);
            assert (m_rready);
            if (s_arvalid)
                assume (s_araddr[11:0] + (s_arlen + 1) * RATIO * NARROW_BYTES <= 4096);
            if (m_arvalid)
                assert (m_araddr[11:0] + (m_arlen + 1) * NARROW_BYTES <= 4096);
            credit <= credit + ((m_arvalid && m_arready) ? m_arlen + 1 : 0) - narrow_beat;
            if (narrow_beat) begin
                assume (credit != 0);
                received <= received_next;
                read_phase <= read_phase == RATIO - 1 ? 0 : read_phase + 1;
            end
            if (!$past(reset)) begin
                assert (s_rvalid == $past(read_phase == RATIO - 1 && narrow_beat));
                if (s_rvalid)
                    assert (s_rdata == $past(received_next));
            end
        end
    end
`endif
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && s_awvalid && s_awready && (s_awlen + 1) * RATIO > 16)
            $fatal(1, "axi_lane_adapter: a write burst must fit in 16 narrow beats");
`endif
endmodule
