`timescale 1ns/1ps

// HBM lane fabric (ADR-0014): two striped read masters (the weight stream and
// the sequence state engine) and one write master (the engine) share LANES
// physical AXI ports, one per HBM pseudo-channel.
//
// Reads, per lane: an arbiter grants one master's AR. A request tagged
// critical (its consumer is blocked) wins; otherwise grants alternate. A grant
// holds while ARVALID waits for ARREADY, so ARADDR/ARLEN stay stable as AXI
// requires. Each accepted AR pushes its owner into an in-order FIFO, and R
// beats go to the owner at the head until RLAST, through one register. Both masters keep RREADY high
// (they reserve FIFO credit before issuing), so the lane never stalls on them.
//
// Writes: the engine writes single beats at global addresses. The beat goes to
// the lane that owns its stripe, with the lane's local address when
// LOCAL_ADDRESSING is set; AW and W use the same lane, and B returns from it.
module hbm_lane_fabric #(
    parameter integer LANES = 4,
    parameter integer DATA_BYTES = 32,
    parameter integer ADDR_BITS = 34,
    parameter integer STRIPE_BYTES = 4096,
    parameter integer LOCAL_ADDRESSING = 0,
    parameter integer GRANTS = 16,
    parameter integer OPEN_WRITES = 1        // more than one: responses come from any lane, in any order (ADR-0026)
) (
    input wire clk,
    input wire reset,
    input wire [1:0] critical,               // [0] weight stream, [1] state engine

    // Master read ports (lane-major buses).
    input wire [2*LANES*ADDR_BITS-1:0] s_araddr,
    input wire [2*LANES*8-1:0] s_arlen,
    input wire [2*LANES*3-1:0] s_arsize,
    input wire [2*LANES*2-1:0] s_arburst,
    input wire [2*LANES-1:0] s_arvalid,
    output reg [2*LANES-1:0] s_arready,
    output reg [2*LANES*8*DATA_BYTES-1:0] s_rdata,
    output reg [2*LANES*2-1:0] s_rresp,
    output reg [2*LANES-1:0] s_rlast,
    output reg [2*LANES-1:0] s_rvalid,

    // Engine write master (global address).
    input wire [ADDR_BITS-1:0] w_awaddr,
    input wire [7:0] w_awlen,
    input wire [2:0] w_awsize,
    input wire [1:0] w_awburst,
    input wire w_awvalid,
    output wire w_awready,
    input wire [8*DATA_BYTES-1:0] w_wdata,
    input wire [DATA_BYTES-1:0] w_wstrb,
    input wire w_wlast,
    input wire w_wvalid,
    output wire w_wready,
    output wire [1:0] w_bresp,
    output wire w_bvalid,
    input wire w_bready,

    // Physical lanes.
    output reg [LANES*ADDR_BITS-1:0] m_axi_araddr,
    output reg [LANES*8-1:0] m_axi_arlen,
    output reg [LANES*3-1:0] m_axi_arsize,
    output reg [LANES*2-1:0] m_axi_arburst,
    output reg [LANES-1:0] m_axi_arvalid,
    input wire [LANES-1:0] m_axi_arready,
    input wire [LANES*8*DATA_BYTES-1:0] m_axi_rdata,
    input wire [LANES*2-1:0] m_axi_rresp,
    input wire [LANES-1:0] m_axi_rlast,
    input wire [LANES-1:0] m_axi_rvalid,
    output wire [LANES-1:0] m_axi_rready,
    output reg [LANES*ADDR_BITS-1:0] m_axi_awaddr,
    output wire [LANES*8-1:0] m_axi_awlen,
    output wire [LANES*3-1:0] m_axi_awsize,
    output wire [LANES*2-1:0] m_axi_awburst,
    output reg [LANES-1:0] m_axi_awvalid,
    input wire [LANES-1:0] m_axi_awready,
    output wire [LANES*8*DATA_BYTES-1:0] m_axi_wdata,
    output wire [LANES*DATA_BYTES-1:0] m_axi_wstrb,
    output wire [LANES-1:0] m_axi_wlast,
    output reg [LANES-1:0] m_axi_wvalid,
    input wire [LANES-1:0] m_axi_wready,
    input wire [LANES*2-1:0] m_axi_bresp,
    input wire [LANES-1:0] m_axi_bvalid,
    output reg [LANES-1:0] m_axi_bready
);
    localparam integer STRIPE_BITS = $clog2(STRIPE_BYTES);
    localparam integer LANE_BITS = LANES > 1 ? $clog2(LANES) : 1;
    localparam integer GPTR = $clog2(GRANTS);

    // ----- Write routing -----
    wire [LANE_BITS-1:0] write_lane = LANES > 1 ? w_awaddr[STRIPE_BITS +: LANE_BITS] : 1'b0;
    wire [ADDR_BITS-1:0] write_address;
    generate if (LOCAL_ADDRESSING != 0 && LANES > 1) begin : local_map
        assign write_address = {{LANE_BITS{1'b0}}, w_awaddr[ADDR_BITS-1:STRIPE_BITS+LANE_BITS],
                                w_awaddr[STRIPE_BITS-1:0]};
    end else begin : global_map
        assign write_address = w_awaddr;
    end endgenerate
    // The engine holds AWADDR from AW until the last beat, so the lane is known for W. With one
    // open write that holds until B; with more, every lane keeps its response until it is passed on.
    reg [LANES-1:0] answered, answered_bad;
    reg answer_valid, answer_bad;
    wire [LANES-1:0] answer_pick = answered & (~answered + 1'b1);     // the lowest lane
    wire answer_take = !answer_valid || w_bready;
    always @(posedge clk) begin
        for (integer b = 0; b < LANES; b = b + 1)
            if (m_axi_bvalid[b] && m_axi_bready[b]) begin
                answered[b] <= 1;
                answered_bad[b] <= m_axi_bresp[2*b +: 2] != 2'b00;
            end else if (answer_take && answer_pick[b]) answered[b] <= 0;
        if (answer_take) begin
            answer_valid <= answered != 0;
            answer_bad <= (answered_bad & answer_pick) != 0;
        end
        if (reset || OPEN_WRITES == 1) begin
            answered <= 0;
            answer_valid <= 0;
        end
    end
    integer k;
    always @* begin
        m_axi_awvalid = 0;
        m_axi_wvalid = 0;
        m_axi_bready = OPEN_WRITES > 1 ? ~answered : '0;
        m_axi_awaddr = 0;
        for (k = 0; k < LANES; k = k + 1) begin
            m_axi_awaddr[k*ADDR_BITS +: ADDR_BITS] = write_address;
            if (k == write_lane) begin
                m_axi_awvalid[k] = w_awvalid;
                m_axi_wvalid[k] = w_wvalid;
                if (OPEN_WRITES == 1) m_axi_bready[k] = w_bready;
            end
        end
    end
    assign w_awready = m_axi_awready[write_lane];
    assign w_wready = m_axi_wready[write_lane];
    assign w_bvalid = OPEN_WRITES > 1 ? answer_valid : m_axi_bvalid[write_lane];
    assign w_bresp = OPEN_WRITES > 1 ? {answer_bad, 1'b0} : m_axi_bresp[2*write_lane +: 2];
    genvar g;
    generate for (g = 0; g < LANES; g = g + 1) begin : write_lanes
        assign m_axi_awlen[8*g +: 8] = w_awlen;
        assign m_axi_awsize[3*g +: 3] = w_awsize;
        assign m_axi_awburst[2*g +: 2] = w_awburst;
        assign m_axi_wdata[g*8*DATA_BYTES +: 8*DATA_BYTES] = w_wdata;
        assign m_axi_wstrb[g*DATA_BYTES +: DATA_BYTES] = w_wstrb;
        assign m_axi_wlast[g] = w_wlast;
    end endgenerate

    // ----- Read arbitration and return routing, per lane -----
    assign m_axi_rready = {LANES{1'b1}};
    generate for (g = 0; g < LANES; g = g + 1) begin : read_lanes
        reg owner_q [0:GRANTS-1];
        reg [GPTR-1:0] head, tail;
        reg [GPTR:0] count;
        reg locked, locked_owner, last_owner;
        wire want0 = s_arvalid[g];
        wire want1 = s_arvalid[LANES + g];
        // Critical first, then alternate; a pending grant holds.
        wire pick1 = locked ? locked_owner :
                     (want1 && !want0) ? 1'b1 :
                     (want0 && !want1) ? 1'b0 :
                     (critical[1] && !critical[0]) ? 1'b1 :
                     (critical[0] && !critical[1]) ? 1'b0 : !last_owner;
        wire any_want = want0 || want1;
        wire room = count < GRANTS;
        wire offer = any_want && room;
        wire accept = offer && m_axi_arready[g];
        wire owner = owner_q[head];
        wire beat = m_axi_rvalid[g];
        always @* begin
            m_axi_araddr[g*ADDR_BITS +: ADDR_BITS] = pick1 ? s_araddr[(LANES+g)*ADDR_BITS +: ADDR_BITS]
                                                           : s_araddr[g*ADDR_BITS +: ADDR_BITS];
            m_axi_arlen[8*g +: 8] = pick1 ? s_arlen[8*(LANES+g) +: 8] : s_arlen[8*g +: 8];
            m_axi_arsize[3*g +: 3] = pick1 ? s_arsize[3*(LANES+g) +: 3] : s_arsize[3*g +: 3];
            m_axi_arburst[2*g +: 2] = pick1 ? s_arburst[2*(LANES+g) +: 2] : s_arburst[2*g +: 2];
            m_axi_arvalid[g] = offer;
            s_arready[g] = accept && !pick1;
            s_arready[LANES + g] = accept && pick1;
        end
        always @(posedge clk) begin
            s_rvalid[g] <= !reset && beat && count != 0 && !owner;
            s_rvalid[LANES + g] <= !reset && beat && count != 0 && owner;
            s_rlast[g] <= m_axi_rlast[g];
            s_rlast[LANES + g] <= m_axi_rlast[g];
            s_rdata[g*8*DATA_BYTES +: 8*DATA_BYTES] <= m_axi_rdata[g*8*DATA_BYTES +: 8*DATA_BYTES];
            s_rdata[(LANES+g)*8*DATA_BYTES +: 8*DATA_BYTES] <= m_axi_rdata[g*8*DATA_BYTES +: 8*DATA_BYTES];
            s_rresp[2*g +: 2] <= m_axi_rresp[2*g +: 2];
            s_rresp[2*(LANES+g) +: 2] <= m_axi_rresp[2*g +: 2];
        end
        wire retire = beat && m_axi_rlast[g] && count != 0;
        always @(posedge clk) begin
            if (reset) begin
                head <= 0;
                tail <= 0;
                count <= 0;
                locked <= 0;
                locked_owner <= 0;
                last_owner <= 1;
            end else begin
                locked <= offer && !m_axi_arready[g];
                locked_owner <= pick1;
                if (accept) begin
                    owner_q[tail] <= pick1;
                    tail <= tail + 1'b1;
                    last_owner <= pick1;
                end
                if (retire)
                    head <= head + 1'b1;
                count <= count + (accept ? 1'b1 : 1'b0) - (retire ? 1'b1 : 1'b0);
            end
        end
`ifdef FORMAL
        // Independent shift queue, oldest accepted master at bit zero.
        reg [GRANTS-1:0] expected;
        reg [GPTR:0] depth;
        always @(posedge clk) begin
            if (reset) begin
                expected <= 0;
                depth <= 0;
            end else begin
                assume (!beat || depth != 0);
                assert (m_axi_rready[g]);
                assert (count == depth && depth <= GRANTS);
                assert (!(s_arready[g] && s_arready[LANES+g]));
                assert ((s_arready[g] || s_arready[LANES+g]) == accept);
                if (accept) begin
                    assert (s_arready[g] ? want0 : want1);
                    assert (m_axi_araddr[g*ADDR_BITS +: ADDR_BITS] ==
                            (s_arready[g] ? s_araddr[g*ADDR_BITS +: ADDR_BITS] :
                             s_araddr[(LANES+g)*ADDR_BITS +: ADDR_BITS]));
                end
                if (retire)
                    expected <= expected >> 1;
                if (accept)
                    expected[depth - retire] <= s_arready[LANES+g];
                depth <= depth + accept - retire;
            end
        end
        // A beat reaches its owner, and only it, in the next cycle.
        always @(posedge clk)
            if (!reset && !$past(reset)) begin
                assert (s_rvalid[g] == $past(beat && !expected[0]));
                assert (s_rvalid[LANES+g] == $past(beat && expected[0]));
                if ($past(beat))
                    assert (s_rlast[g] == $past(m_axi_rlast[g]) &&
                            s_rdata[g*8*DATA_BYTES +: 8*DATA_BYTES] == $past(m_axi_rdata[g*8*DATA_BYTES +: 8*DATA_BYTES]));
            end
        // AXI requesters hold valid and address during backpressure.
        always @(posedge clk)
            if (!reset && !$past(reset)) begin
                if ($past(want0 && !s_arready[g]))
                    assume (want0 && $stable(s_araddr[g*ADDR_BITS +: ADDR_BITS]));
                if ($past(want1 && !s_arready[LANES+g]))
                    assume (want1 && $stable(s_araddr[(LANES+g)*ADDR_BITS +: ADDR_BITS]));
                if ($past(offer && !accept))
                    assert (offer && $stable(m_axi_araddr[g*ADDR_BITS +: ADDR_BITS]));
            end
`endif
`ifndef SYNTHESIS
        // A beat with no grant outstanding is a protocol violation by the lane.
        always @(posedge clk)
            if (!reset && beat && count == 0)
                $fatal(1, "lane %0d returned data with no read outstanding", g);
`endif
    end endgenerate
endmodule
