`timescale 1ns/1ps

// Striped multi-lane read master (ADR-0014, HBM lanes).
//
// The front side is axi_stream_reader's: one request moves `beats` aligned
// DATA_BYTES-wide beats, in address order, into an output stream. The back side
// is LANES independent AXI read ports (one per HBM pseudo-channel). The global
// address space is interleaved in STRIPE_BYTES chunks: chunk c lives on lane
// c % LANES. A request is cut into bursts that never leave a chunk (and so never
// cross 4 KB, STRIPE_BYTES <= 4096) and are at most MAX_BURST beats (16 for
// AXI3 ports, up to the 4 KB limit for AXI4).
//
// Bursts are issued in address order, at most one per cycle, each only when its
// lane has a free outstanding slot and FIFO credit for every beat in flight, so
// RREADY never drops. Each lane returns its bursts in order; an order queue of
// (lane, beats) records the issue sequence, and the merger drains the lane
// FIFOs in that sequence, so the output is in address order whatever the
// lanes' relative latencies. A burst is planned (lane, length, address) one
// cycle before it is issued, and the merger holds the head burst in registers.
//
// LOCAL_ADDRESSING = 1 presents each lane with its local address
// ((chunk / LANES) * STRIPE_BYTES + offset), as a pseudo-channel port without
// the HBM switch expects; 0 presents the global address.
//
// The merged beat is registered before it leaves the module: the lane FIFOs of a
// wide build spread over a large area, so their read and the lane select take a
// cycle of their own. A two-beat output slice keeps out_ready out of the FIFO
// read and still sustains one beat per cycle. `done` follows the last beat taken.
//
// A request without `request_last` may be followed by another before its beats are out: the next
// is taken once every burst is planned, and `done` answers for all of them after the last.
//
// Errors are sticky: no new bursts, outstanding beats are drained and dropped,
// and completion reports the error once every lane is quiet.
module hbm_striped_reader #(
    parameter integer LANES = 4,
    parameter integer DATA_BYTES = 32,
    parameter integer ADDR_BITS = 34,
    parameter integer STRIPE_BYTES = 4096,
    parameter integer MAX_BURST = 16,
    parameter integer OUTSTANDING = 4,
    parameter integer LANE_FIFO = 64,             // most beats buffered per lane
    parameter integer ORDER_DEPTH = 64,
    parameter integer LOCAL_ADDRESSING = 0
) (
    input wire clk,
    input wire reset,

    input wire request_valid,
    output wire request_ready,
    input wire [ADDR_BITS-1:0] request_address,
    input wire [31:0] request_beats,
    input wire request_last,

    output wire out_valid,
    input wire out_ready,
    output wire [8*DATA_BYTES-1:0] out_data,
    output reg done,
    output reg error,

    output wire [LANES*ADDR_BITS-1:0] m_axi_araddr,
    output wire [LANES*8-1:0] m_axi_arlen,
    output wire [LANES*3-1:0] m_axi_arsize,
    output wire [LANES*2-1:0] m_axi_arburst,
    output wire [LANES-1:0] m_axi_arvalid,
    input wire [LANES-1:0] m_axi_arready,
    input wire [LANES*8*DATA_BYTES-1:0] m_axi_rdata,
    input wire [LANES*2-1:0] m_axi_rresp,
    input wire [LANES-1:0] m_axi_rlast,
    input wire [LANES-1:0] m_axi_rvalid,
    output wire [LANES-1:0] m_axi_rready
);
    localparam integer SIZE = $clog2(DATA_BYTES);
    localparam integer STRIPE_BITS = $clog2(STRIPE_BYTES);
    localparam integer LANE_BITS = LANES > 1 ? $clog2(LANES) : 1;
    localparam integer ORDER_PTR = $clog2(ORDER_DEPTH);
    localparam integer CHUNK_BEATS = STRIPE_BYTES / DATA_BYTES;
    // A burst never leaves its chunk, so wide beats need fewer entries than
    // LANE_FIFO allows: every outstanding burst for one or two lanes, two bursts
    // with four or more, where the other lanes cover the latency.
    localparam integer BURST_BEATS = CHUNK_BEATS < MAX_BURST ? CHUNK_BEATS : MAX_BURST;
    localparam integer WANTED = (LANES >= 4 ? 2 : OUTSTANDING) * BURST_BEATS;
    localparam integer USEFUL = WANTED < 64 ? 64 : 1 << $clog2(WANTED);
    localparam integer DEPTH = USEFUL < LANE_FIFO ? USEFUL : LANE_FIFO;
    localparam integer FIFO_PTR = $clog2(DEPTH);
    // The FIFOs of a wide build are block memories: as LUTs, with the choice between them,
    // they were the most crowded part of the F2 design. The memory reads the next head a
    // cycle ahead, so a beat can leave one cycle later than from LUTs.
    localparam integer BLOCK = LANES * DATA_BYTES >= 1024;

    initial begin
        if ((LANES & (LANES - 1)) != 0 || LANES < 1)
            $fatal(1, "LANES must be a power of two");
        if ((STRIPE_BYTES & (STRIPE_BYTES - 1)) != 0 || STRIPE_BYTES > 4096 || STRIPE_BYTES < DATA_BYTES)
            $fatal(1, "STRIPE_BYTES must be a power of two from DATA_BYTES to 4096");
        if (MAX_BURST < 1 || MAX_BURST > 256)
            $fatal(1, "MAX_BURST must be 1 to 256 beats");
        if ((LANE_FIFO & (LANE_FIFO - 1)) != 0 || LANE_FIFO < BURST_BEATS)
            $fatal(1, "LANE_FIFO must be a power of two holding one burst");
        if ((ORDER_DEPTH & (ORDER_DEPTH - 1)) != 0)
            $fatal(1, "ORDER_DEPTH must be a power of two");
    end

    reg active, failed;
    reg last;                     // no request follows the one in hand
    reg planned;                  // every burst of the one in hand is planned and another request may come
    reg checking;                 // first cycle of a request: validate it
    reg [ADDR_BITS-1:0] next_address;
    reg [31:0] issue_left;

    // ----- Next burst -----
    wire [LANE_BITS-1:0] burst_lane = LANES > 1 ? next_address[STRIPE_BITS +: LANE_BITS] : 1'b0;
    wire [31:0] chunk_left = CHUNK_BEATS - {{(32-STRIPE_BITS+SIZE){1'b0}}, next_address[STRIPE_BITS-1:SIZE]};
    wire [31:0] cap = chunk_left < MAX_BURST ? chunk_left : MAX_BURST;
    wire [31:0] burst = issue_left < cap ? issue_left : cap;
    wire [ADDR_BITS-1:0] lane_address;
    generate if (LOCAL_ADDRESSING != 0 && LANES > 1) begin : local_map
        assign lane_address = {{LANE_BITS{1'b0}}, next_address[ADDR_BITS-1:STRIPE_BITS+LANE_BITS],
                               next_address[STRIPE_BITS-1:0]};
    end else begin : global_map
        assign lane_address = next_address;
    end endgenerate

    // ----- Per-lane state -----
    reg [LANES-1:0] ar_pending;
    reg [ADDR_BITS-1:0] ar_address [0:LANES-1];
    reg [7:0] ar_length [0:LANES-1];
    reg [7:0] outstanding [0:LANES-1];
    // FIFO words promised to issued bursts and not yet taken by the merger.
    reg [FIFO_PTR:0] reserved [0:LANES-1];
    reg [FIFO_PTR:0] fifo_count [0:LANES-1];
    reg [LANES-1:0] fifo_some;                    // fifo_count != 0
    reg [FIFO_PTR-1:0] fifo_head [0:LANES-1];
    reg [FIFO_PTR-1:0] fifo_tail [0:LANES-1];

    // ----- Order queue: (lane, beats) per issued burst -----
    reg [LANE_BITS-1:0] order_lane [0:ORDER_DEPTH-1];
    reg [8:0] order_beats [0:ORDER_DEPTH-1];
    reg [ORDER_PTR-1:0] order_head, order_tail;
    reg [ORDER_PTR:0] order_count;
    reg head_valid;               // the burst being merged
    reg [LANE_BITS-1:0] head_lane;
    reg [8:0] head_left;          // beats still to deliver of it

    // ----- Planned burst -----
    reg plan_valid;
    reg [LANE_BITS-1:0] plan_lane;
    reg [ADDR_BITS-1:0] plan_address;
    reg [8:0] plan_beats;
    wire [31:0] lane_used = {{(31-FIFO_PTR){1'b0}}, reserved[plan_lane]} + {23'd0, plan_beats};
    wire reserve = plan_valid && !failed && !ar_pending[plan_lane] &&
                   outstanding[plan_lane] < OUTSTANDING && lane_used <= DEPTH &&
                   order_count < ORDER_DEPTH;
    wire plan = active && !failed && !checking && issue_left != 0 && (!plan_valid || reserve);

    // ----- Merge -----
    wire [LANE_BITS-1:0] merge_lane = head_lane;
    reg [8*DATA_BYTES-1:0] merged_data, out_beat, spare_beat;
    reg merged_valid, out_full, spare_valid;
    wire merged_go = merged_valid && !spare_valid;
    wire drained = !merged_valid && !out_full && !spare_valid;
    assign out_valid = out_full && !failed;
    assign out_data = out_beat;
    wire pop = head_valid && fifo_some[head_lane] && !failed && (!merged_valid || !spare_valid);
    wire head_last = pop && head_left == 1;
    wire head_load = order_count != 0 && (!head_valid || head_last);

    reg [8*DATA_BYTES-1:0] lane_head_data [0:LANES-1];
    wire finishing;
    reg [LANES-1:0] beat_now, last_now, error_now;
    wire any_error = |error_now;
    always @(posedge clk) begin
        if (pop) merged_data <= lane_head_data[merge_lane];
        if (out_ready || !out_full) out_beat <= spare_valid ? spare_beat : merged_data;
        else if (merged_go) spare_beat <= merged_data;
        if (reset || (finishing && failed)) begin
            merged_valid <= 0;
            out_full <= 0;
            spare_valid <= 0;
        end else begin
            if (pop) merged_valid <= 1;
            else if (merged_go) merged_valid <= 0;
            if (out_ready || !out_full) begin
                out_full <= spare_valid || merged_go;
                spare_valid <= 0;
            end else if (merged_go) spare_valid <= 1;
        end
    end

    integer l;
    always @* begin
        for (l = 0; l < LANES; l = l + 1) begin
            beat_now[l] = m_axi_rvalid[l] && m_axi_rready[l];
            last_now[l] = beat_now[l] && m_axi_rlast[l];
            error_now[l] = beat_now[l] && m_axi_rresp[2*l +: 2] != 2'b00;
        end
    end

    // An error beat belongs to an outstanding burst and an unissued burst keeps
    // plan_valid or issue_left set unless the request failed, so neither needs a
    // term of its own here.
    reg quiet;
    always @* begin
        quiet = 1;
        for (l = 0; l < LANES; l = l + 1)
            if (ar_pending[l] || outstanding[l] != 0)
                quiet = 0;
    end
    assign request_ready = !active || (planned && !failed);
    always @(posedge clk) planned <= !reset && active && !last && !checking && issue_left == 0 && !failed && !(request_valid && request_ready);
    assign finishing = active && !checking && quiet &&
                     (failed || (last && issue_left == 0 && !plan_valid && order_count == 0 && !head_valid && drained));

    genvar g;
    generate for (g = 0; g < LANES; g = g + 1) begin : lane
        assign m_axi_araddr[g*ADDR_BITS +: ADDR_BITS] = ar_address[g];
        assign m_axi_arlen[8*g +: 8] = ar_length[g];
        assign m_axi_arsize[3*g +: 3] = SIZE[2:0];
        assign m_axi_arburst[2*g +: 2] = 2'b01;
        assign m_axi_arvalid[g] = ar_pending[g];
        assign m_axi_rready[g] = 1'b1;
        // Beats that arrive with an error are stored too; `failed` then keeps the
        // merger from taking them and the FIFOs are emptied when the request ends.
        wire push = beat_now[g] && !failed;
        wire take = pop && merge_lane == g;
        // A refused beat may land in the free slot: only fifo_tail makes it count.
        wire arrived;                              // a stored beat that the merger may take next
        if (BLOCK) begin : block
            (* ram_style = "block" *) reg [8*DATA_BYTES-1:0] fifo [0:DEPTH-1];
            reg [8*DATA_BYTES-1:0] q;
            reg stored;
            wire [FIFO_PTR-1:0] next_head = fifo_head[g] + FIFO_PTR'(take);
            always @(posedge clk) begin
                if (beat_now[g]) fifo[fifo_tail[g]] <= m_axi_rdata[g*8*DATA_BYTES +: 8*DATA_BYTES];
                q <= fifo[next_head];
                stored <= !reset && push;
            end
            always @* lane_head_data[g] = q;
            assign arrived = stored;
        end else begin : luts
            reg [8*DATA_BYTES-1:0] fifo [0:DEPTH-1];
            always @(posedge clk)
                if (beat_now[g]) fifo[fifo_tail[g]] <= m_axi_rdata[g*8*DATA_BYTES +: 8*DATA_BYTES];
            always @* lane_head_data[g] = fifo[fifo_head[g]];
            assign arrived = push;
        end
        always @(posedge clk) begin
            if (reset) begin
                ar_pending[g] <= 0;
                ar_address[g] <= 0;
                ar_length[g] <= 0;
                outstanding[g] <= 0;
                reserved[g] <= 0;
                fifo_count[g] <= 0;
                fifo_some[g] <= 0;
                fifo_head[g] <= 0;
                fifo_tail[g] <= 0;
            end else begin
                if (reserve && plan_lane == g) begin
                    ar_pending[g] <= 1;
                    ar_address[g] <= plan_address;
                    ar_length[g] <= plan_beats[7:0] - 8'd1;
                end else if (m_axi_arvalid[g] && m_axi_arready[g])
                    ar_pending[g] <= 0;
                outstanding[g] <= outstanding[g] + ((reserve && plan_lane == g) ? 8'd1 : 8'd0) -
                                  (last_now[g] ? 8'd1 : 8'd0);
                reserved[g] <= reserved[g] + ((reserve && plan_lane == g) ? (FIFO_PTR+1)'(plan_beats) : 1'b0) -
                               (take ? 1'b1 : 1'b0);
                if (push)
                    fifo_tail[g] <= fifo_tail[g] + 1'b1;
                if (take)
                    fifo_head[g] <= fifo_head[g] + 1'b1;
                fifo_count[g] <= fifo_count[g] + (arrived ? 1'b1 : 1'b0) - (take ? 1'b1 : 1'b0);
                fifo_some[g] <= arrived || fifo_count[g] > (take ? 1'b1 : 1'b0);
                if (finishing && failed) begin
                    reserved[g] <= 0;
                    fifo_count[g] <= 0;
                    fifo_some[g] <= 0;
                    fifo_head[g] <= 0;
                    fifo_tail[g] <= 0;
                end
            end
        end
    end endgenerate

    always @(posedge clk) begin
        if (reset) begin
            active <= 0;
            failed <= 0;
            last <= 1;
            checking <= 0;
            next_address <= 0;
            issue_left <= 0;
            order_head <= 0;
            order_tail <= 0;
            order_count <= 0;
            plan_valid <= 0;
            head_valid <= 0;
            head_left <= 0;
            done <= 0;
            error <= 0;
        end else begin
            done <= 0;
            if (request_valid && request_ready) begin
                active <= 1;
                last <= request_last;
                failed <= 0;
                checking <= 1;
                next_address <= request_address;
                issue_left <= request_beats;
                error <= 0;
            end
            if (checking) begin
                checking <= 0;
                failed <= failed || next_address[SIZE-1:0] != 0 || issue_left == 0;
            end
            if (plan) begin
                plan_lane <= burst_lane;
                plan_address <= lane_address;
                plan_beats <= burst[8:0];
                next_address <= next_address + burst * DATA_BYTES;
                issue_left <= issue_left - burst;
            end
            if (plan) plan_valid <= 1;
            else if (reserve) plan_valid <= 0;
            if (reserve) begin
                order_lane[order_tail] <= plan_lane;
                order_beats[order_tail] <= plan_beats;
                order_tail <= order_tail + 1'b1;
            end
            if (any_error)
                failed <= 1;
            if (head_load) begin
                head_lane <= order_lane[order_head];
                head_left <= order_beats[order_head];
                head_valid <= 1;
                order_head <= order_head + 1'b1;
            end else if (head_last) head_valid <= 0;
            else if (pop) head_left <= head_left - 1'b1;
            order_count <= order_count + (reserve ? 1'b1 : 1'b0) - (head_load ? 1'b1 : 1'b0);
            if (finishing) begin
                active <= 0;
                done <= 1;
                error <= failed;
                if (failed) begin
                    plan_valid <= 0;
                    head_valid <= 0;
                    order_head <= 0;
                    order_tail <= 0;
                    order_count <= 0;
                    head_left <= 0;
                end
            end
        end
    end
`ifdef FORMAL
    // The scoreboard below follows one request at a time.
    always @(posedge clk) assume (request_last);
    // The terms left out of `finishing` cannot occur with it.
    always @(posedge clk)
        if (!reset && finishing) assert (!reserve && !any_error);
    // A per-lane scoreboard models ordered AXI responses. Reinsert the
    // stripe selector for local addresses before checking merged data.
    reg [ADDR_BITS-1:0] expected_address;
    reg [31:0] remaining;
    reg saw_bus_error;
    always @(posedge clk) begin
        if (reset) begin
            saw_bus_error <= 0;
            remaining <= 0;
            expected_address <= 0;
        end else begin
            if (any_error)
                saw_bus_error <= 1;
            if (saw_bus_error) begin
                assert (!out_valid && !reserve);
                if (done) assert (error);
            end
            if (done) begin
                assert (!active && order_count == 0 && drained);
                if (!error) assert (remaining == 0);
                saw_bus_error <= 0;
            end
            if (request_valid && request_ready) begin
                expected_address <= request_address;
                remaining <= request_beats;
            end
            if (out_valid && out_ready) begin
                assert (remaining != 0);
                assert (out_data[ADDR_BITS-1:0] == expected_address);
                expected_address <= expected_address + DATA_BYTES;
                remaining <= remaining - 1;
            end
        end
    end
    generate for (g = 0; g < LANES; g = g + 1) begin : proof
        localparam integer PTR = OUTSTANDING > 1 ? $clog2(OUTSTANDING) : 1;
        reg [PTR-1:0] head, tail;
        reg [PTR:0] queued;
        reg [ADDR_BITS-1:0] base [0:OUTSTANDING-1];
        reg [7:0] length [0:OUTSTANDING-1];
        reg [7:0] offset;
        wire accepted = ar_pending[g] && m_axi_arready[g];
        wire retired = m_axi_rvalid[g] && m_axi_rlast[g];
        wire [ADDR_BITS-1:0] tag;
        if (LOCAL_ADDRESSING && LANES > 1) begin
            assign tag = {ar_address[g][ADDR_BITS-LANE_BITS-1:STRIPE_BITS],
                          LANE_BITS'(g), ar_address[g][STRIPE_BITS-1:0]};
        end else begin
            assign tag = ar_address[g];
        end
        wire [ADDR_BITS-1:0] response = base[head] + offset * DATA_BYTES;
        always @(posedge clk) begin
            if (reset) begin
                head <= 0;
                tail <= 0;
                queued <= 0;
                offset <= 0;
            end else begin
                assert (m_axi_rready[g]);
                assert (reserved[g] <= DEPTH && fifo_some[g] == (fifo_count[g] != 0));
                if (!failed) assert (fifo_count[g] <= reserved[g]);
                assert (queued + ar_pending[g] == outstanding[g]);
                assert (queued <= OUTSTANDING);
                if (done)
                    assert (queued == 0 && !ar_pending[g] && reserved[g] == 0 && fifo_count[g] == 0);
                if (ar_pending[g]) begin
                    assert (ar_address[g][11:0] + (ar_length[g] + 1) * DATA_BYTES <= 4096);
                    if (LOCAL_ADDRESSING && LANES > 1)
                        assert (ar_address[g] >> (ADDR_BITS-LANE_BITS) == 0);
                    else if (LANES > 1)
                        assert (ar_address[g][STRIPE_BITS +: LANE_BITS] == g);
                end
                if (accepted) begin
                    assert (queued < OUTSTANDING);
                    base[tail] <= tag;
                    length[tail] <= ar_length[g];
                    tail <= tail == OUTSTANDING-1 ? 0 : tail + 1'b1;
                end
                if (m_axi_rvalid[g]) begin
                    assume (queued != 0 && m_axi_rlast[g] == (offset == length[head]));
                    if (!error_now[g])
                        assume (m_axi_rdata[8*DATA_BYTES*g +: ADDR_BITS] == response);
                    offset <= retired ? 0 : offset + 1'b1;
                    if (retired)
                        head <= head == OUTSTANDING-1 ? 0 : head + 1'b1;
                end
                queued <= queued + accepted - retired;
            end
        end
    end endgenerate
`endif
endmodule
