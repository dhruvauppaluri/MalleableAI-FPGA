`timescale 1ns/1ps

// Standalone HBM bandwidth and latency benchmark (ADR-0014, plan P0/P8).
//
// One traffic generator per lane, independent of the accelerator, so the
// memory system can be measured on its own. Each generator works in its own
// region (lane-local addresses, region_log2 bytes) and issues `bursts` bursts
// of `burst_beats` beats with up to `outstanding` reads in flight:
//
//   mode 0  read          mode 1  write
//   mode 2  write a burst, then read the same burst back (repeat)
//   pattern 0 sequential  pattern 1 random 4 KB-aligned page, sequential inside
//
// Written beats carry a pattern derived from (lane, address); reads compare
// against it when `verify` is set, so a write pass followed by a read pass is
// also a memory integrity test. Per lane the benchmark records beats read and
// written, the cycles from start to the lane's last response, read latency
// (AR accepted to first beat: minimum, sum, maximum) and mismatches/errors.
// Results are read through a small register port (lane, index).
module hbm_bench #(
    parameter integer LANES = 4,
    parameter integer DATA_BYTES = 32,
    parameter integer ADDR_BITS = 34,
    parameter integer MAX_BURST = 16,
    parameter integer MAX_OUTSTANDING = 32
) (
    input wire clk,
    input wire reset,

    input wire start,
    input wire [LANES-1:0] lane_mask,
    input wire [1:0] mode,
    input wire pattern,
    input wire verify,
    input wire [8:0] burst_beats,
    input wire [7:0] outstanding,
    input wire [31:0] bursts,
    input wire [5:0] region_log2,
    output wire busy,
    output reg done,

    input wire [$clog2(LANES > 1 ? LANES : 2)-1:0] result_lane,
    input wire [2:0] result_index,      // 0 read beats, 1 write beats, 2 cycles, 3 latency min,
    output reg [63:0] result_value,     // 4 latency sum, 5 latency max, 6 mismatches, 7 bus errors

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
    output wire [LANES-1:0] m_axi_rready,
    output wire [LANES*ADDR_BITS-1:0] m_axi_awaddr,
    output wire [LANES*8-1:0] m_axi_awlen,
    output wire [LANES*3-1:0] m_axi_awsize,
    output wire [LANES*2-1:0] m_axi_awburst,
    output wire [LANES-1:0] m_axi_awvalid,
    input wire [LANES-1:0] m_axi_awready,
    output wire [LANES*8*DATA_BYTES-1:0] m_axi_wdata,
    output wire [LANES*DATA_BYTES-1:0] m_axi_wstrb,
    output wire [LANES-1:0] m_axi_wlast,
    output wire [LANES-1:0] m_axi_wvalid,
    input wire [LANES-1:0] m_axi_wready,
    input wire [LANES*2-1:0] m_axi_bresp,
    input wire [LANES-1:0] m_axi_bvalid,
    output wire [LANES-1:0] m_axi_bready
);
    localparam integer SIZE = $clog2(DATA_BYTES);
    localparam integer QPTR = $clog2(MAX_OUTSTANDING);
    localparam integer WORDS = DATA_BYTES / 4;

    // Expected word w of the beat at byte address a of lane l.
    function automatic [31:0] pattern_word;
        input integer lane_id;
        input [ADDR_BITS-1:0] a;
        input integer w;
        reg [31:0] x;
        begin
            x = a[31:0] + 4 * w;
            pattern_word = (x * 32'h9e3779b1) ^ (32'h85ebca6b * (lane_id + 1)) ^ {a[ADDR_BITS-1:32], 2'b0};
        end
    endfunction

    reg running;
    reg [LANES-1:0] lane_done;
    reg [63:0] cycles_now;
    assign busy = running;
    reg [63:0] results [0:LANES-1][0:7];

    always @(posedge clk) begin
        if (reset) begin
            running <= 0;
            done <= 0;
            cycles_now <= 0;
        end else begin
            done <= 0;
            if (start && !running) begin
                running <= 1;
                cycles_now <= 0;
            end else if (running) begin
                cycles_now <= cycles_now + 1;
                if (&lane_done) begin
                    running <= 0;
                    done <= 1;
                end
            end
        end
    end
    integer rl;
    always @* result_value = results[result_lane][result_index];

    genvar g;
    generate for (g = 0; g < LANES; g = g + 1) begin : gen
        reg active;
        reg [31:0] read_issued, write_issued, reads_left, writes_left;
        reg [ADDR_BITS-1:0] read_next, write_next;
        reg [31:0] lfsr;
        reg [7:0] in_flight;
        reg [63:0] stamp [0:MAX_OUTSTANDING-1];
        reg [QPTR-1:0] stamp_head, stamp_tail;
        reg first_beat;
        reg [ADDR_BITS-1:0] r_address;
        reg ar_valid;
        reg [ADDR_BITS-1:0] ar_address;
        reg aw_valid, w_active, b_wait;
        reg [ADDR_BITS-1:0] aw_address, w_address, last_write;
        reg [8:0] w_left;
        wire enabled = lane_mask[g];
        wire want_write = writes_left != 0 && (mode == 2'd1 || (mode == 2'd2 && write_issued <= read_issued));
        wire [ADDR_BITS-1:0] region_mask = ({{(ADDR_BITS-1){1'b0}}, 1'b1} << region_log2) - 1'b1;
        wire [ADDR_BITS-1:0] step = {{(ADDR_BITS-9){1'b0}}, burst_beats} << SIZE;
        // Next address: sequential wraps in the region; random picks a page.
        function automatic [ADDR_BITS-1:0] advance;
            input [ADDR_BITS-1:0] current;
            input [31:0] random;
            reg [ADDR_BITS-1:0] candidate;
            begin
                candidate = (current + step) & region_mask;
                if (pattern && (candidate[11:0] == 0 || candidate[11:0] + step > 4096))
                    candidate = {{(ADDR_BITS-32){1'b0}}, random} & region_mask & ~{{(ADDR_BITS-12){1'b0}}, 12'hfff};
                if (candidate[11:0] + step > 4096)
                    candidate = (candidate & ~{{(ADDR_BITS-12){1'b0}}, 12'hfff}) + 4096 & region_mask;
                advance = candidate;
            end
        endfunction

        assign m_axi_araddr[g*ADDR_BITS +: ADDR_BITS] = ar_address;
        assign m_axi_arlen[8*g +: 8] = burst_beats[7:0] - 8'd1;
        assign m_axi_arsize[3*g +: 3] = SIZE[2:0];
        assign m_axi_arburst[2*g +: 2] = 2'b01;
        assign m_axi_arvalid[g] = ar_valid;
        assign m_axi_rready[g] = 1'b1;
        assign m_axi_awaddr[g*ADDR_BITS +: ADDR_BITS] = aw_address;
        assign m_axi_awlen[8*g +: 8] = burst_beats[7:0] - 8'd1;
        assign m_axi_awsize[3*g +: 3] = SIZE[2:0];
        assign m_axi_awburst[2*g +: 2] = 2'b01;
        assign m_axi_awvalid[g] = aw_valid;
        assign m_axi_wvalid[g] = w_active;
        assign m_axi_wlast[g] = w_active && w_left == 1;
        assign m_axi_wstrb[g*DATA_BYTES +: DATA_BYTES] = {DATA_BYTES{1'b1}};
        assign m_axi_bready[g] = 1'b1;
        genvar gw;
        for (gw = 0; gw < WORDS; gw = gw + 1) begin : wdata
            assign m_axi_wdata[g*8*DATA_BYTES + 32*gw +: 32] = pattern_word(g, w_address, gw);
        end

        wire r_beat = m_axi_rvalid[g];
        wire r_last = r_beat && m_axi_rlast[g];
        // Address of the burst whose beats are returning: issue order.
        reg [ADDR_BITS-1:0] burst_address [0:MAX_OUTSTANDING-1];
        wire [ADDR_BITS-1:0] beat_address = first_beat ? burst_address[stamp_head] : r_address;
        reg mismatch_now;
        integer cw;
        always @* begin
            mismatch_now = 0;
            for (cw = 0; cw < WORDS; cw = cw + 1)
                if (m_axi_rdata[g*8*DATA_BYTES + 32*cw +: 32] != pattern_word(g, beat_address, cw))
                    mismatch_now = 1;
        end
        wire issue_read = (!ar_valid || m_axi_arready[g]) && reads_left != 0 && !want_write &&
                          in_flight < outstanding && !b_wait && !aw_valid && !w_active;
        wire [63:0] latency_now = cycles_now - stamp[stamp_head];

        always @(posedge clk) begin
            if (reset) begin
                active <= 0;
                lane_done[g] <= 1;
                ar_valid <= 0;
                aw_valid <= 0;
                w_active <= 0;
                b_wait <= 0;
                in_flight <= 0;
                stamp_head <= 0;
                stamp_tail <= 0;
                first_beat <= 1;
                lfsr <= 32'h1234567 * (g + 1) | 1;
            end else begin
                lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
                if (start && !running) begin
                    active <= enabled;
                    lane_done[g] <= !enabled;
                    read_issued <= 0;
                    write_issued <= 0;
                    reads_left <= mode == 2'd1 ? 0 : bursts;
                    writes_left <= mode == 2'd0 ? 0 : bursts;
                    read_next <= 0;
                    write_next <= 0;
                    first_beat <= 1;
                    results[g][0] <= 0;
                    results[g][1] <= 0;
                    results[g][2] <= 0;
                    results[g][3] <= {64{1'b1}};
                    results[g][4] <= 0;
                    results[g][5] <= 0;
                    results[g][6] <= 0;
                    results[g][7] <= 0;
                end else if (active) begin
                    // Read issue.
                    if (ar_valid && m_axi_arready[g])
                        ar_valid <= 0;
                    if (issue_read) begin
                        ar_valid <= 1;
                        ar_address <= mode == 2'd2 ? last_write : read_next;
                        burst_address[stamp_tail] <= mode == 2'd2 ? last_write : read_next;
                        stamp[stamp_tail] <= cycles_now;
                        stamp_tail <= stamp_tail + 1'b1;
                        read_next <= advance(read_next, lfsr);
                        reads_left <= reads_left - 1;
                        read_issued <= read_issued + 1;
                    end
                    in_flight <= in_flight + (issue_read ? 8'd1 : 8'd0) - (r_last ? 8'd1 : 8'd0);
                    // Read data.
                    if (r_beat) begin
                        if (first_beat) begin
                            if (latency_now < results[g][3]) results[g][3] <= latency_now;
                            results[g][4] <= results[g][4] + latency_now;
                            if (latency_now > results[g][5]) results[g][5] <= latency_now;
                        end
                        r_address <= beat_address + DATA_BYTES;
                        results[g][0] <= results[g][0] + 1;
                        if (m_axi_rresp[2*g +: 2] != 2'b00)
                            results[g][7] <= results[g][7] + 1;
                        else if (verify && mismatch_now)
                            results[g][6] <= results[g][6] + 1;
                        first_beat <= r_last;
                        if (r_last)
                            stamp_head <= stamp_head + 1'b1;
                    end
                    // Write: one burst at a time (AW, then its beats, then B).
                    if (aw_valid && m_axi_awready[g])
                        aw_valid <= 0;
                    if (!aw_valid && !w_active && !b_wait && want_write &&
                        in_flight == 0 && !ar_valid) begin
                        aw_valid <= 1;
                        aw_address <= write_next;
                        w_address <= write_next;
                        last_write <= write_next;
                        w_left <= burst_beats;
                        w_active <= 1;
                        write_next <= advance(write_next, lfsr);
                        writes_left <= writes_left - 1;
                        write_issued <= write_issued + 1;
                    end
                    if (w_active && m_axi_wready[g]) begin
                        results[g][1] <= results[g][1] + 1;
                        w_address <= w_address + DATA_BYTES;
                        w_left <= w_left - 1'b1;
                        if (w_left == 1) begin
                            w_active <= 0;
                            b_wait <= 1;
                        end
                    end
                    if (b_wait && m_axi_bvalid[g]) begin
                        b_wait <= 0;
                        if (m_axi_bresp[2*g +: 2] != 2'b00)
                            results[g][7] <= results[g][7] + 1;
                    end
                    if (reads_left == 0 && writes_left == 0 && in_flight == 0 && !ar_valid &&
                        !aw_valid && !w_active && !b_wait && !(r_beat)) begin
                        active <= 0;
                        lane_done[g] <= 1;
                        results[g][2] <= cycles_now;
                    end
                end
            end
        end
    end endgenerate
endmodule
