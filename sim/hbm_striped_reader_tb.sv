`timescale 1ns/1ps

// Randomised test for hbm_striped_reader: random requests over LANES ports with
// different per-lane latencies and random stalls must come out in address
// order. Checks burst legality (length, 4 KB, the lane each chunk belongs to,
// local addressing), consumer backpressure, and error injection.
module hbm_striped_reader_tb #(
    parameter integer LANES = 4,
    parameter integer DATA_BYTES = 32,
    parameter integer MAX_BURST = 16,
    parameter integer STRIPE_BYTES = 1024,
    parameter integer LOCAL_ADDRESSING = 1
);
    localparam integer ADDR_BITS = 34;
    localparam integer BW = DATA_BYTES / 4;
    localparam integer MEM_WORDS = 1 << 16;
    localparam integer STRIPE_BITS = $clog2(STRIPE_BYTES);
    localparam integer QUEUE = 16;

    reg clk = 0;
    always #5 clk = !clk;
    reg reset = 1;
    reg request_valid = 0;
    wire request_ready;
    reg [ADDR_BITS-1:0] request_address = 0;
    reg [31:0] request_beats = 0;
    reg request_last = 1;
    wire out_valid;
    reg out_ready = 0;
    wire [8*DATA_BYTES-1:0] out_data;
    wire done, error;
    wire [LANES*ADDR_BITS-1:0] m_axi_araddr;
    wire [LANES*8-1:0] m_axi_arlen;
    wire [LANES*3-1:0] m_axi_arsize;
    wire [LANES*2-1:0] m_axi_arburst;
    wire [LANES-1:0] m_axi_arvalid, m_axi_rready;
    reg [LANES-1:0] m_axi_arready, m_axi_rlast, m_axi_rvalid;
    reg [LANES*8*DATA_BYTES-1:0] m_axi_rdata;
    reg [LANES*2-1:0] m_axi_rresp;

    hbm_striped_reader #(.LANES(LANES), .DATA_BYTES(DATA_BYTES), .ADDR_BITS(ADDR_BITS),
                         .STRIPE_BYTES(STRIPE_BYTES), .MAX_BURST(MAX_BURST), .OUTSTANDING(4),
                         .LANE_FIFO(64), .ORDER_DEPTH(64), .LOCAL_ADDRESSING(LOCAL_ADDRESSING)) dut (.*);

    reg [31:0] memory [0:MEM_WORDS-1];
    reg [31:0] lfsr = 32'h9e3779b9;
    always @(posedge clk) lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    integer stall_mode = 1;
    integer fault_lane = -1, fault_after = -1;
    integer cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;

    // Per-lane model: queued bursts, lane-dependent latency, random stalls.
    reg [ADDR_BITS-1:0] q_address [0:LANES-1][0:QUEUE-1];
    integer q_beats [0:LANES-1][0:QUEUE-1];
    integer q_ready [0:LANES-1][0:QUEUE-1];
    integer q_head [0:LANES-1], q_tail [0:LANES-1], q_count [0:LANES-1];
    reg [ADDR_BITS-1:0] cur_address [0:LANES-1];
    integer cur_left [0:LANES-1];
    integer lane_beats [0:LANES-1];
    integer i, ln, w;

    function automatic [ADDR_BITS-1:0] to_global(input integer lane_id, input [ADDR_BITS-1:0] a);
        if (LOCAL_ADDRESSING != 0 && LANES > 1)
            to_global = (((a >> STRIPE_BITS) * LANES + lane_id) << STRIPE_BITS) |
                        (a & (STRIPE_BYTES - 1));
        else
            to_global = a;
    endfunction

    always_comb begin
        for (ln = 0; ln < LANES; ln = ln + 1) begin
            m_axi_arready[ln] = q_count[ln] < QUEUE && (stall_mode == 0 || lfsr[ln % 32]);
            m_axi_rvalid[ln] = cur_left[ln] != 0 && (stall_mode == 0 || lfsr[(ln + 7) % 32]);
            m_axi_rlast[ln] = cur_left[ln] == 1;
            m_axi_rresp[2*ln +: 2] = (ln == fault_lane && lane_beats[ln] == fault_after) ? 2'b10 : 2'b00;
            for (w = 0; w < BW; w = w + 1)
                m_axi_rdata[ln*8*DATA_BYTES + 32*w +: 32] =
                    memory[(to_global(ln, cur_address[ln]) >> 2) + w];
        end
    end

    reg [ADDR_BITS-1:0] g;
    always @(posedge clk) begin
        for (ln = 0; ln < LANES; ln = ln + 1) begin
            if (reset) begin
                q_head[ln] = 0; q_tail[ln] = 0; q_count[ln] = 0; cur_left[ln] = 0; lane_beats[ln] = 0;
            end else begin
                if (m_axi_arvalid[ln] && m_axi_arready[ln]) begin
                    g = to_global(ln, m_axi_araddr[ln*ADDR_BITS +: ADDR_BITS]);
                    if (m_axi_arlen[8*ln +: 8] + 1 > MAX_BURST || m_axi_arsize[3*ln +: 3] != $clog2(DATA_BYTES) ||
                        m_axi_arburst[2*ln +: 2] != 1 || g % DATA_BYTES != 0 ||
                        (g & 4095) + DATA_BYTES * (m_axi_arlen[8*ln +: 8] + 1) > 4096 ||
                        ((g >> STRIPE_BITS) % LANES) != ln ||
                        (g >> STRIPE_BITS) != ((g + DATA_BYTES * m_axi_arlen[8*ln +: 8]) >> STRIPE_BITS))
                        $fatal(1, "lane %0d illegal burst addr %h len %0d", ln, g, m_axi_arlen[8*ln +: 8]);
                    q_address[ln][q_tail[ln]] = m_axi_araddr[ln*ADDR_BITS +: ADDR_BITS];
                    q_beats[ln][q_tail[ln]] = m_axi_arlen[8*ln +: 8] + 1;
                    q_ready[ln][q_tail[ln]] = cycle + 4 + 9 * ln + (lfsr[15:12]);
                    q_tail[ln] = (q_tail[ln] + 1) % QUEUE;
                    q_count[ln] = q_count[ln] + 1;
                end
                if (m_axi_rvalid[ln] && m_axi_rready[ln]) begin
                    lane_beats[ln] = lane_beats[ln] + 1;
                    cur_left[ln] = cur_left[ln] - 1;
                    cur_address[ln] = cur_address[ln] + DATA_BYTES;
                end
                if (cur_left[ln] == 0 && q_count[ln] != 0 && cycle >= q_ready[ln][q_head[ln]]) begin
                    cur_address[ln] = q_address[ln][q_head[ln]];
                    cur_left[ln] = q_beats[ln][q_head[ln]];
                    q_head[ln] = (q_head[ln] + 1) % QUEUE;
                    q_count[ln] = q_count[ln] - 1;
                end
            end
        end
    end

    task automatic run_request(input [ADDR_BITS-1:0] address, input integer beats, input expect_error);
        integer got, guard, k;
        begin
            @(negedge clk);
            request_address = address;
            request_beats = beats;
            request_valid = 1;
            while (!request_ready) @(negedge clk);
            @(negedge clk);
            request_valid = 0;
            got = 0;
            guard = 0;
            while (!done) begin
                out_ready = stall_mode == 0 || lfsr[20];
                @(posedge clk);
                if (out_valid && out_ready) begin
                    for (k = 0; k < BW; k = k + 1)
                        if (out_data[32*k +: 32] !== memory[(address >> 2) + got * BW + k])
                            $fatal(1, "beat %0d word %0d got %h expected %h", got, k,
                                   out_data[32*k +: 32], memory[(address >> 2) + got * BW + k]);
                    got = got + 1;
                end
                @(negedge clk);
                out_ready = 0;
                guard = guard + 1;
                if (guard > 200000) $fatal(1, "reader timeout");
            end
            if (error !== expect_error) $fatal(1, "error %0d expected %0d", error, expect_error);
            if (!expect_error && got != beats) $fatal(1, "delivered %0d of %0d beats", got, beats);
        end
    endtask

    // Several requests in one stream (request_last), offered while earlier beats are still due.
    integer chain_address [0:7], chain_beats [0:7];
    task automatic run_chain(input integer count, input expect_error);
        integer sent, piece, got, guard, k, accepted;
        begin
            sent = 0; piece = 0; got = 0; guard = 0;
            @(negedge clk);
            while (!done) begin
                request_valid = sent < count && (stall_mode == 0 || lfsr[3]);
                request_address = chain_address[sent % 8];
                request_beats = chain_beats[sent % 8];
                request_last = sent == count - 1;
                out_ready = stall_mode == 0 || lfsr[20];
                #1 accepted = request_valid && request_ready;
                if (out_valid && out_ready) begin
                    for (k = 0; k < BW; k = k + 1)
                        if (out_data[32*k +: 32] !== memory[(chain_address[piece] >> 2) + got * BW + k])
                            $fatal(1, "request %0d beat %0d word %0d differs", piece, got, k);
                    got = got + 1;
                    if (got == chain_beats[piece]) begin
                        got = 0;
                        piece = piece + 1;
                    end
                end
                @(negedge clk);
                if (accepted) sent = sent + 1;
                guard = guard + 1;
                if (guard > 200000) $fatal(1, "chain timeout");
            end
            request_valid = 0;
            request_last = 1;
            out_ready = 0;
            if (error !== expect_error) $fatal(1, "chain error %0d expected %0d", error, expect_error);
            if (!expect_error && (piece != count || sent != count)) $fatal(1, "chain ended after %0d of %0d", piece, count);
        end
    endtask

    integer t, u, beats, total;
    reg [ADDR_BITS-1:0] a;
    initial begin
        for (i = 0; i < MEM_WORDS; i = i + 1)
            memory[i] = $urandom;
        void'($value$plusargs("stall_mode=%d", stall_mode));
        repeat (3) @(negedge clk);
        reset = 0;
        total = 0;
        for (t = 0; t < 60; t = t + 1) begin
            beats = t % 7 == 0 ? 1 + $urandom % 3 : 1 + $urandom % 400;
            a = ($urandom % (MEM_WORDS * 4 - beats * DATA_BYTES - 4096)) & ~(DATA_BYTES - 1);
            run_request(a, beats, 0);
            total = total + beats;
        end
        for (t = 0; t < 60; t = t + 1) begin
            for (u = 0; u < 8; u = u + 1) begin
                chain_beats[u] = 1 + $urandom % (t % 3 == 0 ? 3 : t % 3 == 1 ? 40 : 300);
                chain_address[u] = ($urandom % (MEM_WORDS * 4 - chain_beats[u] * DATA_BYTES - 4096)) & ~(DATA_BYTES - 1);
            end
            run_chain(1 + t % 8, 0);
        end
        // A fault inside a chain ends it, wherever the later requests are; the next one succeeds.
        for (t = 0; t < 20; t = t + 1) begin
            for (u = 0; u < 8; u = u + 1) begin
                chain_beats[u] = 4 * LANES * STRIPE_BYTES / DATA_BYTES / 8 + 1;
                chain_address[u] = u * 512;
            end
            fault_lane = 0;
            fault_after = lane_beats[0] + $urandom % (STRIPE_BYTES / DATA_BYTES / 2);
            run_chain(8, 1);
            fault_lane = -1;
            run_chain(3, 0);
        end
        // Error on one lane: the request fails, and the next one succeeds.
        fault_lane = LANES - 1;
        fault_after = lane_beats[LANES - 1] + 1;
        run_request(0, 8 * LANES * STRIPE_BYTES / DATA_BYTES, 1);
        fault_lane = -1;
        run_request(DATA_BYTES * 3, 50, 0);
        // A misaligned request fails without any burst.
        run_request(4, 4, 1);
        $display("PASS: hbm_striped_reader %0d lanes, %0d beats in order (stripe %0d, burst <= %0d, local=%0d, stall=%0d), lane error, misalignment",
                 LANES, total, STRIPE_BYTES, MAX_BURST, LOCAL_ADDRESSING, stall_mode);
        $finish;
    end
endmodule
