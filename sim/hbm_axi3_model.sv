`timescale 1ns/1ps

// Simulation model of HBM behind its AXI3 switch: PORTS ports onto one memory
// of WORDS 32-bit words, indexed by logical address (f2_address_map.svh).
// It is deliberately unhelpful: ready and valid stall at random, reads return
// after a random latency, and written data becomes visible only when its
// response is given. Every burst is checked for the rules of the HBM ports.
module hbm_axi3_model #(
    parameter integer PORTS = 11,
    parameter integer WORDS = 1 << 16,
    parameter integer LANE_SPACING = 0,            // every port with a multiple of this must stay in its own 2 GB
    parameter integer LATENCY = 40
) (
    input wire clk,
    input wire reset,
    input wire [1:0] stall,                        // 0 none, 1 light, 2 heavy
    input wire [PORTS*34-1:0] araddr,
    input wire [PORTS*4-1:0] arlen,
    input wire [PORTS-1:0] arid,
    input wire [PORTS-1:0] arvalid,
    output reg [PORTS-1:0] arready,
    output reg [PORTS*256-1:0] rdata,
    output reg [PORTS*2-1:0] rresp,
    output reg [PORTS-1:0] rid,
    output reg [PORTS-1:0] rlast,
    output reg [PORTS-1:0] rvalid,
    input wire [PORTS-1:0] rready,
    input wire [PORTS*34-1:0] awaddr,
    input wire [PORTS*4-1:0] awlen,
    input wire [PORTS-1:0] awvalid,
    output reg [PORTS-1:0] awready,
    input wire [PORTS*256-1:0] wdata,
    input wire [PORTS*32-1:0] wstrb,
    input wire [PORTS-1:0] wlast,
    input wire [PORTS-1:0] wvalid,
    output reg [PORTS-1:0] wready,
    output reg [PORTS*2-1:0] bresp,
    output reg [PORTS-1:0] bvalid,
    input wire [PORTS-1:0] bready
);
    reg [31:0] memory [0:WORDS-1];
    integer read_beats [0:PORTS-1];
    integer write_beats [0:PORTS-1];
    integer now = 0;
    always @(posedge clk) now <= now + 1;
    // +hbm_fault_port=P +hbm_fault_after=N: read beat N of port P returns SLVERR, or with
    // +hbm_fault_writes=1 the response of its write burst N.
    integer fault_port = -1, fault_after = 0, fault_writes = 0;
    initial begin
        void'($value$plusargs("hbm_fault_port=%d", fault_port));
        void'($value$plusargs("hbm_fault_after=%d", fault_after));
        void'($value$plusargs("hbm_fault_writes=%d", fault_writes));
    end

    function automatic [33:0] logical(input [33:0] physical);
        logical = {physical[28:12], physical[30:29], physical[33:31], physical[11:0]};
    endfunction

    genvar p;
    generate for (p = 0; p < PORTS; p = p + 1) begin : port
        localparam integer Q = 16;
        reg [33:0] rq_address [0:Q-1];
        reg rq_id [0:Q-1];
        integer rq_beats [0:Q-1], rq_time [0:Q-1];
        reg [33:0] wq_address [0:Q-1];
        integer wq_beats [0:Q-1];
        reg [255:0] store [0:16*Q-1];
        reg [31:0] mask [0:16*Q-1];
        integer done_time [0:Q-1];
        integer rq_in = 0, rq_out = 0, r_beat = 0;
        integer answers = 0;                       // not cleared by a reset, so a fault comes once
        integer wq_in = 0, w_at = 0, w_beat = 0, b_out = 0;
        reg [31:0] noise;
        reg [33:0] a, held_ar, held_aw;
        reg ar_waiting, aw_waiting;
        integer i, k;
        wire calm = stall == 0;
        // Accept with probability 1, 3/4 or 1/4.
        function automatic pass(input [1:0] bits);
            pass = calm || (stall == 1 ? bits != 0 : bits == 0);
        endfunction
        // Reads with ID 1 are weights and stay in the port's own pseudo-channel.
        task automatic check(input [33:0] physical, input integer beats, input is_write, input id);
            begin
                a = logical(physical);
                if (physical[4:0] != 0 || physical[11:0] + 32 * beats > 4096 || a / 4 + 8 * beats > WORDS ||
                    (id && physical[33:29] != p) ||
                    (!id && LANE_SPACING != 0 && p % LANE_SPACING == 0 && physical[33:31] != p / LANE_SPACING))
                    $fatal(1, "HBM port %0d: illegal %s burst at %h, %0d beats", p,
                           is_write ? "write" : "read", physical, beats);
            end
        endtask
        always @(posedge clk) begin
            noise <= {noise[30:0], noise[31] ^ noise[21] ^ noise[1] ^ noise[0]};
            if (reset) begin
                noise <= 32'h2545f491 ^ (32'h9e3779b9 * (p + 1));
                arready[p] <= 0;
                awready[p] <= 0;
                wready[p] <= 0;
                rvalid[p] <= 0;
                bvalid[p] <= 0;
                rq_in = 0; rq_out = 0; r_beat = 0;
                wq_in = 0; w_at = 0; w_beat = 0; b_out = 0;
                ar_waiting <= 0;
                aw_waiting <= 0;
                read_beats[p] = 0;
                write_beats[p] = 0;
            end else begin
                // Requests hold until taken.
                ar_waiting <= arvalid[p] && !arready[p];
                held_ar <= araddr[34*p +: 34];
                aw_waiting <= awvalid[p] && !awready[p];
                held_aw <= awaddr[34*p +: 34];
                if (ar_waiting && (!arvalid[p] || araddr[34*p +: 34] !== held_ar)) $fatal(1, "HBM port %0d: AR changed", p);
                if (aw_waiting && (!awvalid[p] || awaddr[34*p +: 34] !== held_aw)) $fatal(1, "HBM port %0d: AW changed", p);

                if (arvalid[p] && arready[p]) begin
                    check(araddr[34*p +: 34], int'(arlen[4*p +: 4]) + 1, 0, arid[p]);
                    rq_id[rq_in % Q] = arid[p];
                    rq_address[rq_in % Q] = a;
                    rq_beats[rq_in % Q] = int'(arlen[4*p +: 4]) + 1;
                    rq_time[rq_in % Q] = now + LATENCY + (calm ? 0 : int'(noise[9:5]));
                    rq_in = rq_in + 1;
                end
                arready[p] <= rq_in - rq_out < Q - 1 && pass(noise[1:0]);

                if (rvalid[p] && rready[p]) begin
                    rvalid[p] <= 0;
                    read_beats[p] = read_beats[p] + 1;
                end
                if ((!rvalid[p] || rready[p]) && rq_out != rq_in && now >= rq_time[rq_out % Q] && pass(noise[3:2])) begin
                    for (i = 0; i < 8; i = i + 1)
                        rdata[256*p + 32*i +: 32] <= memory[rq_address[rq_out % Q] / 4 + 8 * r_beat + i];
                    rresp[2*p +: 2] <= p == fault_port && fault_writes == 0 && read_beats[p] == fault_after ? 2'b10 : 2'b00;
                    rid[p] <= rq_id[rq_out % Q];
                    rlast[p] <= r_beat + 1 == rq_beats[rq_out % Q];
                    rvalid[p] <= 1;
                    r_beat = r_beat + 1;
                    if (r_beat == rq_beats[rq_out % Q]) begin
                        r_beat = 0;
                        rq_out = rq_out + 1;
                    end
                end

                // Write data is taken only after its address, the least forgiving choice.
                if (wvalid[p] && wready[p]) begin
                    if (w_at == wq_in) $fatal(1, "HBM model: data without an address");
                    store[(w_at % Q) * 16 + w_beat] = wdata[256*p +: 256];
                    mask[(w_at % Q) * 16 + w_beat] = wstrb[32*p +: 32];
                    write_beats[p] = write_beats[p] + 1;
                    w_beat = w_beat + 1;
                    if (wlast[p] !== (w_beat == wq_beats[w_at % Q])) $fatal(1, "HBM port %0d: WLAST at beat %0d", p, w_beat);
                    if (wlast[p]) begin
                        done_time[w_at % Q] = now + LATENCY / 2 + (calm ? 0 : int'(noise[13:10]));
                        w_beat = 0;
                        w_at = w_at + 1;
                    end
                end
                if (awvalid[p] && awready[p]) begin
                    check(awaddr[34*p +: 34], int'(awlen[4*p +: 4]) + 1, 1, 0);
                    wq_address[wq_in % Q] = a;
                    wq_beats[wq_in % Q] = int'(awlen[4*p +: 4]) + 1;
                    wq_in = wq_in + 1;
                end
                awready[p] <= wq_in - b_out < Q - 1 && pass(noise[15:14]);
                // Ready may stay up only while a beat of a known burst is still due.
                wready[p] <= pass(noise[17:16]) &&
                             (wq_in - w_at > 1 || (wq_in - w_at == 1 && w_beat < wq_beats[w_at % Q]));

                if (bvalid[p] && bready[p]) bvalid[p] <= 0;
                if ((!bvalid[p] || bready[p]) && b_out != w_at && now >= done_time[b_out % Q] && pass(noise[19:18])) begin
                    for (k = 0; k < wq_beats[b_out % Q]; k = k + 1)
                        for (i = 0; i < 32; i = i + 1)
                            if (mask[(b_out % Q) * 16 + k][i])
                                memory[wq_address[b_out % Q] / 4 + 8 * k + i / 4][8*(i % 4) +: 8] =
                                    store[(b_out % Q) * 16 + k][8*i +: 8];
                    bvalid[p] <= 1;
                    bresp[2*p +: 2] <= p == fault_port && fault_writes != 0 && answers == fault_after ? 2'b10 : 2'b00;
                    answers = answers + 1;
                    b_out = b_out + 1;
                end
            end
        end
    end endgenerate
endmodule
