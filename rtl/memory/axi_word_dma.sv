`timescale 1ns/1ps

// In-order 32-bit AXI4 transport. Each descriptor transfers full words.
// The local address is a word index. The external address is a byte address.
module axi_word_dma #(
    parameter integer LOCAL_LATENCY = 1            // cycles from local_read_address to local_read_data
) (
    input wire clk,
    input wire reset,
    input wire request_valid,
    output wire request_ready,
    input wire request_write,
    input wire [31:0] request_address,
    input wire [15:0] request_local,
    input wire [15:0] request_words,
    output reg completion_valid,
    output reg completion_error,

    output reg [15:0] local_address,
    output wire local_write,
    output wire [31:0] local_write_data,
    // Synchronous scratch read for DMA_STORE: local_read_address is the word
    // whose data appears on local_read_data LOCAL_LATENCY cycles later (read-first).
    output wire [15:0] local_read_address,
    input wire [31:0] local_read_data,
    // Low while the scratch write port is taken by a compute writer this
    // cycle: the read beat then waits (RREADY stays low) instead of being lost.
    input wire local_write_ready,

    output wire [31:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen,
    output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,
    output wire m_axi_arvalid,
    input wire m_axi_arready,
    input wire [31:0] m_axi_rdata,
    input wire [1:0] m_axi_rresp,
    input wire m_axi_rlast,
    input wire m_axi_rvalid,
    output wire m_axi_rready,

    output wire [31:0] m_axi_awaddr,
    output wire [7:0] m_axi_awlen,
    output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,
    output wire m_axi_awvalid,
    input wire m_axi_awready,
    output wire [31:0] m_axi_wdata,
    output wire [3:0] m_axi_wstrb,
    output wire m_axi_wlast,
    output wire m_axi_wvalid,
    input wire m_axi_wready,
    input wire [1:0] m_axi_bresp,
    input wire m_axi_bvalid,
    output wire m_axi_bready
);
    localparam [2:0] IDLE = 0, PREPARE = 1, READ_ADDRESS = 2,
                     READ_DATA = 3, WRITE = 4, WRITE_RESPONSE = 5;
    reg [2:0] state;
    reg direction_write;
    reg [31:0] address;
    reg [15:0] remaining;
    reg [8:0] burst_words, beats_left;
    reg address_sent;
    reg read_error;

    wire [10:0] words_to_boundary = 11'd1024 - {1'b0, address[11:2]};
    wire [8:0] capped_words = remaining > 16'd256 ? 9'd256 : remaining[8:0];
    wire [8:0] next_burst_words = words_to_boundary < {2'b0, capped_words}
                                ? words_to_boundary[8:0] : capped_words;
    wire [32:0] external_end = {1'b0, request_address} + {15'b0, request_words, 2'b0};
    wire [16:0] local_end = {1'b0, request_local} + {1'b0, request_words};
    wire descriptor_valid = request_words != 0 && request_address[1:0] == 0
                            && external_end <= 33'h100000000 && local_end <= 17'h10000;
    wire read_beat = m_axi_rvalid && m_axi_rready;
    wire read_beat_failed = m_axi_rresp != 0 || m_axi_rlast != (beats_left == 1);
    wire write_address_accepted = m_axi_awvalid && m_axi_awready;
    wire write_beat = m_axi_wvalid && m_axi_wready;

    assign request_ready = state == IDLE && !completion_valid;
    assign local_write = read_beat && !read_error && !read_beat_failed;
    assign local_write_data = m_axi_rdata;
    assign m_axi_araddr = address;
    assign m_axi_arlen = burst_words[7:0] - 8'd1;
    assign m_axi_arsize = 3'd2;
    assign m_axi_arburst = 2'b01;
    assign m_axi_arvalid = state == READ_ADDRESS;
    assign m_axi_rready = state == READ_DATA && local_write_ready;
    assign m_axi_awaddr = address;
    assign m_axi_awlen = m_axi_arlen;
    assign m_axi_awsize = 3'd2;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awvalid = state == WRITE && !address_sent;
    // The beat on the write bus next cycle is the current one, or the one
    // after it when this cycle accepts a write beat (then it is already
    // presented, so its data is ready when WVALID rises for it).
    // LOCAL_LATENCY > 1: words are read ahead into a queue instead.
    wire word_ready;
    generate if (LOCAL_LATENCY == 1) begin : direct
        assign local_read_address = local_address + {15'b0, write_beat};
        assign m_axi_wdata = local_read_data;
        assign word_ready = 1'b1;
    end else begin : ahead
        reg [15:0] next, left, presented;
        reg [LOCAL_LATENCY:0] coming;              // presented, then on its way
        reg [31:0] queue [0:7];
        reg [2:0] head, tail;
        reg [3:0] promised, held;                  // with and without the words on their way
        wire fetch = left != 0 && promised != 4'd8;
        wire arrives = coming[LOCAL_LATENCY];
        assign local_read_address = presented;
        assign m_axi_wdata = queue[head];
        assign word_ready = held != 0;
        always @(posedge clk) begin
            presented <= next;
            if (arrives) queue[tail] <= local_read_data;
            if (reset || (request_valid && request_ready)) begin
                next <= request_local;
                left <= !reset && request_write && descriptor_valid ? request_words : 16'd0;
                coming <= 0;
                head <= 0;
                tail <= 0;
                promised <= 0;
                held <= 0;
            end else begin
                next <= next + 16'(fetch);
                left <= left - 16'(fetch);
                coming <= {coming[LOCAL_LATENCY-1:0], fetch};
                head <= head + 3'(write_beat);
                tail <= tail + 3'(arrives);
                promised <= promised + 4'(fetch) - 4'(write_beat);
                held <= held + 4'(arrives) - 4'(write_beat);
            end
        end
    end endgenerate
    assign m_axi_wstrb = 4'hf;
    assign m_axi_wlast = beats_left == 1;
    assign m_axi_wvalid = state == WRITE && beats_left != 0 && word_ready;
    assign m_axi_bready = state == WRITE_RESPONSE;

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            completion_valid <= 0;
            completion_error <= 0;
            direction_write <= 0;
            address <= 0;
            local_address <= 0;
            remaining <= 0;
            burst_words <= 0;
            beats_left <= 0;
            address_sent <= 0;
            read_error <= 0;
        end else begin
            completion_valid <= 0;
            case (state)
                IDLE: if (request_valid && request_ready) begin
                    if (descriptor_valid) begin
                        direction_write <= request_write;
                        address <= request_address;
                        local_address <= request_local;
                        remaining <= request_words;
                        state <= PREPARE;
                    end else begin
                        completion_valid <= 1;
                        completion_error <= 1;
                    end
                end
                PREPARE: begin
                    burst_words <= next_burst_words;
                    beats_left <= next_burst_words;
                    address_sent <= 0;
                    read_error <= 0;
                    state <= direction_write ? WRITE : READ_ADDRESS;
                end
                READ_ADDRESS: if (m_axi_arready)
                    state <= READ_DATA;
                READ_DATA: if (read_beat) begin
                    read_error <= read_error || read_beat_failed;
                    if (beats_left != 0) begin
                        beats_left <= beats_left - 1'b1;
                        local_address <= local_address + 1'b1;
                    end
                    if (m_axi_rlast) begin
                        if (read_error || read_beat_failed || remaining == {7'b0, burst_words}) begin
                            completion_valid <= 1;
                            completion_error <= read_error || read_beat_failed;
                            state <= IDLE;
                        end else begin
                            address <= address + {21'b0, burst_words, 2'b0};
                            remaining <= remaining - {7'b0, burst_words};
                            state <= PREPARE;
                        end
                    end
                end
                WRITE: begin
                    if (write_address_accepted)
                        address_sent <= 1;
                    if (write_beat) begin
                        beats_left <= beats_left - 1'b1;
                        local_address <= local_address + 1'b1;
                    end
                    if ((address_sent || write_address_accepted) &&
                        (beats_left == 0 || (write_beat && beats_left == 1)))
                        state <= WRITE_RESPONSE;
                end
                WRITE_RESPONSE: if (m_axi_bvalid) begin
                    if (m_axi_bresp != 0 || remaining == {7'b0, burst_words}) begin
                        completion_valid <= 1;
                        completion_error <= m_axi_bresp != 0;
                        state <= IDLE;
                    end else begin
                        address <= address + {21'b0, burst_words, 2'b0};
                        remaining <= remaining - {7'b0, burst_words};
                        state <= PREPARE;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
`ifdef FORMAL
    reg past_valid = 0;
    reg read_outstanding, address_outstanding;
    reg [15:0] expected_words, transferred_words;
    // Formal scratch model: the word returned in a cycle is a fixed function of
    // the address presented in the previous cycle (synchronous, read-first).
    function [31:0] fmem(input [15:0] a);
        fmem = {a, a ^ 16'h9e37};
    endfunction
    always @(posedge clk) begin
        past_valid <= 1;
        if (past_valid)
            assume (local_read_data == fmem($past(local_read_address)));
        if (reset) begin
            read_outstanding <= 0;
            address_outstanding <= 0;
            expected_words <= 0;
            transferred_words <= 0;
        end else begin
            if (request_valid && request_ready) begin
                expected_words <= request_words;
                transferred_words <= 0;
            end
            if (local_write || write_beat)
                transferred_words <= transferred_words + 1'b1;
            if (past_valid) begin
                if (completion_valid && !completion_error)
                    assert (transferred_words == expected_words);
                if (local_write || write_beat)
                    assert (transferred_words < expected_words);
                assert (!(m_axi_arvalid && m_axi_awvalid));
                if (m_axi_arvalid) begin
                    assert (!read_outstanding);
                    assert ({1'b0, m_axi_araddr[11:0]} +
                            (({5'b0, m_axi_arlen} + 13'd1) << 2) <= 13'd4096);
                end
                if (m_axi_awvalid) begin
                    assert (!address_outstanding);
                    assert ({1'b0, m_axi_awaddr[11:0]} +
                            (({5'b0, m_axi_awlen} + 13'd1) << 2) <= 13'd4096);
                end
                if (m_axi_rready)
                    assert (read_outstanding);
                if (m_axi_bready)
                    assert (address_outstanding && !m_axi_wvalid);
                if (local_write)
                    assert (m_axi_rvalid && m_axi_rready && m_axi_rresp == 0);
                // Every store beat carries the word addressed by the DMA.
                if (m_axi_wvalid)
                    assert (m_axi_wdata == fmem(local_address));
            end
            if (m_axi_arvalid && m_axi_arready)
                read_outstanding <= 1;
            if (m_axi_rvalid && m_axi_rready && m_axi_rlast)
                read_outstanding <= 0;
            if (m_axi_awvalid && m_axi_awready)
                address_outstanding <= 1;
            if (m_axi_bvalid && m_axi_bready)
                address_outstanding <= 0;
            if (past_valid && !$past(reset)) begin
                if ($past(m_axi_arvalid && !m_axi_arready)) begin
                    assert (m_axi_arvalid);
                    assert ({m_axi_araddr, m_axi_arlen} == $past({m_axi_araddr, m_axi_arlen}));
                end
                if ($past(m_axi_awvalid && !m_axi_awready)) begin
                    assert (m_axi_awvalid);
                    assert ({m_axi_awaddr, m_axi_awlen} == $past({m_axi_awaddr, m_axi_awlen}));
                end
                if ($past(m_axi_wvalid && !m_axi_wready)) begin
                    assert (m_axi_wvalid && m_axi_wlast == $past(m_axi_wlast));
                    assert (local_address == $past(local_address));
                    // Stalled: the presented address is unchanged, so the
                    // registered data (and wdata) is unchanged too.
                    assert (m_axi_wdata == $past(m_axi_wdata));
                end
            end
        end
    end
`endif
endmodule
