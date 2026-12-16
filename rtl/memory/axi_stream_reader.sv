`timescale 1ns/1ps

// Wide AXI4 read master for weight streaming.
//
// One request moves `beats` aligned DATA_BYTES-wide beats into an output
// stream. Up to MAX_OUTSTANDING bursts are in flight. A burst is issued only
// when the FIFO has credit for every beat of every in-flight burst, so RREADY
// stays high and the interconnect is never backpressured by this master.
// Bursts never cross 4 KB. An error response is sticky: no further bursts are
// issued, outstanding beats are drained and discarded, and completion reports
// the error only after the bus is quiet.
module axi_stream_reader #(
    parameter integer DATA_BYTES = 32,
    parameter integer MAX_OUTSTANDING = 4,
    parameter integer FIFO_DEPTH = 128,
    parameter integer ADDR_BITS = 32
) (
    input wire clk,
    input wire reset,

    input wire request_valid,
    output wire request_ready,
    input wire [ADDR_BITS-1:0] request_address,
    input wire [31:0] request_beats,

    output wire out_valid,
    input wire out_ready,
    output wire [8*DATA_BYTES-1:0] out_data,
    output reg done,
    output reg error,

    output wire [ADDR_BITS-1:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen,
    output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,
    output wire m_axi_arvalid,
    input wire m_axi_arready,
    input wire [8*DATA_BYTES-1:0] m_axi_rdata,
    input wire [1:0] m_axi_rresp,
    input wire m_axi_rlast,
    input wire m_axi_rvalid,
    output wire m_axi_rready
);
    localparam integer SIZE = DATA_BYTES == 4 ? 2 : DATA_BYTES == 8 ? 3 :
                              DATA_BYTES == 16 ? 4 : DATA_BYTES == 32 ? 5 :
                              DATA_BYTES == 64 ? 6 : 7;
    localparam integer BOUNDARY_BEATS = 4096 / DATA_BYTES;
    localparam integer MAX_BURST = BOUNDARY_BEATS < 256 ? BOUNDARY_BEATS : 256;
    localparam integer PTR = $clog2(FIFO_DEPTH);

    initial begin
        if (DATA_BYTES < 4 || DATA_BYTES > 128 || (DATA_BYTES & (DATA_BYTES - 1)) != 0)
            $fatal(1, "DATA_BYTES must be a power of two from 4 to 128");
        if (FIFO_DEPTH < MAX_BURST || (FIFO_DEPTH & (FIFO_DEPTH - 1)) != 0)
            $fatal(1, "FIFO_DEPTH must be a power of two holding one maximum burst");
    end

    reg active;
    reg failed;
    reg [ADDR_BITS-1:0] next_address;
    reg [31:0] issue_left;
    reg [7:0] outstanding;
    reg [31:0] in_flight_beats;

    reg [8*DATA_BYTES-1:0] fifo [0:FIFO_DEPTH-1];
    reg [PTR-1:0] head, tail;
    reg [PTR:0] count;

    wire [31:0] to_boundary = (32'd4096 - {20'b0, next_address[11:0]}) / DATA_BYTES;
    wire [31:0] cap = to_boundary < MAX_BURST ? to_boundary : MAX_BURST;
    wire [31:0] burst = issue_left < cap ? issue_left : cap;
    wire [31:0] free_beats = FIFO_DEPTH - {{(31-PTR){1'b0}}, count} - in_flight_beats;
    // A burst is reserved (credit and outstanding slot) when ARVALID rises,
    // and ARVALID, ARADDR and ARLEN then hold until ARREADY, as AXI requires,
    // even if an error arrives meanwhile.
    reg ar_pending;
    reg [ADDR_BITS-1:0] ar_address;
    reg [7:0] ar_length;
    wire reserve = active && !failed && !ar_pending && issue_left != 0 &&
                   outstanding < MAX_OUTSTANDING && free_beats >= burst;
    assign m_axi_arvalid = ar_pending;
    assign m_axi_araddr = ar_address;
    assign m_axi_arlen = ar_length;
    assign m_axi_arsize = SIZE[2:0];
    assign m_axi_arburst = 2'b01;
    assign m_axi_rready = 1'b1;

    wire issue = m_axi_arvalid && m_axi_arready;
    wire beat = m_axi_rvalid && m_axi_rready;
    wire beat_error = beat && m_axi_rresp != 2'b00;
    wire push = beat && !failed && !beat_error;
    assign out_valid = count != 0;
    assign out_data = fifo[head];
    wire pop = out_valid && out_ready;

    assign request_ready = !active;

    wire quiet = outstanding == 0 && !ar_pending && !reserve;
    wire finishing = active && quiet && ((failed || beat_error) || (issue_left == 0 && count == 0));

    always @(posedge clk) begin
        if (reset) begin
            active <= 0;
            failed <= 0;
            next_address <= 0;
            issue_left <= 0;
            outstanding <= 0;
            in_flight_beats <= 0;
            head <= 0;
            tail <= 0;
            count <= 0;
            done <= 0;
            error <= 0;
            ar_pending <= 0;
            ar_address <= 0;
            ar_length <= 0;
        end else begin
            done <= 0;
            if (request_valid && request_ready) begin
                active <= 1;
                failed <= request_address[SIZE-1:0] != 0 || request_beats == 0;
                next_address <= request_address;
                issue_left <= request_beats;
                error <= 0;
            end
            if (reserve) begin
                ar_pending <= 1;
                ar_address <= next_address;
                ar_length <= burst[7:0] - 8'd1;
                next_address <= next_address + burst * DATA_BYTES;
                issue_left <= issue_left - burst;
            end else if (issue)
                ar_pending <= 0;
            outstanding <= outstanding + (reserve ? 8'd1 : 8'd0) -
                           (beat && m_axi_rlast ? 8'd1 : 8'd0);
            in_flight_beats <= in_flight_beats + (reserve ? burst : 32'd0) - (beat ? 32'd1 : 32'd0);
            if (beat_error)
                failed <= 1;
            if (push) begin
                fifo[tail] <= m_axi_rdata;
                tail <= tail + 1'b1;
            end
            if (pop)
                head <= head + 1'b1;
            count <= count + (push ? 1'b1 : 1'b0) - (pop ? 1'b1 : 1'b0);
            // A failed request drops buffered beats; the consumer is aborted.
            if (finishing) begin
                active <= 0;
                done <= 1;
                error <= failed || beat_error;
                if (failed || beat_error) begin
                    head <= 0;
                    tail <= 0;
                    count <= 0;
                end
            end
        end
    end
endmodule
