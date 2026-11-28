`timescale 1ns/1ps

// Cycle-accurate double-buffer fill/compute overlap. fill_lat and compute_lat
// are per-tile cycle counts. depth is the number of tile buffers (2 = ping-pong).
// This hides fill latency; it does not increase peak external bandwidth.
module dma_overlap (
    input  wire        clk,
    input  wire        reset,
    input  wire        start,
    input  wire [15:0] tiles,
    input  wire [15:0] fill_lat,
    input  wire [15:0] compute_lat,
    input  wire [7:0]  depth,
    output reg         busy,
    output reg         done,
    output reg  [31:0] cycles,
    output reg  [31:0] fill_cycles,
    output reg  [31:0] compute_cycles,
    output reg  [31:0] stall_cycles,
    output reg  [31:0] overlap_cycles
);

reg [15:0] filled;
reg [15:0] computed;
reg [15:0] fill_rem;
reg [15:0] compute_rem;
reg        fill_busy;
reg        compute_busy;
wire [15:0] inflight = filled - computed;
wire can_fill = busy && !fill_busy && (filled < tiles) && (inflight < {8'd0, depth});
wire can_compute = busy && !compute_busy && (computed < filled);
wire want_compute = busy && (computed < tiles) && !compute_busy;

always @(posedge clk)
begin
    if (reset)
    begin
        busy <= 1'b0;
        done <= 1'b0;
        cycles <= 32'd0;
        fill_cycles <= 32'd0;
        compute_cycles <= 32'd0;
        stall_cycles <= 32'd0;
        overlap_cycles <= 32'd0;
        filled <= 16'd0;
        computed <= 16'd0;
        fill_busy <= 1'b0;
        compute_busy <= 1'b0;
        fill_rem <= 16'd0;
        compute_rem <= 16'd0;
    end
    else
    begin
        done <= 1'b0;
        if (start && !busy)
        begin
            busy <= 1'b1;
            cycles <= 32'd0;
            fill_cycles <= 32'd0;
            compute_cycles <= 32'd0;
            stall_cycles <= 32'd0;
            overlap_cycles <= 32'd0;
            filled <= 16'd0;
            computed <= 16'd0;
            fill_busy <= 1'b0;
            compute_busy <= 1'b0;
        end
        else if (busy)
        begin
            cycles <= cycles + 1'b1;
            if (want_compute && !can_compute)
                stall_cycles <= stall_cycles + 1'b1;

            if (can_fill)
            begin
                fill_busy <= 1'b1;
                fill_rem <= fill_lat;
            end
            else if (fill_busy)
            begin
                fill_cycles <= fill_cycles + 1'b1;
                if (fill_rem <= 16'd1)
                begin
                    fill_busy <= 1'b0;
                    filled <= filled + 1'b1;
                end
                else
                    fill_rem <= fill_rem - 1'b1;
            end

            if (can_compute)
            begin
                compute_busy <= 1'b1;
                compute_rem <= compute_lat;
            end
            else if (compute_busy)
            begin
                compute_cycles <= compute_cycles + 1'b1;
                if (compute_rem <= 16'd1)
                begin
                    compute_busy <= 1'b0;
                    computed <= computed + 1'b1;
                end
                else
                    compute_rem <= compute_rem - 1'b1;
            end

            if ((fill_busy || can_fill) && (compute_busy || can_compute))
                overlap_cycles <= overlap_cycles + 1'b1;

            if (!fill_busy && !compute_busy && !can_fill && !can_compute && (computed == tiles) && (filled == tiles))
            begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
end

endmodule
