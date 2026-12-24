`timescale 1ns/1ps
// Register slice for one AXI channel: two entries, every output registered, one
// transfer per cycle. It isolates both the forward and the ready path, so a
// channel can cross the device without joining the logic on its two sides.
module axi_slice #(parameter integer W = 32) (
    input wire clk, reset,
    input wire s_valid,
    output wire s_ready,
    input wire [W-1:0] s_data,
    output reg m_valid,
    input wire m_ready,
    output reg [W-1:0] m_data
);
    reg ready;
    reg [W-1:0] spare;
    assign s_ready = ready;
    // `ready` low means `spare` holds a transfer that came after m_data.
    always @(posedge clk) begin
        if (reset) begin
            m_valid <= 0;
            ready <= 1;
        end else if (m_ready || !m_valid) begin
            m_valid <= !ready || s_valid;
            ready <= 1;
        end else if (s_valid) ready <= 0;
        if (m_ready || !m_valid) m_data <= ready ? s_data : spare;
        if (ready) spare <= s_data;
    end
endmodule

// STAGES slices in a row, for wires that cross a large part of the device.
module axi_slices #(parameter integer W = 32, parameter integer STAGES = 3) (
    input wire clk, reset,
    input wire s_valid,
    output wire s_ready,
    input wire [W-1:0] s_data,
    output wire m_valid,
    input wire m_ready,
    output wire [W-1:0] m_data
);
    wire [STAGES:0] valid, ready;
    wire [W-1:0] data [0:STAGES];
    assign valid[0] = s_valid;
    assign data[0] = s_data;
    assign s_ready = ready[0];
    assign m_valid = valid[STAGES];
    assign m_data = data[STAGES];
    assign ready[STAGES] = m_ready;
    genvar i;
    generate for (i = 0; i < STAGES; i = i + 1) begin : stage
        axi_slice #(W) slice (.clk(clk), .reset(reset), .s_valid(valid[i]), .s_ready(ready[i]), .s_data(data[i]),
            .m_valid(valid[i+1]), .m_ready(ready[i+1]), .m_data(data[i+1]));
    end endgenerate
endmodule

// The last register before a memory port. `m_ready` ends in one flip-flop and not in
// the enable of every data bit, for a transfer every other cycle.
module axi_end #(parameter integer W = 32) (
    input wire clk, reset,
    input wire s_valid,
    output wire s_ready,
    input wire [W-1:0] s_data,
    output reg m_valid,
    input wire m_ready,
    output reg [W-1:0] m_data
);
    assign s_ready = !m_valid;
    always @(posedge clk) begin
        m_valid <= !reset && (m_valid ? !m_ready : s_valid);
        if (!m_valid) m_data <= s_data;
    end
endmodule
