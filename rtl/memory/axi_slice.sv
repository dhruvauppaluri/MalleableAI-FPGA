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
