// Regression only. The V2 product top does not instantiate this module.
`timescale 1ns/1ps

// Deterministic lookup-table policy. This is the default V2 scheduler, not a
// trained network. It must only emit legal fabric fields.
module scheduler_lut #(
    parameter integer LANES = 16,
    parameter integer COLS  = 8
) (
    input  wire        prefill,
    input  wire [15:0] seq_len,
    input  wire [15:0] batch,
    output wire [7:0]  active_lanes,
    output wire [7:0]  active_columns,
    output wire [3:0]  tile_log2,
    output wire [3:0]  exec_mode,
    output wire        legal
);

function automatic [7:0] clamp8;
    input integer value;
    input integer lo;
    input integer hi;
    integer picked;
    begin
        picked = value;
        if (picked < lo) picked = lo;
        if (picked > hi) picked = hi;
        if (picked < 1) clamp8 = 8'd1;
        else if (picked > 255) clamp8 = 8'd255;
        else clamp8 = picked[7:0];
    end
endfunction

wire long_ctx = seq_len >= 16'd1024;
wire [7:0] decode_lanes = clamp8(LANES, 1, 8);
wire [7:0] decode_cols  = clamp8(COLS, 1, 2);
wire [7:0] prefill_lanes = clamp8(LANES, 1, 255);
wire [7:0] prefill_cols = clamp8(COLS, 1, 255);

assign active_lanes = prefill ? prefill_lanes : decode_lanes;
assign active_columns = prefill ? prefill_cols : decode_cols;
assign tile_log2 = long_ctx ? 4'd3 : 4'd0;
assign exec_mode = prefill ? 4'd0 : 4'd1;
assign legal = (active_lanes != 8'd0) && (active_lanes <= LANES) &&
               (active_columns != 8'd0) && (active_columns <= COLS) &&
               ((exec_mode == 4'd0) || (exec_mode == 4'd1));

endmodule
