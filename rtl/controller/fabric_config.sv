`timescale 1ns/1ps

// Combinational decode/legality for unified fabric writes (kinds 6 and 7).
// The sequential controller still owns when a legal request commits.
module fabric_config_decode #(
    parameter integer LANES = 4,
    parameter integer MATRIX_COLUMNS = 1
) (
    input  wire [2:0]  cfg_kind,
    input  wire [15:0] cfg_addr,
    input  wire [31:0] cfg_data,
    output wire        fabric_kind,
    output wire        request_legal,
    output wire [15:0] lanes,
    output wire [3:0]  tile_log2,
    output wire [3:0]  exec_mode,
    output wire [7:0]  columns
);

localparam [2:0] CFG_LANES  = 3'd6;
localparam [2:0] CFG_FABRIC = 3'd7;

wire kind6 = (cfg_kind == CFG_LANES);
wire kind7 = (cfg_kind == CFG_FABRIC);
wire [15:0] kind6_lanes = cfg_data[15:0];
wire [15:0] kind7_lanes = {8'd0, cfg_data[7:0]};
wire [3:0]  kind7_tile  = cfg_data[11:8];
wire [3:0]  kind7_mode  = cfg_data[15:12];
wire [7:0]  kind7_cols  = cfg_data[23:16];

assign fabric_kind = kind6 || kind7;
assign lanes = kind7 ? kind7_lanes : kind6_lanes;
assign tile_log2 = kind7 ? kind7_tile : 4'd0;
assign exec_mode = kind7 ? kind7_mode : 4'd0;
assign columns = kind7 ? kind7_cols : 8'd1;

wire lanes_ok = (lanes != 16'd0) && (lanes <= LANES);
wire kind6_ok = kind6 && (cfg_addr == 16'd0) && lanes_ok;
wire kind7_ok = kind7 && (cfg_addr == 16'd0) && lanes_ok &&
                (kind7_tile <= 4'd8) &&
                ((kind7_mode == 4'd0) || (kind7_mode == 4'd1)) &&
                (kind7_cols <= MATRIX_COLUMNS) &&
                (cfg_data[31:24] == 8'd0);

assign request_legal = kind6_ok || kind7_ok;

endmodule
