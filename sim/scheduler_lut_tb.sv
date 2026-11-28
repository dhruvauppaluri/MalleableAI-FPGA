`timescale 1ns/1ps

module scheduler_lut_tb;
wire [7:0] lanes_p, cols_p, lanes_d, cols_d;
wire [3:0] tile_p, mode_p, tile_d, mode_d;
wire legal_p, legal_d;

scheduler_lut #(.LANES(16), .COLS(8)) prefill_dut (
    .prefill(1'b1), .seq_len(16'd128), .batch(16'd1),
    .active_lanes(lanes_p), .active_columns(cols_p),
    .tile_log2(tile_p), .exec_mode(mode_p), .legal(legal_p)
);

scheduler_lut #(.LANES(16), .COLS(8)) decode_dut (
    .prefill(1'b0), .seq_len(16'd2048), .batch(16'd1),
    .active_lanes(lanes_d), .active_columns(cols_d),
    .tile_log2(tile_d), .exec_mode(mode_d), .legal(legal_d)
);

initial
begin
    #1;
    if (!legal_p || !legal_d)
        $fatal(1, "LUT emitted an illegal configuration");
    if (lanes_p != 8'd16 || cols_p != 8'd8 || mode_p != 4'd0)
        $fatal(1, "prefill LUT is not the full fabric");
    if (lanes_d != 8'd8 || cols_d != 8'd2 || mode_d != 4'd1 || tile_d != 4'd3)
        $fatal(1, "decode LUT did not shrink compute / raise tile_log2");
    $display("PASS: deterministic scheduler LUT stays legal");
    $finish;
end
endmodule
