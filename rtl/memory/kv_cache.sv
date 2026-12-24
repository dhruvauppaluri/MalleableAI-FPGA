// Regression only. The V2 product top does not instantiate this module.
// Slot indexing aliases above 16 entries. Use seq_state_engine for V2.
`timescale 1ns/1ps

// On-chip KV banks. Append-only until reset. cfg_strobe must not clear tokens.
module kv_cache #(
    parameter integer DIM = 8,
    parameter integer MAX_SEQ = 16
) (
    input  wire               clk,
    input  wire               reset,
    input  wire               cfg_strobe,
    input  wire               wr_en,
    input  wire [DIM*8-1:0]   wr_k,
    input  wire [DIM*8-1:0]   wr_v,
    output wire               wr_ready,
    input  wire               rd_start,
    input  wire               rd_ready,
    output reg                rd_valid,
    output reg                rd_last,
    output reg  [DIM*8-1:0]   rd_k,
    output reg  [DIM*8-1:0]   rd_v,
    output reg  [15:0]        seq_len,
    output wire               empty
);

reg [DIM*8-1:0] k_mem [0:15];
reg [DIM*8-1:0] v_mem [0:15];
reg [15:0] rd_idx;
reg        streaming;
wire [3:0] wr_slot = seq_len[3:0];
wire [3:0] rd_slot = rd_idx[3:0];

assign wr_ready = (!reset) && (!streaming) && (seq_len < MAX_SEQ) && (cfg_strobe === cfg_strobe);
assign empty = (seq_len == 16'd0);

always @(posedge clk)
begin
    if (reset)
    begin
        seq_len <= 16'd0;
        rd_idx <= 16'd0;
        streaming <= 1'b0;
        rd_valid <= 1'b0;
        rd_last <= 1'b0;
        rd_k <= 0;
        rd_v <= 0;
    end
    else
    begin
        if (wr_en && wr_ready)
        begin
            k_mem[wr_slot] <= wr_k;
            v_mem[wr_slot] <= wr_v;
            seq_len <= seq_len + 16'd1;
        end

        if (rd_start && !streaming && (seq_len != 16'd0))
        begin
            streaming <= 1'b1;
            rd_idx <= 16'd0;
            rd_valid <= 1'b1;
            rd_k <= k_mem[0];
            rd_v <= v_mem[0];
            rd_last <= (seq_len == 16'd1);
        end
        else if (streaming)
        begin
            if (rd_ready && rd_last)
            begin
                streaming <= 1'b0;
                rd_valid <= 1'b0;
                rd_last <= 1'b0;
            end
            else if (rd_ready)
            begin
                rd_idx <= rd_idx + 16'd1;
                rd_k <= k_mem[rd_slot + 4'd1];
                rd_v <= v_mem[rd_slot + 4'd1];
                rd_last <= (rd_idx + 16'd2 == seq_len);
            end
        end
    end
end

endmodule
