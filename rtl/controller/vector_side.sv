`timescale 1ns/1ps

// One side's compute units (ADR-0021): the vector unit and, with KV8, the attention
// unit of ADR-0019. Both register their scratch addresses; kv8_active says whose command
// runs. The commands of a twin step start both sides in the same cycle, and no
// latency depends on data, so the sides stay in step.
module vector_side #(
    parameter integer HEAD_DIM = 128,
    parameter integer LANES = 16,
    parameter integer SCORE_WORDS = 4096,
    parameter integer SCRATCH_LATENCY = 1,
    parameter integer KV8 = 0,
    parameter integer BATCHED = 0,                 // ADR-0022
    parameter integer STREAM_LANES = LANES,        // words of a key or value beat
    parameter integer TAG = 0                      // keeps equal instances apart in reports
) (
    input wire clk, reset,
    input wire transform_start, transform_pack,    // a vector command, and whether it packs
    input wire attend_start, attend_command,       // an attend, and whether the command is one
    input wire skip_last,                          // attend: leave out the last position
    input wire cancel,
    input wire [7:0] operation,
    input wire [15:0] source, destination, auxiliary, extra, count, table_base,
    input wire [15:0] query, context_base, attend_table, positions, value_offset,
    input wire [2:0] last_query,
    input wire beat_valid,
    input wire [32*STREAM_LANES-1:0] beat,
    output wire beat_ready, stalled, done, error,

    output wire [16*LANES-1:0] read_a, read_b, read_c,
    input wire [32*LANES-1:0] data_a, data_b, data_c,
    output wire write_enable,
    output wire [15:0] write_address,
    output wire [32*LANES-1:0] write_data,
    output wire [LANES-1:0] write_mask
);
    wire ops_done, ops_error, ops_stalled, ops_ready, ops_write_enable;
    wire [16*LANES-1:0] ops_a, ops_b, ops_c;
    wire [15:0] ops_write_address;
    wire [32*LANES-1:0] ops_write_data;
    wire [LANES-1:0] ops_write_mask;
    generate if (KV8 != 0) begin : byte_attention
        reg kv8_active;
        always @(posedge clk)
            if (reset) kv8_active <= 0;
            else if (attend_start) kv8_active <= 1;
            else if (transform_start) kv8_active <= transform_pack;
        wire unit_done, unit_error, unit_write_enable;
        wire [16*LANES-1:0] unit_a, unit_b, unit_c;
        wire [15:0] unit_write_address;
        wire [32*LANES-1:0] unit_write_data;
        wire [LANES-1:0] unit_write_mask;
        kv8_unit #(.HEAD_DIM(HEAD_DIM), .LANES(LANES), .POSITIONS(SCORE_WORDS),
                   .SCRATCH_LATENCY(SCRATCH_LATENCY)) attention (
            .clk(clk), .reset(reset), .pack_start(transform_start && transform_pack), .attend_start(attend_start),
            .source(attend_command ? query : source), .destination(attend_command ? context_base : destination),
            .shifts(attend_command ? attend_table : auxiliary), .count(attend_command ? positions : count),
            .value_offset(value_offset), .pair(last_query[0]), .skip_last(skip_last), .cancel(cancel),
            .done(unit_done), .error(unit_error), .stalled(stalled),
            .beat_valid(beat_valid), .beat_ready(beat_ready), .beat(beat),
            .read_a_lanes(unit_a), .read_b_lanes(unit_b), .read_c_lanes(unit_c),
            .data_a_in(data_a), .data_b_in(data_b), .data_c_in(data_c), .write_enable(unit_write_enable),
            .write_address(unit_write_address), .write_data_lanes(unit_write_data), .write_mask(unit_write_mask));
        assign done = ops_done || unit_done;
        assign error = kv8_active ? unit_error : ops_error;
        assign read_a = kv8_active ? unit_a : ops_a;
        assign read_b = kv8_active ? unit_b : ops_b;
        assign read_c = kv8_active ? unit_c : ops_c;
        assign write_enable = kv8_active ? unit_write_enable : ops_write_enable;
        assign write_address = kv8_active ? unit_write_address : ops_write_address;
        assign write_data = kv8_active ? unit_write_data : ops_write_data;
        assign write_mask = kv8_active ? unit_write_mask : ops_write_mask;
    end else begin : word_attention
        assign {done, error, stalled, beat_ready} = {ops_done, ops_error, ops_stalled, ops_ready};
        assign {read_a, read_b, read_c} = {ops_a, ops_b, ops_c};
        assign {write_enable, write_address, write_data, write_mask} =
               {ops_write_enable, ops_write_address, ops_write_data, ops_write_mask};
    end endgenerate

    wire word_attend = KV8 == 0 && attend_command;
    v2_scaled_ops #(.HEAD_DIM(HEAD_DIM), .VLANES(LANES), .SCORE_WORDS(KV8 != 0 ? 2 : SCORE_WORDS),
                    .ATTENTION(KV8 == 0), .BATCHED(BATCHED), .SCRATCH_LATENCY(SCRATCH_LATENCY)) scaled_transform (
        .clk(clk), .reset(reset),
        .start((transform_start && !(KV8 != 0 && transform_pack)) || (KV8 == 0 && attend_start)),
        .last_query(attend_command ? last_query : 3'd0), .stream_mode(word_attend), .kv_valid(KV8 == 0 && beat_valid),
        .kv_lanes((32*LANES)'(beat)), .kv_ready(ops_ready), .abort(cancel), .stalled(ops_stalled),
        .operation(attend_command ? 8'd16 : operation),
        .source(attend_command ? query : source),
        .destination(attend_command ? context_base : destination),
        .auxiliary(attend_command ? 16'd0 : auxiliary),
        .extra(attend_command ? 16'd0 : extra),
        .count(attend_command ? positions : count),
        .table_base(attend_command ? attend_table : table_base),
        .done(ops_done), .error(ops_error),
        .read_a_lanes(ops_a), .read_b_lanes(ops_b), .read_c_lanes(ops_c),
        .data_a_in(data_a), .data_b_in(data_b), .data_c_in(data_c), .write_enable(ops_write_enable),
        .write_address(ops_write_address), .write_data_lanes(ops_write_data), .write_mask(ops_write_mask));
endmodule

// The scratch write bus of side B. Compute writers are mutually exclusive by command, and
// the DMA waits while any of them writes, as on side A.
module side_writes #(
    parameter integer LANES = 16,
    parameter integer BANKS = 16
) (
    input wire clk, reset,
    input wire vector_enable,                      // registered here, like side A's
    input wire [15:0] vector_address,
    input wire [LANES-1:0] vector_mask,
    input wire [32*LANES-1:0] vector_data,
    input wire stream_enable,
    input wire [15:0] stream_address,
    input wire [3:0] stream_mask,
    input wire [127:0] stream_data,
    input wire word_enable, dma_enable,
    input wire [15:0] word_address, dma_address,
    input wire [31:0] word_data, dma_data,
    output reg [BANKS-1:0] bank_enable,
    output reg [16*BANKS-1:0] bank_address,
    output reg [32*BANKS-1:0] bank_data
);
    localparam integer BB = $clog2(BANKS);
    reg we;
    reg [15:0] wa;
    reg [LANES-1:0] wm;
    reg [32*LANES-1:0] wd;
    always @(posedge clk) begin
        we <= !reset && vector_enable;
        wa <= vector_address;
        wm <= vector_mask;
        wd <= vector_data;
    end
    reg [BANKS-1:0] turned_we;
    reg [32*BANKS-1:0] turned_wd;
    reg [15:0] word;
    integer s, b;
    always @* begin
        turned_we = we ? BANKS'(wm) : '0;
        turned_wd = (32*BANKS)'(wd);
        for (s = 0; s < BB; s = s + 1)
            if (wa[s]) begin
                turned_we = (turned_we << (1 << s)) | (turned_we >> (BANKS - (1 << s)));
                turned_wd = (turned_wd << (32 << s)) | (turned_wd >> (32*BANKS - (32 << s)));
            end
        word = 0;
        bank_enable = turned_we;
        bank_data = turned_wd;
        for (b = 0; b < BANKS; b = b + 1)
            bank_address[16*b +: 16] = ((wa >> BB) + 16'(b < 32'(wa[BB-1:0]))) << BB | 16'(b);
        if (stream_enable)
            for (s = 0; s < 4; s = s + 1)
                if (stream_mask[s]) begin
                    word = stream_address + 16'(s);
                    bank_enable[word[BB-1:0]] = 1'b1;
                    bank_address[16*word[BB-1:0] +: 16] = word;
                    bank_data[32*word[BB-1:0] +: 32] = stream_data[32*s +: 32];
                end
        if (word_enable) begin
            bank_enable[word_address[BB-1:0]] = 1'b1;
            bank_address[16*word_address[BB-1:0] +: 16] = word_address;
            bank_data[32*word_address[BB-1:0] +: 32] = word_data;
        end
        if (dma_enable) begin
            bank_enable[dma_address[BB-1:0]] = 1'b1;
            bank_address[16*dma_address[BB-1:0] +: 16] = dma_address;
            bank_data[32*dma_address[BB-1:0] +: 32] = dma_data;
        end
    end
endmodule
