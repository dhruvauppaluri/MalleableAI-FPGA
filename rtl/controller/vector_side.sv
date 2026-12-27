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
    input wire [1:0] skip_tail,                    // attend: leave out the last position (0), the one before it (1)
    input wire cancel,
    input wire [7:0] operation,
    input wire [15:0] source, destination, auxiliary, extra, count, table_base,
    input wire [15:0] query, context_base, attend_table, positions, value_offset,
    input wire [2:0] last_query,
    input wire [3:0] more_heads,                   // attend: heads after the first (ADR-0025)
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
    // A command waits here for one cycle, in registers of this side's own: the units may
    // lie far from the controller. Only the beats, which come much later, pass directly.
    (* keep = "true" *) reg transform_start_q, transform_pack_q, attend_start_q, attend_command_q;
    (* keep = "true" *) reg [1:0] skip_tail_q;
    (* keep = "true" *) reg cancel_q;
    (* keep = "true" *) reg [2:0] last_query_q;
    (* keep = "true" *) reg [3:0] more_heads_q;
    (* keep = "true" *) reg [7:0] operation_q;
    (* keep = "true" *) reg [15:0] source_q, destination_q, auxiliary_q, extra_q, count_q;
    (* keep = "true" *) reg [15:0] table_base_q, query_q, context_base_q, attend_table_q, positions_q;
    (* keep = "true" *) reg [15:0] value_offset_q;
    always @(posedge clk) begin
        transform_start_q <= !reset && transform_start;
        transform_pack_q <= transform_pack;
        attend_start_q <= !reset && attend_start;
        attend_command_q <= attend_command;
        skip_tail_q <= skip_tail;
        cancel_q <= !reset && cancel;
        operation_q <= operation;
        source_q <= source;
        destination_q <= destination;
        auxiliary_q <= auxiliary;
        extra_q <= extra;
        count_q <= count;
        table_base_q <= table_base;
        query_q <= query;
        context_base_q <= context_base;
        attend_table_q <= attend_table;
        positions_q <= positions;
        value_offset_q <= value_offset;
        last_query_q <= last_query;
        more_heads_q <= more_heads;
    end
    wire ops_done, ops_error, ops_stalled, ops_ready, ops_write_enable;
    wire [16*LANES-1:0] ops_a, ops_b, ops_c;
    wire [15:0] ops_write_address;
    wire [32*LANES-1:0] ops_write_data;
    wire [LANES-1:0] ops_write_mask;
    generate if (KV8 != 0) begin : byte_attention
        reg kv8_active;
        always @(posedge clk)
            if (reset) kv8_active <= 0;
            else if (attend_start_q) kv8_active <= 1;
            else if (transform_start_q) kv8_active <= transform_pack_q;
        wire unit_done, unit_error, unit_write_enable;
        wire [16*LANES-1:0] unit_a, unit_b, unit_c;
        wire [15:0] unit_write_address;
        wire [32*LANES-1:0] unit_write_data;
        wire [LANES-1:0] unit_write_mask;
        kv8_unit #(.HEAD_DIM(HEAD_DIM), .LANES(LANES), .POSITIONS(SCORE_WORDS),
                   .SCRATCH_LATENCY(SCRATCH_LATENCY)) attention (
            .clk(clk), .reset(reset), .pack_start(transform_start_q && transform_pack_q), .attend_start(attend_start_q),
            .source(attend_command_q ? query_q : source_q), .destination(attend_command_q ? context_base_q : destination_q),
            .shifts(attend_command_q ? attend_table_q : auxiliary_q), .count(attend_command_q ? positions_q : count_q),
            .value_offset(value_offset_q), .pair(last_query_q[0]), .more_heads(more_heads_q), .skip_tail(skip_tail_q), .cancel(cancel_q),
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

    wire word_attend = KV8 == 0 && attend_command_q;
    v2_scaled_ops #(.HEAD_DIM(HEAD_DIM), .VLANES(LANES), .SCORE_WORDS(KV8 != 0 ? 2 : SCORE_WORDS),
                    .ATTENTION(KV8 == 0), .BATCHED(BATCHED), .SCRATCH_LATENCY(SCRATCH_LATENCY)) scaled_transform (
        .clk(clk), .reset(reset),
        .start((transform_start_q && !(KV8 != 0 && transform_pack_q)) || (KV8 == 0 && attend_start_q)),
        .last_query(attend_command_q ? last_query_q : 3'd0), .stream_mode(word_attend), .kv_valid(KV8 == 0 && beat_valid),
        .kv_lanes((32*LANES)'(beat)), .kv_ready(ops_ready), .abort(cancel_q), .stalled(ops_stalled),
        .operation(attend_command_q ? 8'd16 : operation_q),
        .source(attend_command_q ? query_q : source_q),
        .destination(attend_command_q ? context_base_q : destination_q),
        .auxiliary(attend_command_q ? 16'd0 : auxiliary_q),
        .extra(attend_command_q ? 16'd0 : extra_q),
        .count(attend_command_q ? positions_q : count_q),
        .table_base(attend_command_q ? attend_table_q : table_base_q),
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
    input wire vector_enable,                      // comes a cycle after the others, from a register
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
    // Every source is registered before the choice between them, which leads across
    // the device to the banks. All of them wait equally long, so they stay exclusive.
    reg stream_we, word_we, dma_we;
    reg [15:0] stream_wa, word_wa, dma_wa;
    reg [3:0] stream_wm;
    reg [127:0] stream_wd;
    reg [31:0] word_wd, dma_wd;
    always @(posedge clk) begin
        stream_we <= !reset && stream_enable;
        stream_wa <= stream_address;
        stream_wm <= stream_mask;
        stream_wd <= stream_data;
        word_we <= !reset && word_enable;
        word_wa <= word_address;
        word_wd <= word_data;
        dma_we <= !reset && dma_enable;
        dma_wa <= dma_address;
        dma_wd <= dma_data;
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
        if (stream_we)
            for (s = 0; s < 4; s = s + 1)
                if (stream_wm[s]) begin
                    word = stream_wa + 16'(s);
                    bank_enable[word[BB-1:0]] = 1'b1;
                    bank_address[16*word[BB-1:0] +: 16] = word;
                    bank_data[32*word[BB-1:0] +: 32] = stream_wd[32*s +: 32];
                end
        if (word_we) begin
            bank_enable[word_wa[BB-1:0]] = 1'b1;
            bank_address[16*word_wa[BB-1:0] +: 16] = word_wa;
            bank_data[32*word_wa[BB-1:0] +: 32] = word_wd;
        end
        if (dma_we) begin
            bank_enable[dma_wa[BB-1:0]] = 1'b1;
            bank_address[16*dma_wa[BB-1:0] +: 16] = dma_wa;
            bank_data[32*dma_wa[BB-1:0] +: 32] = dma_wd;
        end
    end
endmodule

// The largest and the second largest word of one side's scores, eight a cycle in order (ADR-0027).
// Of equal words the one with the lower index comes first. lead is their difference, at most
// 2^31 - 1. Needs at least two words. `done` follows the last row by a fixed time.
module top_two (
    input wire clk, reset,
    input wire valid, last,                        // a row, and whether it is the last
    input wire [15:0] row,                         // index of its first word
    input wire [7:0] on,                           // words that count
    input wire [255:0] words,
    output reg done,
    output reg [15:0] best, second,
    output reg [31:0] lead
);
    localparam integer W = 1 + 32 + 16;            // valid, value, index
    // a comes before b in the vector.
    function automatic first_wins(input [W-1:0] a, b);
        first_wins = a[W-1] && (!b[W-1] || $signed(a[16 +: 32]) >= $signed(b[16 +: 32]));
    endfunction
    reg [6:0] flow, final_row;
    reg [W-1:0] word [0:7];
    // Pairs: compare in one cycle, choose in the next. Rounds of four pairs, two, one.
    reg [W-1:0] high4 [0:3], low4 [0:3], high4_q [0:3], low4_q [0:3];
    reg [W-1:0] high2 [0:1], low2 [0:1], high2_q [0:1], low2_q [0:1], high1, low1;
    reg [2:0] order2 [0:1], order1;
    reg [W-1:0] top, next;                         // of all rows so far
    integer i;
    wire wins = first_wins(top, high1), keeps = first_wins(next, high1), follows = first_wins(top, low1);
    wire [32:0] gap = 33'($signed(top[16 +: 32])) - 33'($signed(next[16 +: 32]));
    always @(posedge clk) begin
        flow <= reset ? '0 : {flow[5:0], valid};
        final_row <= {final_row[5:0], last};
        for (i = 0; i < 8; i = i + 1) word[i] <= {on[i], words[32*i +: 32], row + 16'(i)};
        for (i = 0; i < 4; i = i + 1) begin                                      // flow[0]
            high4[i] <= first_wins(word[2*i], word[2*i+1]) ? word[2*i] : word[2*i+1];
            low4[i] <= first_wins(word[2*i], word[2*i+1]) ? word[2*i+1] : word[2*i];
            high4_q[i] <= high4[i];                                              // flow[1]
            low4_q[i] <= low4[i];
        end
        for (i = 0; i < 2; i = i + 1) begin
            order2[i] <= {first_wins(high4[2*i], low4[2*i+1]), first_wins(low4[2*i], high4[2*i+1]), first_wins(high4[2*i], high4[2*i+1])};
            high2[i] <= order2[i][0] ? high4_q[2*i] : high4_q[2*i+1];            // flow[2]
            low2[i] <= order2[i][0] ? (order2[i][1] ? low4_q[2*i] : high4_q[2*i+1])
                                    : (order2[i][2] ? high4_q[2*i] : low4_q[2*i+1]);
            high2_q[i] <= high2[i];                                              // flow[3]
            low2_q[i] <= low2[i];
        end
        order1 <= {first_wins(high2[0], low2[1]), first_wins(low2[0], high2[1]), first_wins(high2[0], high2[1])};
        high1 <= order1[0] ? high2_q[0] : high2_q[1];                            // flow[4]
        low1 <= order1[0] ? (order1[1] ? low2_q[0] : high2_q[1]) : (order1[2] ? high2_q[0] : low2_q[1]);
        if (reset || done) begin
            top <= '0;
            next <= '0;
        end else if (flow[5]) begin
            top <= wins ? top : high1;
            next <= wins ? (keeps ? next : high1) : (follows ? top : low1);
        end
        done <= !reset && flow[6] && final_row[6];
        if (flow[6] && final_row[6]) begin         // held until the next vector is done
            best <= top[15:0];
            second <= next[15:0];
            lead <= gap[32:31] != 0 ? 32'h7fffffff : gap[31:0];
        end
    end
endmodule
