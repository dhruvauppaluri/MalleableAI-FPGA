`timescale 1ns/1ps

// Sequence state engine (ADR-0014, docs/v2/SEQUENCE_STATE_ENGINE_PLAN.md).
//
// Owns per-sequence state in external memory and moves it; it does no
// arithmetic. Compute engines see streams, never addresses.
//
//   cfg      per-layer descriptor registers (SEQ_CFG): key and value base
//            addresses, head stride, geometry, mode, window, capacity.
//   append   SEQ_APPEND: reads each KV head's new key and value words from
//            scratch (one-cycle read latency) and writes them to the head's
//            entry with single-beat wide AXI writes and byte strobes.
//   attend   SEQ_ATTEND: streams one KV head's keys for `positions` entries,
//            then its values, to the attention unit, ATT_LANES words per beat.
//
// Modes: FULL (entry p at slot p) and WINDOW (a ring of 2^ring_log2 slots,
// position p in slot p mod ring; attention streams the last
// min(count, window) positions, oldest first, as at most two contiguous
// segments). The window (the capacity field in WINDOW mode) may be smaller
// than the ring: a batched prefill appends every position of the batch before
// the first of them attends, so the ring must also hold the batch's newer
// positions without overwriting the oldest one still in a window.
//
// STATE (convolution taps, recurrent state): a fixed slot of `capacity` words
// per layer, kept as two copies at key_base and key_base + head_stride. One
// copy is committed. state_read streams the committed copy (ATT_LANES words
// per beat, on the same stream port as attention); state_write takes the
// updated slot from state_in into the other copy with wide strobed writes;
// state_commit makes that copy the committed one, state_rollback discards it.
// The arithmetic on the slot belongs to its compute engine.
//
// Q16 is the only storage format today (one 32-bit word per element). Every
// address is ADDR_BITS wide. Positions are POS_BITS wide.
module seq_state_engine #(
    parameter integer DATA_BYTES = 32,
    parameter integer ADDR_BITS = 34,
    parameter integer POS_BITS = 24,
    parameter integer LAYERS = 32,
    parameter integer TAIL_WORDS=1024,
    parameter integer TAIL_ULTRA=0,               // staged tail in UltraRAM
    parameter integer BLOCK_TOKENS=32, PID=7, SID=2,
    parameter integer MAX_HEAD_DIM = 8,
    parameter integer VLANES = 4,
    parameter integer ATT_LANES = 4,
    parameter integer OUTSTANDING = 4,
    // Read lanes (hbm_striped_reader): LANES ports, STRIPE_BYTES interleave,
    // MAX_BURST beats per burst (16 for AXI3 HBM ports).
    parameter integer LANES = 1,
    parameter integer STRIPE_BYTES = 4096,
    parameter integer MAX_BURST = 128,
    parameter integer LOCAL_ADDRESSING = 0,
    parameter integer OPEN_WRITES = 1,             // bursts an append may have without a response, at most 15 (ADR-0026)
    parameter integer CHAINED = 0,                 // attends of whole-beat entries read ahead, any number of heads (ADR-0025)
    // Appends: scratch words read at once (for entries aligned to as many), and
    // write bursts, which end at a multiple of WRITE_BURST_BYTES.
    parameter integer READ_WORDS = 1,
    parameter integer SCRATCH_LATENCY = 1,         // cycles from scratch_address to scratch_data
    parameter integer WRITE_BURST_BYTES = DATA_BYTES
) (
    input wire clk,
    input wire reset,

    // SEQ_CFG: register write in the dispatch cycle; legality is combinational.
    input wire cfg_write,
    input wire [7:0] cfg_layer,
    input wire [7:0] cfg_field,
    input wire [63:0] cfg_value,
    output wire cfg_legal,
    output wire cfg_settling,                     // a SEQ_CFG write is still being applied

    // Queries used by the top level to validate SEQ_APPEND / SEQ_ATTEND.
    input wire [127:0] page_command,
    input wire page_start,
    output wire page_legal,
    input wire [7:0] query_sequence,
    input wire [7:0] query_layer,
    input wire [7:0] query_head,
    input wire [POS_BITS-1:0] query_position,     // append position / attend count
    output wire append_legal,
    output wire attend_legal,
    output wire [POS_BITS-1:0] attend_positions,  // entries streamed for the count
    output wire [15:0] layer_kv_words,            // kv_heads * head_dim of the layer
    output wire [8:0] layer_head_dim,

    input wire prefetch_start, invalidate_start,
    input wire [31:0] invalidate_address,
    input wire [15:0] invalidate_words,
    output wire prefetch_legal,
    input wire append_start,
    input wire [15:0] append_key_source,
    input wire [15:0] append_value_source,
    input wire attend_start,
    input wire [3:0] attend_more,                 // heads after query_head in the same attend
    // STATE slots.
    output wire [POS_BITS-1:0] state_words,
    output wire state_legal,                      // query_layer is a usable STATE layer
    input wire state_read_start,
    input wire state_write_start,
    input wire state_commit,
    input wire state_rollback,
    input wire state_in_valid,
    input wire [32*VLANES-1:0] state_in_data,
    output wire state_in_ready,
    output reg busy,
    output reg done,
    output reg error,

    // Scratch read (one cycle of latency) for appends.
    output reg [16*READ_WORDS-1:0] scratch_address,
    input wire [32*READ_WORDS-1:0] scratch_data,

    // Attention stream.
    output wire att_valid,
    output wire [32*VLANES-1:0] att_data,
    input wire att_ready,

    // Wide AXI read lanes (lane-major buses) and one write master (global addresses).
    output wire [LANES*ADDR_BITS-1:0] m_axi_araddr,
    output wire [LANES*8-1:0] m_axi_arlen,
    output wire [LANES*3-1:0] m_axi_arsize,
    output wire [LANES*2-1:0] m_axi_arburst,
    output wire [LANES-1:0] m_axi_arvalid,
    input wire [LANES-1:0] m_axi_arready,
    input wire [LANES*8*DATA_BYTES-1:0] m_axi_rdata,
    input wire [LANES*2-1:0] m_axi_rresp,
    input wire [LANES-1:0] m_axi_rlast,
    input wire [LANES-1:0] m_axi_rvalid,
    output wire [LANES-1:0] m_axi_rready,
    output reg [ADDR_BITS-1:0] m_axi_awaddr,
    output wire [7:0] m_axi_awlen,
    output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,
    output reg m_axi_awvalid,
    input wire m_axi_awready,
    output reg [8*DATA_BYTES-1:0] m_axi_wdata,
    output reg [DATA_BYTES-1:0] m_axi_wstrb,
    output wire m_axi_wlast,
    output reg m_axi_wvalid,
    input wire m_axi_wready,
    input wire [1:0] m_axi_bresp,
    input wire m_axi_bvalid,
    output wire m_axi_bready
);
    localparam integer BW = DATA_BYTES / 4;                 // words per beat
    localparam integer SIZE = $clog2(DATA_BYTES);
    localparam integer WORD_SEL = $clog2(BW);
    localparam [1:0] FULL = 2'd0, WINDOW = 2'd1, STATE = 2'd2;
    localparam [7:0] F_KEY_BASE = 0, F_VALUE_BASE = 1, F_HEAD_STRIDE = 2, F_GEOMETRY = 3,
                     F_CAPACITY = 4;

    initial begin
        if (TAIL_WORDS<1 || BLOCK_TOKENS<2 || (BLOCK_TOKENS & (BLOCK_TOKENS-1))!=0 ||
            SID<1 || SID>7 || PID<1 || PID>15 || PID+$clog2(BLOCK_TOKENS)>=POS_BITS)
            $fatal(1,"invalid sequence block table geometry");
        if (BW < 2 || (DATA_BYTES & (DATA_BYTES - 1)) != 0)
            $fatal(1, "DATA_BYTES must be a power of two of at least 8");
        if (ATT_LANES > BW || ATT_LANES > VLANES || MAX_HEAD_DIM % ATT_LANES != 0)
            $fatal(1, "ATT_LANES must divide the head and fit a beat and the vector lanes");
    end

    // ----- Per-layer descriptors -----
    reg [ADDR_BITS-1:0] key_base [0:LAYERS-1];
    reg [ADDR_BITS-1:0] value_base [0:LAYERS-1];
    reg [ADDR_BITS-1:0] head_stride [0:LAYERS-1];
    reg [7:0] kv_heads [0:LAYERS-1];
    reg [8:0] head_dim [0:LAYERS-1];
    reg [1:0] mode [0:LAYERS-1];
    reg [4:0] window_log2 [0:LAYERS-1];
    reg [POS_BITS-1:0] capacity [0:LAYERS-1];
    localparam integer OFFSET=$clog2(BLOCK_TOKENS);
    wire tables_live, table_done, opened;
    wire [PID:0] reserved, extent;
    reg [LAYERS-1:0] have_value;
    reg [LAYERS-1:0] configured, have_base, have_stride, have_capacity;
    reg [LAYERS-1:0] state_copy;                  // committed STATE copy (0 or 1)
    reg [LAYERS-1:0] state_dirty;                 // the other copy holds an uncommitted update

    // Geometry word: [7:0] kv heads, {[18], [15:8]} head dim, [17:16] mode,
    // [23:20] format (0 = Q16), [28:24] log2 ring slots (WINDOW mode).
    wire [7:0] g_heads = cfg_value[7:0];
    wire [8:0] g_dim = {cfg_value[18], cfg_value[15:8]};
    wire [1:0] g_mode = cfg_value[17:16];
    wire [3:0] g_format = cfg_value[23:20];
    wire [4:0] g_window = cfg_value[28:24];
    wire geometry_legal = g_heads != 0 && g_dim != 0 && g_dim <= MAX_HEAD_DIM &&
                          g_dim % ATT_LANES == 0 && g_format == 0 &&
                          (g_mode == FULL || g_mode == STATE || (g_mode == WINDOW && g_window < POS_BITS)) &&
                          cfg_value[63:29] == 0 && cfg_value[19] == 0 &&
                          g_dim <= 256;
    wire layer_ok = cfg_layer < LAYERS;
    wire [$clog2(LAYERS)-1:0] cfg_index = cfg_layer[$clog2(LAYERS)-1:0];
    assign cfg_legal = !tables_live && layer_ok && (
        (cfg_field == F_KEY_BASE || cfg_field == F_VALUE_BASE || cfg_field == F_HEAD_STRIDE) ?
            (cfg_value >> ADDR_BITS) == 0 && cfg_value[1:0] == 2'b00 :
        cfg_field == F_GEOMETRY ? geometry_legal :
        cfg_field == F_CAPACITY ? cfg_value != 0 && (cfg_value >> POS_BITS) == 0 : 1'b0);

    // ----- Legality queries -----
    wire q_layer_ok = query_layer < LAYERS && configured[query_layer[$clog2(LAYERS)-1:0]];
    wire [$clog2(LAYERS)-1:0] ql = query_layer[$clog2(LAYERS)-1:0];
    wire q_window = mode[ql] == WINDOW;
    wire q_state = mode[ql] == STATE;
    // Legality reads a registered copy of everything the query selects (l_*), so
    // the table lookups and the checks each have a cycle. Legality is therefore
    // valid from the second cycle an unpaged query is held still, and from the
    // third for a paged one (span_fits); the top waits that long (seq_settled).
    reg l_layer_ok, l_window, l_state, l_base, l_value, l_stride, l_have_capacity, l_fits, l_low, l_opened;
    reg l_live, l_owns_tail, l_tail_free, l_borrowed, l_frozen, l_parent_busy, l_closing_dirty;
    reg [POS_BITS-1:0] l_capacity, l_published, l_borrowed_count;
    // Copy destination, and the answers that need no other registered value.
    reg [POS_BITS-1:0] l_local_end;               // min(query position, l_published)
    reg [POS_BITS-1:0] l_first;                   // first position of an attend
    reg [ADDR_BITS-1:0] l_slot_address;           // committed copy of a STATE slot
    reg l_state_copy;
    reg l_full, l_dst_live, l_dst_empty, l_dst_draft, l_snapshot_ok, l_table_legal;
    reg [PID:0] l_dst_length, l_dst_extent;
    reg l_copy_fits;                              // one cycle after the rest, for SEQ_COPY only
    reg [POS_BITS:0] l_ring;
    reg [ADDR_BITS-1:0] l_head_stride, l_key_base, l_value_base;
    reg [8:0] l_dim;
    reg [7:0] l_heads;
    reg [3:0] l_pending;
    reg [PID:0] l_reserved, l_extent;
    assign state_words = l_capacity;
    wire [ADDR_BITS+1:0] slot_end = {2'b0,l_key_base} + {2'b0,l_head_stride} +
                                    ({{(ADDR_BITS+2-POS_BITS){1'b0}},l_capacity} << 2);
    assign state_legal = l_layer_ok && l_state && l_base && l_stride &&
        l_have_capacity && slot_end <= {2'b01,{ADDR_BITS{1'b0}}} &&
        l_capacity % ATT_LANES == 0 &&
        l_key_base[SIZE-1:0] == 0 && l_head_stride[SIZE-1:0] == 0 &&
        {{(ADDR_BITS-POS_BITS){1'b0}}, l_capacity} * 4 <= l_head_stride;
    // WINDOW: capacity is the window (at most the ring); FULL: the slot count.
    wire [POS_BITS:0] ring_size = {{POS_BITS{1'b0}}, 1'b1} << window_log2[ql];
    assign attend_positions = q_window && query_position > capacity[ql] ? capacity[ql] : query_position;
    wire [POS_BITS-1:0] l_positions = l_window && query_position > l_capacity ? l_capacity : query_position;
    // Only published appends can be read. Length is per sequence and layer,
    // so the next layer may trail a batched prefill. Sequence zero is
    // unavailable while the pool is live to prevent contiguous aliases.
    wire [SID-1:0] query_id=SID'(query_sequence-1'b1);
    reg [POS_BITS-1:0] lengths [0:(1<<SID)*LAYERS-1];
    wire [POS_BITS-1:0] published=lengths[query_id*LAYERS+32'(ql)];
    wire [POS_BITS:0] mapped_slots=(POS_BITS+1)'(l_reserved)<<OFFSET;
    wire [POS_BITS:0] q_required=l_window ? l_ring : {1'b0,l_capacity};
    wire [63:0] physical_bytes=64'(l_extent)*BLOCK_TOKENS*l_dim*4;
    // Key and value regions of a layer: base + head_stride * kv_heads. They
    // depend only on that layer's descriptors, so the bounds are evaluated in
    // the two cycles after each SEQ_CFG write (ends, then compares) and kept per layer,
    // which keeps the multiply out of the dispatch-cycle legality checks.
    // The top holds command_ready low meanwhile (cfg_settling).
    reg derive_pending;
    reg [$clog2(LAYERS)-1:0] derive_layer;
    reg [LAYERS-1:0] region_fits;   // both regions end within the address space and do not overlap
    reg [LAYERS-1:0] region_low;    // both regions end at or below 16 GiB (migration)
    reg derive_compare;
    reg [$clog2(LAYERS)-1:0] compare_layer;
    reg [63:0] key_end_q, value_end_q;
    reg [ADDR_BITS-1:0] key_base_q, value_base_q;
    // Region size and bases, then the ends, then the compares.
    reg derive_sum;
    reg [$clog2(LAYERS)-1:0] sum_layer;
    reg [63:0] region_bytes;
    reg [ADDR_BITS-1:0] sum_key_base, sum_value_base;
    always @(posedge clk) begin
        if (reset) begin
            derive_pending <= 0;
            derive_layer <= 0;
        end else begin
            derive_pending <= cfg_write && cfg_legal;
            if (cfg_write && cfg_legal) derive_layer <= cfg_index;
        end
        derive_sum <= !reset && derive_pending;
        sum_layer <= derive_layer;
        region_bytes <= 64'(head_stride[derive_layer])*kv_heads[derive_layer];
        sum_key_base <= key_base[derive_layer];
        sum_value_base <= value_base[derive_layer];
        derive_compare <= !reset && derive_sum;
        compare_layer <= sum_layer;
        key_end_q <= 64'(sum_key_base)+region_bytes;
        value_end_q <= 64'(sum_value_base)+region_bytes;
        key_base_q <= sum_key_base;
        value_base_q <= sum_value_base;
        if (derive_compare) begin
            region_fits[compare_layer] <= key_end_q<=(64'd1<<ADDR_BITS) && value_end_q<=(64'd1<<ADDR_BITS) &&
                (key_end_q<=64'(value_base_q) || value_end_q<=64'(key_base_q));
            region_low[compare_layer] <= key_end_q<=(64'd16<<30) && value_end_q<=(64'd16<<30);
        end
    end
    assign cfg_settling = derive_pending || derive_sum || derive_compare;
    // Reservation of the queried sequence against the head stride. Registered:
    // legality of a paged query (sequence != 0) is valid from the third cycle
    // the query is held still, and the top waits that long before sampling it.
    reg span_fits;
    always @(posedge clk) span_fits <= physical_bytes<=64'(l_head_stride);
    wire pool_ok=l_opened && l_base && l_value && l_stride &&
        l_have_capacity && q_required<=mapped_slots && span_fits &&
        l_fits;
    // One speculative workspace per layer. Other sequences retain independent
    // committed histories. No tentative write touches a live ring entry.
    reg [3:0] pending [0:LAYERS-1];
    reg [SID-1:0] draft_owner [0:LAYERS-1];
    wire owns_tail=pending[ql]!=0 && draft_owner[ql]==query_id;
    wire [POS_BITS-1:0] l_visible=l_published+(l_owns_tail ? POS_BITS'(l_pending) : 0);
    wire speculative=page_command[88];
    // A borrowed span is addressed by absolute position. A child writing
    // the rest of a partial block never touches its parent's reservation.
    localparam integer HISTORIES=(1<<SID)*LAYERS;
    reg [POS_BITS-1:0] borrowed [0:HISTORIES-1];
    reg [SID-1:0] parent_id [0:HISTORIES-1];
    wire migrating_op=page_command[7:0]==29 || page_command[7:0]==30;
    wire restore_op=page_command[7:0]==30;
    wire [POS_BITS-1:0] image_length=POS_BITS'(page_command[55:32]);
    wire [POS_BITS-1:0] image_start=q_window && {1'b0,image_length}>ring_size ?
        image_length-ring_size[POS_BITS-1:0] : 0;
    wire [63:0] image_base=64'(page_command[92:56]);
    wire [63:0] image_bytes=64'(image_length-image_start)*kv_heads[ql]*head_dim[ql]*8;
    wire migration_ok=ADDR_BITS>=37 && l_layer_ok && !l_state && pool_ok && !l_owns_tail &&
        page_command[127:93]==0 && image_length!=0 && 24'(image_length)==page_command[55:32] &&
        image_base>=(64'd16<<30) && image_base+image_bytes<=(64'd80<<30) &&
        l_low &&
        image_base[SIZE-1:0]==0 && l_dim%BW==0 &&
        l_key_base[SIZE-1:0]==0 && l_value_base[SIZE-1:0]==0 && l_head_stride[SIZE-1:0]==0 &&
        (l_window ? {1'b0,l_capacity}<=l_ring : image_length<=l_capacity) &&
        (restore_op ? l_published==0 : l_published==image_length);
    wire copy_op=page_command[7:0]==28;
    wire [SID-1:0] destination=SID'(page_command[39:32]-1'b1);
    wire [POS_BITS-1:0] copy_count=POS_BITS'(page_command[63:40]);
    wire destination_live;
    wire [PID:0] destination_length, destination_extent;
    wire [31:0] src_row=query_id*LAYERS+32'(ql);
    wire [31:0] dst_row=destination*LAYERS+32'(ql);
    wire snapshot=copy_op && page_command[31:24]==0;
    wire [$clog2(LAYERS)-1:0] target_layer=page_command[32 +: $clog2(LAYERS)];
    // The target's table entries are registered first, so a snapshot copy is legal
    // one evaluation cycle after the other page commands.
    reg [ADDR_BITS-1:0] t_key_base, t_stride;
    reg [POS_BITS-1:0] t_capacity;
    reg t_usable;
    always @(posedge clk) begin
        t_key_base <= key_base[target_layer];
        t_stride <= head_stride[target_layer];
        t_capacity <= capacity[target_layer];
        t_usable <= page_command[127:40]==0 && 32'(page_command[39:32])<LAYERS && target_layer!=ql &&
            configured[target_layer] && mode[target_layer]==STATE && have_base[target_layer] &&
            have_stride[target_layer] && have_capacity[target_layer] && !state_dirty[target_layer];
    end
    wire [ADDR_BITS+1:0] target_end={2'b0,t_key_base}+{2'b0,t_stride}+((ADDR_BITS+2)'(t_capacity)<<2);
    wire snapshot_ok=state_legal && t_usable &&
        t_capacity==l_capacity && target_end<={2'b01,{ADDR_BITS{1'b0}}} &&
        t_key_base[SIZE-1:0]==0 && t_stride[SIZE-1:0]==0 &&
        ADDR_BITS'(l_capacity)*4<=t_stride &&
        (slot_end<={2'b0,t_key_base} || target_end<={2'b0,l_key_base});
    wire copy_ok=l_layer_ok && !l_state && pool_ok && l_dst_live &&
        destination!=query_id && page_command[127:64]==0 && copy_count!=0 &&
        (l_window ? copy_count==l_published : copy_count<=l_published) &&
        q_required<=((POS_BITS+1)'(l_dst_length)<<OFFSET) &&
        l_copy_fits &&
        !l_borrowed && l_dst_empty && !l_owns_tail &&
        !(!l_tail_free && l_dst_draft);
    integer h;
    reg parent_busy, frozen;
    always @* begin
        parent_busy=0;
        frozen=0;
        for (h=0;h<HISTORIES;h=h+1) begin
            if (borrowed[h]!=0 && parent_id[h]==SID'(page_command[23:16]-1'b1))
                parent_busy=1;
            if (borrowed[h]!=0 && parent_id[h]==query_id && h%LAYERS==32'(ql))
                frozen=1;
        end
    end
    wire can_append=query_sequence==0 ? !l_live && !speculative :
        pool_ok && !(l_window && l_frozen) && query_position==l_visible && !(&l_visible) &&
        (speculative ? (l_tail_free || l_owns_tail) && l_pending<8 &&
                       32'(l_heads)*32'(l_dim)<=TAIL_WORDS : !l_owns_tail);
    wire tail_op=page_command[7:0]==22 || page_command[7:0]==23;
    wire table_legal;
    integer check_layer;
    reg closing_dirty;
    always @* begin
        closing_dirty=0;
        for (check_layer=0;check_layer<LAYERS;check_layer=check_layer+1)
            if (pending[check_layer]!=0 && draft_owner[check_layer]==SID'(page_command[23:16]-1'b1))
                closing_dirty=1;
    end
    // The registered query (l_*, declared with the legality queries above).
    always @(posedge clk) begin
        l_layer_ok <= q_layer_ok;
        l_window <= q_window;
        l_state <= q_state;
        l_base <= have_base[ql];
        l_value <= have_value[ql];
        l_stride <= have_stride[ql];
        l_have_capacity <= have_capacity[ql];
        l_fits <= region_fits[ql];
        l_low <= region_low[ql];
        l_opened <= opened;
        l_live <= tables_live;
        l_owns_tail <= owns_tail;
        l_tail_free <= pending[ql]==0;
        l_borrowed <= borrowed[src_row]!=0;
        l_borrowed_count <= borrowed[src_row];
        l_full <= mode[ql]==FULL;
        l_state_copy <= state_copy[ql];
        l_slot_address <= l_key_base + (l_state_copy ? l_head_stride : {ADDR_BITS{1'b0}});
        l_first <= query_position - l_positions;
        l_local_end <= query_position<l_published ? query_position : l_published;
        l_dst_live <= destination_live;
        l_dst_length <= destination_length;
        l_dst_extent <= destination_extent;
        l_copy_fits <= 64'(l_dst_extent)*BLOCK_TOKENS*l_dim*4<=64'(l_head_stride);
        l_dst_empty <= lengths[dst_row]==0;
        l_dst_draft <= draft_owner[ql]==destination;
        l_snapshot_ok <= snapshot_ok;
        l_table_legal <= table_legal;
        l_frozen <= frozen;
        l_parent_busy <= parent_busy;
        l_closing_dirty <= closing_dirty;
        l_capacity <= capacity[ql];
        l_published <= published;
        l_ring <= ring_size;
        l_head_stride <= head_stride[ql];
        l_key_base <= key_base[ql];
        l_value_base <= value_base[ql];
        l_dim <= head_dim[ql];
        l_heads <= kv_heads[ql];
        l_pending <= pending[ql];
        l_reserved <= reserved;
        l_extent <= extent;
    end
    assign page_legal=migrating_op ? migration_ok : snapshot ? l_snapshot_ok : copy_op ? copy_ok : tail_op ? l_layer_ok && !l_state && pool_ok && l_owns_tail &&
        page_command[127:32]==0 : l_table_legal && !(page_command[7:0]==27 && (l_closing_dirty || l_parent_busy));
    wire can_read=query_sequence==0 ? !l_live : pool_ok && query_position<=l_visible &&
        (!l_window || query_position-l_positions>=l_published || {1'b0,l_published} - {1'b0,query_position-l_positions} <= l_ring);
    assign append_legal = can_append && l_layer_ok && !l_state && (l_window ? {1'b0, l_capacity} <= l_ring :
                                                    query_position < l_capacity);
    reg l_whole;                                  // every entry is whole beats
    always @(posedge clk) l_whole <= CHAINED != 0 && head_dim[ql][WORD_SEL-1:0] == 0 &&
        {key_base[ql][SIZE-1:0], value_base[ql][SIZE-1:0], head_stride[ql][SIZE-1:0]} == 0 && (query_position >> 13) == 0;
    assign attend_legal = can_read && l_layer_ok && !l_state && 9'(query_head) + 9'(attend_more) < 9'(l_heads) && query_position != 0 &&
                          (attend_more == 0 || (l_whole && query_sequence == 0)) &&
                          (l_window ? {1'b0, l_capacity} <= l_ring : query_position <= l_capacity);
    assign layer_kv_words = q_layer_ok ? {8'd0, kv_heads[ql]} * {7'd0, head_dim[ql]} : 16'd0;
    assign layer_head_dim = q_layer_ok ? head_dim[ql] : 9'd0;

    // Slot of a position under the layer's mode.
    function automatic [POS_BITS-1:0] slot_of;
        input [POS_BITS-1:0] position;
        input [1:0] layer_mode;
        input [4:0] log2_window;
        begin
            slot_of = layer_mode == WINDOW ?
                position & ((({{(POS_BITS-1){1'b0}}, 1'b1}) << log2_window) - 1'b1) : position;
        end
    endfunction

    // ----- Command state -----
    localparam [4:0] IDLE = 0, A_READ = 1, A_BEAT = 2, T_READ=3, A_W = 4, A_B = 5,
                     S_ISSUE = 6, S_RUN = 7, S_DRAIN = 8, W_COLLECT = 9, W_BEAT = 10, W_W = 11, W_B = 12, P_ISSUE = 13, P_READ = 14, TABLE_WAIT=15, COPY_ISSUE=16, COPY_READ=17, MOVE_ENTRY=18, A_ADDR=19, A_NEXT=20;
    reg [4:0] state;
    reg copying, migrating, restoring;
    reg staging, publishing;              // append to, or commit from, the draft tail
    reg filled, filling;                  // attend: segment table state (see below)
    reg [ADDR_BITS-1:0] image_cursor;
    reg [POS_BITS-1:0] image_limit;
    reg [ADDR_BITS-1:0] copy_address;
    reg [$clog2(LAYERS)-1:0] layer;
    reg [7:0] head;
    reg value_pass;                       // append: K then V for each head; attend: K then V
    reg [POS_BITS-1:0] position;          // append position / attend count
    reg [15:0] key_source, value_source;

    // Descriptors of the running append, attend or migration. Those commands load
    // `layer` from ql when they leave IDLE, so the copies taken in IDLE equal the
    // table entries for the whole command (checked in simulation below).
    reg [ADDR_BITS-1:0] active_key_base, active_value_base, active_stride;
    reg [8:0] active_dim;
    reg [1:0] active_mode;
    reg [4:0] active_window;
    reg [POS_BITS-1:0] active_capacity;
    always @(posedge clk)
        if (state==IDLE) begin
            active_key_base <= key_base[ql];
            active_value_base <= value_base[ql];
            active_stride <= head_stride[ql];
            active_dim <= head_dim[ql];
            active_mode <= mode[ql];
            active_window <= window_log2[ql];
            active_capacity <= capacity[ql];
        end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && (state==A_READ || state==MOVE_ENTRY || state==T_READ || (state==S_ISSUE && !filled)) &&
            (active_key_base !== key_base[layer] || active_value_base !== value_base[layer] ||
             active_stride !== head_stride[layer] || active_dim !== head_dim[layer] ||
             active_mode !== mode[layer] || active_window !== window_log2[layer] ||
             active_capacity !== capacity[layer]))
            $fatal(1, "registered descriptors differ from layer %0d", layer);
`endif
    wire [ADDR_BITS-1:0] entry_bytes = {{(ADDR_BITS-9){1'b0}}, active_dim} << 2;

    // ----- Append: read one head's words, then write the beats they touch -----
    // Words are stored where the bus needs them: line r, lane j holds the word
    // for lane j of the entry's r-th beat. Writing a beat then selects one of
    // LINES lines instead of routing every word to every lane.
    localparam integer LINES = (MAX_HEAD_DIM + 2*BW - 2) / BW;
    localparam integer LINE_BITS = $clog2(LINES);
    reg [31:0] line_word [0:LINES*BW-1];
    reg [LINES*BW-1:0] line_valid;
    reg [WORD_SEL-1:0] entry_offset;      // word offset of the entry in its first beat
    reg [LINE_BITS-1:0] beat_line;
    reg [8:0] read_issue, read_capture;
    reg capture_pending;
    reg [ADDR_BITS-1:0] beat_address, last_beat_address;
    // The next entry's words are read while the last burst's response is due.
    // Its address stays on the bus until then: the lane fabric routes B by it.
    reg [3:0] responses_due;                      // bursts not yet answered
    wire response_due = responses_due != 0;
    reg write_failed;
    localparam integer BURST_BEATS = WRITE_BURST_BYTES / DATA_BYTES;
    localparam integer BURST_BITS = BURST_BEATS > 1 ? $clog2(BURST_BEATS) : 1;
    wire [BURST_BITS-1:0] beats_after = BURST_BEATS > 1 ?
        (beat_address[ADDR_BITS-1:SIZE+BURST_BITS] == last_beat_address[ADDR_BITS-1:SIZE+BURST_BITS] ?
         last_beat_address[SIZE +: BURST_BITS] : {BURST_BITS{1'b1}}) - beat_address[SIZE +: BURST_BITS] : 1'b0;
    // Every entry of an aligned layer starts at a multiple of READ_WORDS words.
    localparam integer RW_BITS = READ_WORDS > 1 ? $clog2(READ_WORDS) : 1;
    wire read_wide = READ_WORDS > 1 && !staging && !publishing &&
        (active_key_base[2 +: RW_BITS] | active_value_base[2 +: RW_BITS] | active_stride[2 +: RW_BITS] |
         active_dim[RW_BITS-1:0]) == 0;
    wire [8:0] read_step = read_wide ? 9'(READ_WORDS) : 9'd1;
    reg paged;
    reg [SID-1:0] owner;
    reg [POS_BITS-1:0] page_cursor;
    wire [POS_BITS-1:0] logical_slot=slot_of(state==S_ISSUE || state==S_RUN ? page_cursor : position,
                                            active_mode, active_window);
    wire [PID-1:0] physical_id;
    wire [31:0] active_row=owner*LAYERS+32'(layer);
    // A running command publishes its history length through this port, one cycle
    // after it sets length_we. Its completion and the next query come later.
    reg length_we, copy_we;
    reg [31:0] copy_row;
    reg [POS_BITS-1:0] copy_length;
    reg [SID-1:0] copy_parent;
    // Page commands 26 and 27 clear a history's lengths or borrowed span one cycle
    // after they start, so the clear enables come from registers, not from the command.
    reg clear_lengths, clear_borrowed;
    reg [SID-1:0] clear_sid;
    reg [31:0] length_row;
    reg [POS_BITS-1:0] length_value;
    always @(posedge clk) length_row<=active_row;
    // The borrowed span and parent of the running history. owner and layer are
    // loaded from query_id and ql when a paged command leaves IDLE, and borrowed
    // and parent_id are written only in IDLE, so copies captured from src_row
    // in IDLE equal borrowed[active_row] and parent_id[active_row] for the whole
    // command. This keeps the history-table read out of the block-table lookup.
    reg [POS_BITS-1:0] active_borrowed;
    reg [SID-1:0] active_parent;
    always @(posedge clk)
        if (state==IDLE) begin
            active_borrowed <= borrowed[src_row];
            active_parent <= parent_id[src_row];
        end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && paged && (state==MOVE_ENTRY || state==S_ISSUE || state==S_RUN) &&
            (active_borrowed !== borrowed[active_row] || active_parent !== parent_id[active_row]))
            $fatal(1, "registered borrowed span %0d/%0d differs from history row %0d (%0d/%0d)",
                   active_borrowed, active_parent, active_row, borrowed[active_row], parent_id[active_row]);
`endif
    wire shared_run=(state==MOVE_ENTRY && position<active_borrowed) || (state==S_ISSUE || state==S_RUN) && page_cursor<active_borrowed;
    wire [SID-1:0] hint_owner=borrowed[src_row]!=0 ? parent_id[src_row] : query_id;
    reg [SID-1:0] hint_owner_q;
    wire [PID-1:0] hint_block;
    seq_block_table #(.SID(SID),.PID(PID)) blocks(
        .clk(clk),.reset(reset),.start(page_start && !tail_op && !copy_op && !migrating_op),.command(page_command),
        .legal(table_legal),.active(tables_live),.done(table_done),
        .query_sequence(query_sequence),.opened(opened),.reserved(reserved),.extent(extent),
        .destination_live(destination_live),.destination_length(destination_length),
        .destination_extent(destination_extent),
        .lookup(shared_run ? active_parent : owner),
        .logical_block(logical_slot[OFFSET +: PID]),.physical_block(physical_id),
        .first_lookup(hint_owner_q),.first_block(hint_block));
    wire [POS_BITS-1:0] physical_slot=POS_BITS'({physical_id,logical_slot[OFFSET-1:0]});
    wire [ADDR_BITS-1:0] append_base = value_pass ? active_value_base : active_key_base;
    // Entry address in stages: the head's region and the slot, the entry, then
    // its last byte. region_q is also the base of a paged attend segment, and
    // key_region / value_region those of a contiguous one. address_age counts the
    // cycles an append or a migration has held the inputs still. head_offset is
    // one stage behind head, which every user allows for.
    reg [ADDR_BITS-1:0] region_q, key_region, value_region, append_address, append_last;
    reg [POS_BITS-1:0] slot_q;
    reg [2:0] address_age;
    wire address_ready = address_age == 3'd4;
    reg [ADDR_BITS-1:0] head_offset;
    always @(posedge clk) head_offset <= head * active_stride;
    wire [POS_BITS-1:0] entry_slot = paged ? physical_slot : logical_slot;
    always @(posedge clk) begin
        region_q <= append_base + head_offset;
        key_region <= active_key_base + head_offset;
        value_region <= active_value_base + head_offset;
        slot_q <= entry_slot;
        append_address <= region_q + ADDR_BITS'(slot_q) * entry_bytes;
        append_last <= append_address + entry_bytes - 1'b1;
        address_age <= reset || !(state == A_READ || state == A_ADDR || state == MOVE_ENTRY) ? 3'd0 :
                       address_ready ? 3'd4 : address_age + 1'b1;
    end
    // The word offset is needed two cycles into A_READ, before append_address. It
    // needs only the low bits of each term (bases and strides are word aligned).
    wire [WORD_SEL-1:0] offset_now = append_base[SIZE-1:2] +
        WORD_SEL'(head) * active_stride[SIZE-1:2] + WORD_SEL'(entry_slot) * WORD_SEL'(active_dim);
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && address_ready && state == A_READ && !staging && entry_offset !== append_address[SIZE-1:2])
            $fatal(1, "entry offset %0d differs from address %h", entry_offset, append_address);
    always @(posedge clk)
        if (!reset && address_ready && !staging && append_address !== append_base + ADDR_BITS'(head * active_stride) +
            ADDR_BITS'(paged ? physical_slot : logical_slot) * entry_bytes)
            $fatal(1, "registered entry address %h is stale", append_address);
    always @(posedge clk)
        if (!reset && state == S_ISSUE && filling &&
            (paged ? region_q !== append_base + ADDR_BITS'(head * active_stride) :
                     key_region !== active_key_base + ADDR_BITS'(head * active_stride) ||
                     value_region !== active_value_base + ADDR_BITS'(head * active_stride)))
            $fatal(1, "segment filled from a stale region");
`endif
    wire [15:0] append_word_source = (value_pass ? value_source : key_source) +
                                     {8'd0, head} * {7'd0, active_dim};
    // Two stages, moving together: the source and index, then the address.
    reg [15:0] source_q;
    reg [8:0] issue_q;
    integer rw;
    always @(posedge clk) begin
        source_q <= append_word_source;
        issue_q <= read_issue;
        for (rw = 0; rw < READ_WORDS; rw = rw + 1)
            scratch_address[16*rw +: 16] <= source_q + {7'd0, issue_q} + 16'(rw);
    end

    reg [BURST_BITS-1:0] burst_length, burst_after;    // beats after the first; after the one on the bus
    assign m_axi_awlen = 8'(burst_length);
    assign m_axi_awsize = SIZE[2:0];
    assign m_axi_awburst = 2'b01;
    assign m_axi_wlast = burst_after == 0;
    assign m_axi_bready = response_due || state == W_B;
    wire burst_sent = state == A_W && burst_after == 0 && (!m_axi_awvalid || m_axi_awready) && (!m_axi_wvalid || m_axi_wready);

    // Beat data and strobes for the beat at beat_address.
    reg [8*DATA_BYTES-1:0] beat_data;
    reg [DATA_BYTES-1:0] beat_strobe;
    integer wi;
    always @* begin
        beat_data = 0;
        beat_strobe = 0;
        for (wi = 0; wi < BW; wi = wi + 1)
            if (line_valid[32'(beat_line)*BW + wi]) begin
                beat_data[32*wi +: 32] = line_word[32'(beat_line)*BW + wi];
                beat_strobe[4*wi +: 4] = 4'hf;
            end
    end
    // ----- Attend: up to four contiguous segments (K window parts, V parts) -----
    reg [1:0] segment;
    // The segment table takes three cycles per fill: the terms (*_q), then counts
    // and slots (`fill_settled`), then the products (`filling`).
    reg fill_settled, past_committed_q;
    reg [POS_BITS-1:0] run_left_q, memory_left_q, page_slot_q, part_one_q, part_two_q, first_slot_q;
    reg [POS_BITS-1:0] fill_count, fill_rest, fill_slot;
    reg [ADDR_BITS-1:0] seg_address [0:3];
    reg [31:0] seg_words [0:3];
    // Chained attends: the entries are whole beats, so all segments of all heads are one stream for
    // the gearbox, and each request goes out as soon as the reader has planned the one before.
    // Fewer than 8,192 entries a head keep the length to one small product.
    reg whole, chain_started;
    reg [3:0] heads_left;
    reg [POS_BITS+16:0] chain_entries;
    reg [31:0] chain_words;                       // settled before the first request
    wire chained = CHAINED != 0 && whole && !paged;
    always @(posedge clk) if (state == IDLE) whole <= CHAINED != 0 && head_dim[ql][WORD_SEL-1:0] == 0 &&
        {key_base[ql][SIZE-1:0], value_base[ql][SIZE-1:0], head_stride[ql][SIZE-1:0]} == 0 && (query_position >> 13) == 0;
    // The attended span, taken from the settled query with the start.
    reg [POS_BITS-1:0] att_count, att_first;
`ifndef SYNTHESIS
    reg attending;
    wire [POS_BITS-1:0] span_check = active_mode == WINDOW && position > active_capacity ?
        active_capacity : position;
    always @(posedge clk) begin
        attending <= !reset && (state == IDLE ? attend_start : attending);
        if (!reset && attending && state == S_ISSUE && !filled &&
            (att_count !== span_check || att_first !== position - span_check))
            $fatal(1, "attended span %0d from %0d differs from position %0d", att_count, att_first, position);
    end
`endif
    wire [POS_BITS-1:0] att_first_slot = slot_of(att_first, active_mode, active_window);
    wire [POS_BITS-1:0] att_window = {{(POS_BITS-1){1'b0}}, 1'b1} << active_window;
    wire wraps = active_mode == WINDOW && att_first_slot + att_count > att_window;
    wire [POS_BITS-1:0] part_one = wraps ? att_window - att_first_slot : att_count;
    wire [POS_BITS-1:0] part_two = att_count - part_one;
    // Split a request at every page boundary and ring wrap. The gearbox
    // preserves partial beats across segments. All keys precede all values.
    wire [POS_BITS-1:0] page_left=POS_BITS'(BLOCK_TOKENS)-POS_BITS'(logical_slot[OFFSET-1:0]);
    wire [POS_BITS-1:0] run_left=active_mode==WINDOW && att_window-logical_slot<page_left ?
                                  att_window-logical_slot : page_left;
    reg [POS_BITS-1:0] committed_end;
    reg [POS_BITS-1:0] local_end;                 // min(position, committed_end), taken with the start
    // Whether another run or tail entry follows. Their terms hold still for
    // several cycles before S_RUN or T_READ looks.
    reg run_more, tail_more;
    reg [POS_BITS-1:0] next_cursor;
    always @(posedge clk) begin
        next_cursor <= page_cursor+fill_count;
        run_more <= page_cursor+fill_count<position;
        tail_more <= page_cursor+1'b1<position;
    end
    wire [POS_BITS-1:0] memory_end=shared_run && active_borrowed<local_end ?
        active_borrowed : local_end;
    wire [POS_BITS-1:0] run_count=memory_left_q<run_left_q ? memory_left_q : run_left_q;
    always @(posedge clk) begin
        fill_settled<=!reset && state==S_ISSUE && !filled && !filling && !fill_settled;
        past_committed_q<=page_cursor>=committed_end;
        run_left_q<=run_left;
        memory_left_q<=memory_end-page_cursor;
        page_slot_q<=physical_slot;
        part_one_q<=part_one;
        part_two_q<=part_two;
        first_slot_q<=att_first_slot;
    end
    wire [31:0] dim32 = {23'd0, active_dim};

    wire reader_ready, reader_valid, reader_done, reader_error;
    wire [8*DATA_BYTES-1:0] reader_data;
    // ----- Gearbox: beats of BW words -> ATT_LANES-word stream -----
    // gear_skip leading words of the next beat belong to the previous region,
    // gear_take words of the request remain to be kept. A beat is first shifted
    // to word 0 (align_*), then written behind the words already queued. The
    // queue is a ring: words never move, so a pop only advances gear_read, and
    // the write position depends on gear_write alone. gear_read is always a
    // multiple of ATT_LANES.
    localparam integer GW = 2 * BW;
    localparam integer GP = $clog2(GW);
    initial if ((ATT_LANES & (ATT_LANES - 1)) != 0 || (GW & (GW - 1)) != 0)
        $fatal(1, "the gearbox needs power-of-two beats and ATT_LANES");
    reg [GP-1:0] gear_read, gear_write;
    reg [31:0] gear [0:GW-1];
    reg [$clog2(GW+1)-1:0] gear_count, gear_next;
    reg gear_low;                                 // gear_count <= BW
    reg [WORD_SEL:0] gear_skip;
    reg [31:0] gear_take;
    reg [8*DATA_BYTES-1:0] align_data;
    reg [WORD_SEL:0] align_count;                 // 0: empty
    // A two-entry ping-pong slice after the gearbox. att_ready moves only the head
    // and tail pointers; the data enables depend on local used flags, not on the
    // far-away att_ready, so no 1024-bit clock enable is driven from it.
    reg [32*ATT_LANES-1:0] out_data [0:1];
    reg [1:0] out_used;
    (* max_fanout = 256 *) reg out_head;
    reg out_tail;
    wire [32*ATT_LANES-1:0] out_front = out_head ? out_data[1] : out_data[0];
    wire gear_pop = gear_count >= ATT_LANES && !(&out_used);
    wire out_taken = att_valid && att_ready;
    wire out_drained = out_used == 2'b00;
    reg [32*ATT_LANES-1:0] gear_words;
    integer gw;
    always @* for (gw = 0; gw < ATT_LANES; gw = gw + 1) gear_words[32*gw +: 32] = gear[GP'(gear_read + GP'(gw))];
    // A free entry loads every cycle; junk in it is harmless until it is pushed.
    always @(posedge clk) begin
        if (!out_used[0]) out_data[0] <= gear_words;
        if (!out_used[1]) out_data[1] <= gear_words;
        if (reset || state == IDLE) begin
            out_used <= 2'b00;
            out_head <= 0;
            out_tail <= 0;
        end else begin
            if (gear_pop) begin
                out_used[out_tail] <= 1'b1;
                out_tail <= ~out_tail;
            end
            if (out_taken) begin
                out_used[out_head] <= 1'b0;
                out_head <= ~out_head;
            end
        end
    end
    // Store complete beats. Replay them through the same gearbox while
    // the striped reader is fetching the rest of the first K segment.
    reg [8*DATA_BYTES-1:0] prefix [0:7];
    reg [ADDR_BITS-1:0] prefix_base;
    reg [3:0] prefix_size, captured, replay;
    reg replaying;                                // replay != 0
    reg [2:0] replay_index;                       // prefix_size - replay
    reg prefix_valid;
    wire [ADDR_BITS:0] prefix_end = {1'b0,prefix_base} + (ADDR_BITS+1)'(prefix_size * DATA_BYTES);
    wire [32:0] store_end = {1'b0,invalidate_address} + {15'd0,invalidate_words,2'd0};
    // Address of logical block zero, in three stages from a command held
    // still: the owning sequence, its first physical block, then the address.
    // prefetch_legal is valid three cycles after the query settles; the top
    // holds a SEQ_PREFETCH that long before it samples it.
    reg [PID-1:0] hint_block_q;
    reg [ADDR_BITS-1:0] hint_base;
    always @(posedge clk) begin
        hint_owner_q <= hint_owner;
        hint_block_q <= hint_block;
        hint_base <= l_key_base+(query_sequence==0 ? 0 :
            ADDR_BITS'(hint_block_q)*BLOCK_TOKENS*l_dim*4);
    end
    // The hinted words lie inside the borrowed, published and mapped spans.
    // Two stages after the registered query (l_*), within the three cycles a hint
    // is held: spans, then compares.
    reg hint_spans, hint_capacity, hint_owned;
    reg [63:0] hint_words, hint_borrowed, hint_published, hint_block_words, hint_capacity_words;
    always @(posedge clk) begin
        hint_words <= query_head*BW;
        hint_owned <= !l_borrowed;
        hint_borrowed <= 64'(l_borrowed_count)*l_dim;
        hint_published <= 64'(l_published)*l_dim;
        hint_block_words <= BLOCK_TOKENS*l_dim;
        hint_capacity_words <= 64'(l_capacity)*l_dim;
        hint_spans <= (hint_owned || hint_words<=hint_borrowed) && hint_words<=hint_published &&
            hint_words<=hint_block_words;
        hint_capacity <= hint_words <= hint_capacity_words;
    end
    wire hint_source_ok=query_sequence==0 ? !l_live :
        pool_ok && hint_spans;
    wire [ADDR_BITS:0] hint_end = {1'b0,hint_base} + (ADDR_BITS+1)'(query_head * DATA_BYTES);
    assign prefetch_legal = hint_source_ok && l_layer_ok && l_base && l_have_capacity && l_full &&
        query_head != 0 && query_head <= 8 &&
        hint_base[SIZE-1:0] == 0 && hint_end <= {1'b1,{ADDR_BITS{1'b0}}} &&
        hint_capacity;
    wire warming = state == P_READ;
    reg take_some;                                // gear_take != 0
    wire align_open = align_count == 0 || gear_low;
    wire align_take = align_count != 0 && gear_low;
    wire gear_accept = (replaying || reader_valid) && align_open && take_some;
    wire [8*DATA_BYTES-1:0] incoming = replaying ? prefix[replay_index] : reader_data;
    wire [ADDR_BITS-1:0] request_address = seg_address[segment] & ~{{(ADDR_BITS-SIZE){1'b0}}, {SIZE{1'b1}}};
    wire [31:0] request_offset = {{(32-SIZE+2){1'b0}}, seg_address[segment][SIZE-1:2]};
    wire [31:0] request_beats = (request_offset + seg_words[segment] + BW - 1) / BW;
    // The request for the current segment is registered (request_settled) before
    // it is offered to the reader.
    reg request_settled, hit_q;
    reg [ADDR_BITS-1:0] request_address_q;
    reg [31:0] request_beats_q;
    wire hit = prefix_valid && !chain_started && segment == 0 && prefix_base == seg_address[0] &&
               seg_words[0] > prefix_size * BW;
    wire head_end = segment == 2'd3 || (segment == 2'd2 && seg_words[3] == 0);
    reg request_last_q;
    wire issue_request = request_settled && state == S_ISSUE && reader_ready &&
                         (chained ? !reader_done : !take_some);
    always @(posedge clk) begin
        request_settled <= !reset && state == S_ISSUE && filled && seg_words[segment] != 0 && !issue_request;
        hit_q <= hit;
        request_last_q <= !chained || (heads_left == 0 && head_end);
        chain_entries <= (POS_BITS+17)'(17'(att_count[POS_BITS > 13 ? 12 : POS_BITS-1:0]) * 17'(5'(heads_left) + 5'd1));
        if (!chain_started) chain_words <= 32'(26'(chain_entries[16:0]) * 26'(active_dim)) << 1;
        request_address_q <= hit ? prefix_end[ADDR_BITS-1:0] : request_address;
        request_beats_q <= hit ? request_beats - {28'd0,prefix_size} : request_beats;
    end
`ifndef SYNTHESIS
    reg gear_checked = 0;                         // a reset has been seen
    always @(posedge clk)
        if (reset) gear_checked <= 1;
        else if (gear_checked && gear_low !== (gear_count <= BW)) $fatal(1, "gear_low is out of date");
    always @(posedge clk)
        if (!reset && issue_request && (hit_q !== hit || !filled || seg_words[segment] == 0))
            $fatal(1, "segment request changed while it waited");
`endif

    hbm_striped_reader #(.LANES(LANES), .DATA_BYTES(DATA_BYTES), .ADDR_BITS(ADDR_BITS),
                         .STRIPE_BYTES(STRIPE_BYTES), .MAX_BURST(MAX_BURST),
                         .OUTSTANDING(OUTSTANDING), .LANE_FIFO(MAX_BURST < 32 ? 64 : 2 * MAX_BURST),
                         .LOCAL_ADDRESSING(LOCAL_ADDRESSING)) reader (
        .clk(clk), .reset(reset),
        .request_valid(issue_request || state == COPY_ISSUE || state == P_ISSUE), .request_ready(reader_ready),
        .request_last(state == COPY_ISSUE || state == P_ISSUE || request_last_q),
        .request_address(state == COPY_ISSUE ? copy_address : state == P_ISSUE ? prefix_base : request_address_q),
        .request_beats(state == COPY_ISSUE ? 32'd1 : state == P_ISSUE ? {28'd0,prefix_size} :
                       request_beats_q),
        .out_valid(reader_valid), .out_ready(state == COPY_READ || warming || (gear_accept && !replaying)), .out_data(reader_data),
        .done(reader_done), .error(reader_error),
        .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen), .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst), .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp), .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready)
    );

    assign att_valid = |out_used && state != IDLE;
    genvar ga;
    generate for (ga = 0; ga < VLANES; ga = ga + 1) begin : att_out
        if (ga < ATT_LANES) begin : used
            assign att_data[32*ga +: 32] = out_front[32*ga +: 32];
        end else begin : unused
            assign att_data[32*ga +: 32] = 32'd0;
        end
    end endgenerate

    // A single registered read serves commit and attention. Collect writes
    // use the same synchronous scratch capture as the ordinary append.
    localparam integer TAIL_DEPTH=LAYERS*16*TAIL_WORDS;
    localparam integer TAW=$clog2(TAIL_DEPTH);
    // The RAM is large (448 block RAM tiles for 28 layers), so a read takes
    // TAIL_LATENCY cycles: registered address, RAM, then pipeline registers
    // that the RAM cascade can absorb. Writes are registered too.
    localparam integer TAIL_LATENCY=6;
    reg [2:0] tail_index;
    reg [8:0] component, pushed;
    reg [TAIL_LATENCY-1:0] tail_live;             // reads in flight, newest first
    reg [2:0] tail_flight;                        // number of them
    reg [TAW-1:0] tail_ra, tail_wa;
    reg tail_we;
    reg [31:0] tail_wd;
    // tail_word holds the read whose tail_live bit is the last one.
    wire [31:0] tail_word;
    wire [TAW-1:0] tail_base=TAW'(((32'(layer)*8+32'(tail_index))*2+32'(value_pass))*TAIL_WORDS+
                                     32'(head)*32'(active_dim));
    // Every read in flight already has a free gearbox word.
    wire tail_push=state==T_READ && tail_live[TAIL_LATENCY-1];
    wire tail_fetch=state==T_READ && align_count==0 && component<active_dim &&
                    32'(gear_count)+32'(tail_flight)<GW;
    wire tail_publish=publishing && state==A_READ && read_issue<active_dim;
    // A word reaches the append line 3 + SCRATCH_LATENCY cycles after its read is issued, or
    // TAIL_LATENCY cycles after its tail read.
    // The scratch word is registered on arrival, next to the append lines.
    reg [32*READ_WORDS-1:0] scratch_q;
    reg [1+SCRATCH_LATENCY:0] capture_live;
    wire capture_scratch=capture_live[1+SCRATCH_LATENCY];
    wire capture=publishing ? tail_live[TAIL_LATENCY-1] : capture_scratch;
    always @(posedge clk) begin
        scratch_q<=scratch_data;
        capture_live<=reset ? '0 : {capture_live[SCRATCH_LATENCY:0],state==A_READ && capture_pending};
    end
    always @(posedge clk) begin
        tail_we<=state==A_READ && staging && capture_scratch;
        tail_wa<=tail_base+TAW'(read_capture);
        tail_wd<=scratch_q[31:0];
        tail_ra<=tail_base+TAW'(state==T_READ ? component : read_issue);
        if (reset) begin
            tail_live<=0;
            tail_flight<=0;
        end else begin
            tail_live<={tail_live[TAIL_LATENCY-2:0],tail_fetch || tail_publish};
            tail_flight<=tail_flight+3'(tail_fetch || tail_publish)-3'(tail_live[TAIL_LATENCY-1]);
        end
    end
    genvar ts;
    generate if (TAIL_ULTRA!=0) begin : tail_ultra
        // Two words per 64-bit row; the word is selected in the last stage.
        (* ram_style = "ultra" *) reg [63:0] tail_ram [0:TAIL_DEPTH/2-1];
        reg [63:0] row [0:TAIL_LATENCY-3];
        reg [TAIL_LATENCY-3:0] upper;
        reg [31:0] word;
        always @(posedge clk) begin
            if (tail_we && !tail_wa[0]) tail_ram[tail_wa[TAW-1:1]][31:0]<=tail_wd;
            if (tail_we && tail_wa[0]) tail_ram[tail_wa[TAW-1:1]][63:32]<=tail_wd;
        end
        always @(posedge clk) begin
            row[0]<=tail_ram[tail_ra[TAW-1:1]];
            upper<={upper[TAIL_LATENCY-4:0],tail_ra[0]};
            word<=upper[TAIL_LATENCY-3] ? row[TAIL_LATENCY-3][63:32] : row[TAIL_LATENCY-3][31:0];
        end
        for (ts=1;ts<=TAIL_LATENCY-3;ts=ts+1) begin : pipe
            always @(posedge clk) row[ts]<=row[ts-1];
        end
        assign tail_word=word;
    end else begin : tail_block
        (* ram_style = "block" *) reg [31:0] tail_ram [0:TAIL_DEPTH-1];
        reg [31:0] word [0:TAIL_LATENCY-2];
        always @(posedge clk) if (tail_we) tail_ram[tail_wa]<=tail_wd;
        always @(posedge clk) word[0]<=tail_ram[tail_ra];
        for (ts=1;ts<=TAIL_LATENCY-2;ts=ts+1) begin : pipe
            always @(posedge clk) word[ts]<=word[ts-1];
        end
        assign tail_word=word[TAIL_LATENCY-2];
    end endgenerate

    // read_capture + entry_offset is {line, lane} of the captured word.
    wire [31:0] line_slot = 32'(read_capture) + 32'(entry_offset);
    // The write is registered; A_ADDR is the cycle in which the last one lands.
    reg line_we;
    reg [LINE_BITS+WORD_SEL-1:0] line_at;
    reg line_wide;
    reg [32*READ_WORDS-1:0] line_data;
    integer ls;
    always @(posedge clk) begin
        line_wide <= read_wide;
        line_we <= !reset && state == A_READ && capture;
        line_at <= line_slot[LINE_BITS+WORD_SEL-1:0];
        line_data <= scratch_q;
        if (publishing) line_data[31:0] <= tail_word;
    end
    always @(posedge clk) begin
        // offset_now depends only on registers that hold still for all of A_READ.
        // Its first cycle captures nothing, so the offset is ready.
        if (line_we) begin
            for (ls = 0; ls < LINES*BW; ls = ls + 1)
                if (line_wide ? ls / READ_WORDS == 32'(line_at) / READ_WORDS : ls == 32'(line_at)) begin
                    line_word[ls] <= line_wide ? line_data[32*(ls % READ_WORDS) +: 32] : line_data[31:0];
                    line_valid[ls] <= 1'b1;
                end
        end else if (state == A_READ && !capture) begin
            entry_offset <= offset_now;
            line_valid <= 0;
        end
    end

`ifndef SYNTHESIS
    always @(posedge clk) if (!reset) begin
        if (state==S_ISSUE && paged && !filled && local_end!==(position<committed_end ? position : committed_end))
            $fatal(1, "local end %0d differs for position %0d of %0d", local_end, position, committed_end);
        if (state==S_RUN && paged && reader_done &&
            (run_more!==(page_cursor+fill_count<position) || next_cursor!==POS_BITS'(page_cursor+fill_count)))
            $fatal(1, "stale run end at %0d", page_cursor);
        if (state==T_READ && tail_push && pushed+1'b1==active_dim && tail_more!==(page_cursor+1'b1<position))
            $fatal(1, "stale tail end at %0d", page_cursor);
    end
`endif

    // min(gear_take, BW - gear_skip), updated wherever either changes.
    reg [WORD_SEL:0] beat_kept;
    function automatic [WORD_SEL:0] keep_of(input [31:0] take, input [WORD_SEL-1:0] skip);
        keep_of = take < 32'(BW) - 32'(skip) ? take[WORD_SEL:0] : (WORD_SEL+1)'(BW) - {1'b0,skip};
    endfunction
    wire [31:0] take_left = gear_take - 32'(beat_kept);
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && (replaying !== (replay != 0) || (replaying && replay_index !== 3'(prefix_size - replay))))
            $fatal(1, "replay flag %0d index %0d differ from %0d of %0d", replaying, replay_index, replay, prefix_size);
    always @(posedge clk)
        if (!reset && take_some !== (gear_take != 0))
            $fatal(1, "take_some %0d differs from gear_take %0d", take_some, gear_take);
    always @(posedge clk)
        if (!reset && gear_accept && beat_kept !== keep_of(gear_take, gear_skip[WORD_SEL-1:0]))
            $fatal(1, "registered beat count %0d differs from take %0d skip %0d", beat_kept, gear_take, gear_skip);
`endif
    integer gi;
    // Ring word gi takes beat word gi - gear_write; the beat repeats once around
    // the ring, so only the low bits select data and the full distance enables.
    reg [GP-1:0] gear_distance [0:GW-1];
    reg [GW-1:0] gear_we;
    always @* for (gi = 0; gi < GW; gi = gi + 1) begin
        gear_distance[gi] = GP'(gi) - gear_write;
        gear_we[gi] = tail_push ? gear_distance[gi] == 0 :
                      align_take && 32'(gear_distance[gi]) < 32'(align_count);
    end
    always @(posedge clk)
        for (gi = 0; gi < GW; gi = gi + 1)
            if (gear_we[gi])
                gear[gi] <= tail_push ? tail_word : align_data[32*(gear_distance[gi] % BW) +: 32];

    // ----- STATE write: ATT_LANES-word chunks into aligned beats -----
    reg [ADDR_BITS-1:0] state_address;            // byte address of the next word
    reg [31:0] state_left;                        // words still to take
    reg state_started;
    reg [8*DATA_BYTES-1:0] state_beat;
    reg [DATA_BYTES-1:0] state_strobe;
    wire [WORD_SEL-1:0] state_offset = state_address[SIZE-1:2];
    // Registered, and low for a cycle after each group so that it sees the new count.
    reg state_ready;
    assign state_in_ready = state_ready;
    wire state_take = state_in_valid && state_ready;
    always @(posedge clk)
        state_ready <= !reset && state == W_COLLECT && state_started && state_left != 0 && !state_take;
    wire state_beat_full = {1'b0, state_offset} + ATT_LANES == BW || state_left == ATT_LANES;
    reg [8*DATA_BYTES-1:0] state_beat_next;
    reg [DATA_BYTES-1:0] state_strobe_next;
    integer si;
    always @* begin
        state_beat_next = state_beat;
        state_strobe_next = state_strobe;
        for (si = 0; si < ATT_LANES; si = si + 1) begin
            state_beat_next[32 * (state_offset + si) +: 32] = state_in_data[32*si +: 32];
            state_strobe_next[4 * (state_offset + si) +: 4] = 4'hf;
        end
    end
    // The uncommitted copy of the current layer.
    wire [ADDR_BITS-1:0] state_shadow_base = key_base[layer] +
        (state_copy[layer] ? {ADDR_BITS{1'b0}} : head_stride[layer]);

    integer clear_layer;
    always @(posedge clk) begin
        if (reset) begin
            copy_we<=0;
            length_we<=0;
            clear_lengths<=0;
            clear_borrowed<=0;
            for (clear_layer=0;clear_layer<LAYERS;clear_layer=clear_layer+1)
                pending[clear_layer]<=0;
            for (clear_layer=0;clear_layer<HISTORIES;clear_layer=clear_layer+1)
                borrowed[clear_layer]<=0;
            staging<=0;
            publishing<=0;
            component<=0;
            pushed<=0;
            tail_index<=0;
            committed_end<=0;
            paged<=0;
            owner<=0;
            have_value<=0;
            page_cursor<=0;
            prefix_valid <= 0;
            replay <= 0;
            replaying <= 0;
            replay_index <= 0;
            captured <= 0;
            prefix_size <= 0;
            prefix_base <= 0;
            configured <= 0;
            have_base <= 0;
            have_stride <= 0;
            have_capacity <= 0;
            migrating <= 0;
            restoring <= 0;
            copying <= 0;
            state_copy <= 0;
            state_dirty <= 0;
            state_started <= 0;
            state <= IDLE;
            busy <= 0;
            done <= 0;
            error <= 0;
            layer <= 0;
            head <= 0;
            value_pass <= 0;
            position <= 0;
            key_source <= 0;
            value_source <= 0;
            read_issue <= 0;
            read_capture <= 0;
            capture_pending <= 0;
            m_axi_awvalid <= 0;
            m_axi_wvalid <= 0;
            m_axi_awaddr <= 0;
            m_axi_wdata <= 0;
            m_axi_wstrb <= 0;
            gear_count <= 0;
            gear_low <= 1;
            gear_read <= 0;
            gear_write <= 0;
            align_count <= 0;
            gear_skip <= 0;
            gear_take <= 0; take_some <= 0;
            segment <= 0;
            chain_started <= 0;
            heads_left <= 0;
            filled <= 0;
            filling <= 0;
            responses_due <= 0;
            write_failed <= 0;
            burst_length <= 0;
            burst_after <= 0;
        end else begin
            done <= 0;
            if (state == IDLE) write_failed <= 0;
            responses_due <= responses_due + 4'(burst_sent) - 4'(response_due && m_axi_bvalid);
            if (response_due && m_axi_bvalid && m_axi_bresp != 2'b00) write_failed <= 1;
            if (page_start || cfg_write || state_write_start ||
                (invalidate_start && invalidate_address < prefix_end && store_end > prefix_base) ||
                ((state == A_BEAT || state == A_NEXT) && beat_address >= prefix_base && beat_address < prefix_end))
                prefix_valid <= 0;
            if (cfg_write && cfg_legal) begin
                if (cfg_field == F_VALUE_BASE) have_value[cfg_index] <= 1;
                if (cfg_field == F_KEY_BASE) have_base[cfg_index] <= 1;
                if (cfg_field == F_HEAD_STRIDE) have_stride[cfg_index] <= 1;
                if (cfg_field == F_CAPACITY) have_capacity[cfg_index] <= 1;
                state_dirty[cfg_index] <= 0;
                case (cfg_field)
                    F_KEY_BASE: key_base[cfg_layer[$clog2(LAYERS)-1:0]] <= cfg_value[ADDR_BITS-1:0];
                    F_VALUE_BASE: value_base[cfg_layer[$clog2(LAYERS)-1:0]] <= cfg_value[ADDR_BITS-1:0];
                    F_HEAD_STRIDE: head_stride[cfg_layer[$clog2(LAYERS)-1:0]] <= cfg_value[ADDR_BITS-1:0];
                    F_GEOMETRY: begin
                        kv_heads[cfg_layer[$clog2(LAYERS)-1:0]] <= g_heads;
                        head_dim[cfg_layer[$clog2(LAYERS)-1:0]] <= g_dim;
                        mode[cfg_layer[$clog2(LAYERS)-1:0]] <= g_mode;
                        window_log2[cfg_layer[$clog2(LAYERS)-1:0]] <= g_window;
                        configured[cfg_layer[$clog2(LAYERS)-1:0]] <= 1'b1;
                        state_copy[cfg_layer[$clog2(LAYERS)-1:0]] <= 1'b0;
                        state_dirty[cfg_layer[$clog2(LAYERS)-1:0]] <= 1'b0;
                    end
                    default: capacity[cfg_layer[$clog2(LAYERS)-1:0]] <= cfg_value[POS_BITS-1:0];
                endcase
            end

            length_we<=0;
            if (length_we) lengths[length_row]<=length_value;
            // The same for SEQ_COPY, from registers of its own. Its borrowed span and
            // parent are written here too, so they change in the same cycle as lengths.
            copy_we<=0;
            copy_row<=dst_row;
            copy_length<=copy_count;
            copy_parent<=query_id;
            if (copy_we) begin
                lengths[copy_row]<=copy_length;
                borrowed[copy_row]<=copy_length;
                parent_id[copy_row]<=copy_parent;
            end
            clear_lengths<=0;
            clear_borrowed<=0;
            clear_sid<=SID'(page_command[23:16]-1'b1);
            if (clear_lengths) for (clear_layer=0;clear_layer<LAYERS;clear_layer=clear_layer+1)
                lengths[clear_sid*LAYERS+clear_layer]<=0;
            if (clear_borrowed) for (clear_layer=0;clear_layer<LAYERS;clear_layer=clear_layer+1)
                borrowed[clear_sid*LAYERS+clear_layer]<=0;

            // Gearbox runs whenever a stream is active.
            if (gear_pop) gear_read <= gear_read + GP'(ATT_LANES);
            gear_write <= gear_write + (align_take ? GP'(align_count) : GP'(0)) + GP'(tail_push);
            gear_next = gear_count - (gear_pop ? ATT_LANES[$clog2(GW+1)-1:0] : 0) +
                        (align_take ? ($clog2(GW+1))'(align_count) : 0) + tail_push;
            gear_count <= gear_next;
            gear_low <= gear_next <= BW;
            if (gear_accept) align_count <= beat_kept;
            else if (align_take) align_count <= 0;
            // Taken or not, a beat may land in an open slot: align_count says if it counts.
            if (align_open) align_data <= incoming >> (32 * gear_skip[WORD_SEL-1:0]);
            if (gear_accept && replaying) begin
                replay <= replay - 1'b1;
                replaying <= replay != 1;
                replay_index <= replay_index + 1'b1;
            end
            if (gear_accept) begin
                gear_skip <= 0;
                gear_take <= take_left; take_some <= take_left != 0;
                beat_kept <= keep_of(take_left, {WORD_SEL{1'b0}});
            end

            case (state)
                IDLE: begin
                    paged<=0;
                    chain_started<=0;
                    heads_left<=0;
                    staging<=0;
                    publishing<=0;
                    copying<=0;
                    migrating<=0;
                    if (page_start && migrating_op) begin
                        migrating<=1;
                        copying<=1;
                        restoring<=restore_op;
                        layer<=ql;
                        owner<=query_id;
                        paged<=1;
                        head<=0;
                        value_pass<=0;
                        image_cursor<=ADDR_BITS'(image_base);
                        image_limit<=image_length;
                        position<=image_start;
                        busy<=1;
                        error<=0;
                        state<=MOVE_ENTRY;
                    end else if (page_start && snapshot) begin
                        copying<=1;
                        copy_address<=key_base[ql]+(state_copy[ql] ? head_stride[ql] : 0);
                        layer<=target_layer;
                        state_address<=key_base[target_layer]+
                            (state_copy[target_layer] ? 0 : head_stride[target_layer]);
                        state_left<=32'(capacity[ql]);
                        error<=0;
                        busy<=1;
                        state<=COPY_ISSUE;
                    end else if (page_start && copy_op) begin
                        copy_we<=1;
                        done<=1;
                        error<=0;
                    end else if (page_start && tail_op) begin
                        error<=0;
                        if (page_command[7:0]==23) begin
                            pending[ql]<=0;
                            done<=1;
                        end else begin
                            publishing<=1;
                            paged<=1;
                            layer<=ql;
                            position<=l_published;
                            owner<=query_id;
                            tail_index<=0;
                            head<=0;
                            value_pass<=0;
                            read_issue<=0;
                            read_capture<=0;
                            capture_pending<=0;
                            busy<=1;
                            state<=A_READ;
                        end
                    end else if (page_start) begin
                        if (page_command[7:0]==27) clear_borrowed<=1;
                        if (page_command[7:0]==26) clear_lengths<=1;
                        state<=TABLE_WAIT;
                        error<=0;
                        busy<=1;
                    end else if (prefetch_start) begin
                        prefix_base <= hint_base;
                        prefix_size <= query_head[3:0];
                        prefix_valid <= 0;
                        captured <= 0;
                        error <= 0;
                        busy <= 1;
                        state <= P_ISSUE;
                    end else if (append_start) begin
                        staging<=speculative;
                        tail_index<=pending[ql][2:0];
                        paged<=query_sequence!=0;
                        owner<=query_id;
                        layer <= ql;
                        position <= query_position;
                        key_source <= append_key_source;
                        value_source <= append_value_source;
                        head <= 0;
                        value_pass <= 0;
                        read_issue <= 0;
                        read_capture <= 0;
                        capture_pending <= 0;
                        busy <= 1;
                        error <= 0;
                        state <= A_READ;
                    end else if (state_read_start) begin
                        // One segment: the committed copy. The other three are empty.
                        layer <= ql;
                        seg_address[0] <= l_slot_address;
                        seg_words[0] <= {{(32-POS_BITS){1'b0}}, l_capacity};
                        seg_words[1] <= 0;
                        seg_words[2] <= 0;
                        seg_words[3] <= 0;
                        segment <= 0;
                        filled <= 1;
                        busy <= 1;
                        error <= 0;
                        gear_count <= 0;
                        gear_low <= 1;
                        gear_read <= 0;
                        gear_write <= 0;
                        align_count <= 0;
                        gear_skip <= 0;
                        gear_take <= 0; take_some <= 0;
                        state <= S_ISSUE;
                    end else if (state_write_start) begin
                        state_dirty[ql] <= 0;
                        layer <= ql;
                        state_left <= {{(32-POS_BITS){1'b0}}, l_capacity};
                        state_started <= 0;
                        state_beat <= 0;
                        state_strobe <= 0;
                        busy <= 1;
                        error <= 0;
                        state <= W_COLLECT;
                    end else if (state_commit) begin
                        if (state_dirty[ql]) begin
                            state_copy[ql] <= !state_copy[ql];
                            state_dirty[ql] <= 0;
                        end
                    end else if (state_rollback) begin
                        state_dirty[ql] <= 0;
                    end else if (attend_start) begin
                        paged<=query_sequence!=0;
                        owner<=query_id;
                        committed_end<=l_published;
                        local_end<=l_local_end;
                        page_cursor<=l_first;
                        att_count<=l_positions;
                        att_first<=l_first;
                        value_pass<=0;
                        layer <= ql;
                        head <= query_head;
                        heads_left <= attend_more;
                        position <= query_position;
                        segment <= 0;
                        busy <= 1;
                        error <= 0;
                        gear_count <= 0;
                        gear_low <= 1;
                        gear_read <= 0;
                        gear_write <= 0;
                        align_count <= 0;
                        gear_skip <= 0;
                        gear_take <= 0; take_some <= 0;
                        state <= S_ISSUE;
                        // The segment table is filled in S_ISSUE's first cycle
                        // (the layer registers are valid from the next cycle).
                        filled <= 0;
                    end
                end
                // Present read addresses source..source+dim-1; capture 3 + SCRATCH_LATENCY cycles later.
                A_READ: begin
                    if (capture) begin
                        read_capture <= read_capture + read_step;
                    end
                    if (read_issue < active_dim) begin
                        read_issue <= read_issue + read_step;
                        capture_pending <= 1;
                    end else
                        capture_pending <= 0;
                    if (capture && read_capture + read_step == active_dim) begin
                        if (staging) begin
                            read_capture<=0;
                            read_issue<=0;
                            capture_pending<=0;
                            if (!value_pass) value_pass<=1;
                            else if (head+1'b1<kv_heads[layer]) begin
                                head<=head+1'b1;
                                value_pass<=0;
                            end else begin
                                draft_owner[layer]<=owner;
                                pending[layer]<=pending[layer]+1'b1;
                                done<=1;
                                busy<=0;
                                state<=IDLE;
                            end
                        end else begin
                            state <= A_ADDR;
                            beat_line <= 0;
                        end
                    end
                end
                // The last captured word is stored here, and short entries wait for the address.
                A_ADDR: if (address_ready) begin
                    beat_address <= append_address & ~{{(ADDR_BITS-SIZE){1'b0}}, {SIZE{1'b1}}};
                    last_beat_address <= append_last & ~{{(ADDR_BITS-SIZE){1'b0}}, {SIZE{1'b1}}};
                    state <= A_BEAT;
                end
                // First beat of a burst, once fewer than OPEN_WRITES are unanswered; a failure waits for all.
                A_BEAT: if (write_failed ? !response_due : 32'(responses_due) < OPEN_WRITES) begin
                    if (write_failed) begin
                        error <= 1;
                        done <= 1;
                        busy <= 0;
                        state <= IDLE;
                    end else begin
                        m_axi_awaddr <= beat_address;
                        m_axi_awvalid <= 1;
                        m_axi_wdata <= beat_data;
                        m_axi_wstrb <= beat_strobe;
                        m_axi_wvalid <= 1;
                        burst_length <= beats_after;
                        burst_after <= beats_after;
                        state <= A_W;
                    end
                end
                // beat_line has moved on: the burst's next beat.
                A_NEXT: begin
                    if (m_axi_awvalid && m_axi_awready)
                        m_axi_awvalid <= 0;
                    m_axi_wdata <= beat_data;
                    m_axi_wstrb <= beat_strobe;
                    m_axi_wvalid <= 1;
                    burst_after <= burst_after - 1'b1;
                    state <= A_W;
                end
                // AW and W are offered together and retire independently.
                A_W: begin
                    if (m_axi_awvalid && m_axi_awready)
                        m_axi_awvalid <= 0;
                    if (m_axi_wvalid && m_axi_wready)
                        m_axi_wvalid <= 0;
                    if (burst_after != 0) begin
                        if (m_axi_wvalid && m_axi_wready) begin
                            beat_address <= beat_address + DATA_BYTES;
                            beat_line <= beat_line + 1'b1;
                            state <= A_NEXT;
                        end
                    end else if (burst_sent) begin
                        read_issue <= 0;
                        read_capture <= 0;
                        if (beat_address != last_beat_address) begin
                            beat_address <= beat_address + DATA_BYTES;
                            beat_line <= beat_line + 1'b1;
                            state <= A_BEAT;
                        end else if (!value_pass) begin
                            value_pass <= 1;
                            state <= A_READ;
                        end else if (head + 1'b1 < kv_heads[layer]) begin
                            head <= head + 1'b1;
                            value_pass <= 0;
                            state <= A_READ;
                        end else if (publishing && {1'b0,tail_index}+4'd1<pending[layer]) begin
                            tail_index<=tail_index+1'b1;
                            position<=position+1'b1;
                            value_pass<=0;
                            head<=0;
                            state<=A_READ;
                        end else
                            state <= A_B;
                    end
                end
                // The last response ends the command.
                A_B: if (!response_due) begin
                    if (write_failed)
                        error <= 1;
                    else begin
                        if (publishing) pending[layer]<=0;
                        length_we<=paged;
                        length_value<=position+1'b1;
                    end
                    done <= 1;
                    busy <= 0;
                    state <= IDLE;
                end
                TABLE_WAIT: if (table_done) begin
                    state<=IDLE;
                    done<=1;
                    busy<=0;
                end
                P_ISSUE: if (reader_ready) state <= P_READ;
                P_READ: begin
                    if (reader_valid) begin
                        prefix[captured[2:0]] <= reader_data;
                        captured <= captured+1'b1;
                    end
                    if (reader_done) begin
                        prefix_valid <= !reader_error && captured == prefix_size;
                        error <= reader_error || captured != prefix_size;
                        done <= 1;
                        busy <= 0;
                        state <= IDLE;
                    end
                end
                S_ISSUE: begin
                    if (chained && reader_done) begin
                        // Only a failure ends the stream before its last request.
                        error <= 1;
                        done <= 1;
                        busy <= 0;
                        gear_count <= 0;
                        gear_low <= 1;
                        gear_read <= 0;
                        gear_write <= 0;
                        align_count <= 0;
                        gear_take <= 0; take_some <= 0;
                        state <= IDLE;
                    end else if (!filled && !filling && !fill_settled) begin
                        // The fill terms are being registered.
                    end else if (!filled && !filling && paged && past_committed_q) begin
                        tail_index<=3'(page_cursor-committed_end);
                        component<=0;
                        pushed<=0;
                        state<=T_READ;
                    end else if (!filled && !filling) begin
                        fill_count<=paged ? run_count : part_one_q;
                        fill_rest<=part_two_q;
                        fill_slot<=paged ? page_slot_q : first_slot_q;
                        filling<=1;
                    end else if (!filled && paged) begin
                        seg_address[0]<=region_q+ADDR_BITS'(fill_slot)*entry_bytes;
                        seg_words[0]<=32'(fill_count)*dim32;
                        segment<=0;
                        filled<=1;
                        filling<=0;
                    end else if (!filled) begin
                        // Keys: one or two parts; then values likewise.
                        seg_address[0] <= key_region +
                            {{(ADDR_BITS-POS_BITS){1'b0}}, fill_slot} * entry_bytes;
                        seg_words[0] <= {{(32-POS_BITS){1'b0}}, fill_count} * dim32;
                        seg_address[1] <= key_region;
                        seg_words[1] <= {{(32-POS_BITS){1'b0}}, fill_rest} * dim32;
                        seg_address[2] <= value_region +
                            {{(ADDR_BITS-POS_BITS){1'b0}}, fill_slot} * entry_bytes;
                        seg_words[2] <= {{(32-POS_BITS){1'b0}}, fill_count} * dim32;
                        seg_address[3] <= value_region;
                        seg_words[3] <= {{(32-POS_BITS){1'b0}}, fill_rest} * dim32;
                        filled <= 1;
                        filling <= 0;
                        segment <= 0;
                    end else if (seg_words[segment] == 0) begin
                        // Empty second part (no wrap): skip it.
                        if (segment == 2'd3)
                            state <= S_DRAIN;
                        else
                            segment <= segment + 1'b1;
                    end else if (issue_request && chain_started) begin
                        if (request_last_q) state <= S_RUN;
                    end else if (issue_request) begin
                        replay <= hit_q ? prefix_size : 0;
                        replaying <= hit_q && prefix_size != 0;
                        replay_index <= 0;
                        if (hit_q) prefix_valid <= 0;
                        gear_skip <= seg_address[segment][SIZE-1:2];
                        gear_take <= chained ? chain_words : seg_words[segment]; take_some <= 1;
                        beat_kept <= keep_of(chained ? chain_words : seg_words[segment], seg_address[segment][SIZE-1:2]);
                        chain_started <= chained;
                        if (request_last_q) state <= S_RUN;
                    end
                    // The next segment, or the first one of the next head.
                    if (issue_request && !request_last_q) begin
                        if (head_end) begin
                            head <= head + 1'b1;
                            heads_left <= heads_left - 1'b1;
                            segment <= 0;
                            filled <= 0;
                        end else segment <= segment + 1'b1;
                    end
                end
                S_RUN: begin
                    if (reader_done) begin
                        if (reader_error) begin
                            error <= 1;
                            done <= 1;
                            busy <= 0;
                            gear_count <= 0;
                            gear_low <= 1;
                            gear_read <= 0;
                            gear_write <= 0;
                            align_count <= 0;
                            gear_take <= 0; take_some <= 0;
                            state <= IDLE;
                        end else if (chained) begin
                            state <= S_DRAIN;
                        end else if (paged) begin
                            filled<=0;
                            if (run_more) begin
                                page_cursor<=next_cursor;
                                state<=S_ISSUE;
                            end else if (!value_pass) begin
                                page_cursor<=att_first;
                                value_pass<=1;
                                state<=S_ISSUE;
                            end else state<=S_DRAIN;
                        end else if (segment == 2'd3) begin
                            state <= S_DRAIN;
                        end else begin
                            segment <= segment + 1'b1;
                            state <= S_ISSUE;
                        end
                    end
                end
                T_READ: begin
                    if (tail_fetch) component<=component+1'b1;
                    if (tail_push) pushed<=pushed+1'b1;
                    if (tail_push && pushed+1'b1==active_dim) begin
                        if (tail_more) begin
                            page_cursor<=page_cursor+1'b1;
                            state<=S_ISSUE;
                        end else if (!value_pass) begin
                            value_pass<=1;
                            page_cursor<=att_first;
                            state<=S_ISSUE;
                        end else state<=S_DRAIN;
                    end
                end
                // All requests read; finish when the consumer has taken every word.
                S_DRAIN: if (align_count == 0 && gear_count == 0 && out_drained) begin
                    done <= 1;
                    busy <= 0;
                    state <= IDLE;
                end
                // STATE write into the uncommitted copy (the layer register is
                // valid from W_COLLECT's first cycle, which sets the address).
                MOVE_ENTRY: if (address_ready) begin
                    copy_address<=restoring ? image_cursor : append_address;
                    state_address<=restoring ? append_address : image_cursor;
                    state_left<=32'(active_dim);
                    image_cursor<=image_cursor+entry_bytes;
                    state<=COPY_ISSUE;
                end
                COPY_ISSUE: if (reader_ready) state<=COPY_READ;
                COPY_READ: begin
                    if (reader_valid) state_beat<=reader_data;
                    if (reader_done) begin
                        if (reader_error) begin
                            error<=1;
                            busy<=0;
                            done<=1;
                            state<=IDLE;
                        end else begin
                            copy_address<=copy_address+DATA_BYTES;
                            state_address<=state_address+DATA_BYTES;
                            state_strobe<={DATA_BYTES{1'b1}} >>
                                (state_left<BW ? DATA_BYTES-state_left*4 : 0);
                            state_left<=state_left>BW ? state_left-BW : 0;
                            state<=W_BEAT;
                        end
                    end
                end
                W_COLLECT: begin
                    if (!state_started) begin
                        state_address <= state_shadow_base;
                        state_started <= 1;
                    end else if (state_take) begin
                        state_beat <= state_beat_next;
                        state_strobe <= state_strobe_next;
                        state_left <= state_left - ATT_LANES;
                        state_address <= state_address + ATT_LANES * 4;
                        if (state_beat_full)
                            state <= W_BEAT;
                    end
                end
                W_BEAT: begin
                    m_axi_awaddr <= (state_address - 1'b1) & ~{{(ADDR_BITS-SIZE){1'b0}}, {SIZE{1'b1}}};
                    m_axi_awvalid <= 1;
                    m_axi_wdata <= state_beat;
                    m_axi_wstrb <= state_strobe;
                    burst_length <= 0;
                    burst_after <= 0;
                    m_axi_wvalid <= 1;
                    state <= W_W;
                end
                W_W: begin
                    if (m_axi_awvalid && m_axi_awready)
                        m_axi_awvalid <= 0;
                    if (m_axi_wvalid && m_axi_wready)
                        m_axi_wvalid <= 0;
                    if ((!m_axi_awvalid || m_axi_awready) && (!m_axi_wvalid || m_axi_wready))
                        state <= W_B;
                end
                W_B: begin
                    // The beat is in m_axi_wdata, so it is cleared without waiting for the response.
                    state_beat <= 0;
                    state_strobe <= 0;
                    if (m_axi_bvalid) begin
                        if (m_axi_bresp != 2'b00) begin
                            error <= 1;
                            done <= 1;
                            busy <= 0;
                            state <= IDLE;
                        end else if (migrating && state_left==0) begin
                            state<=MOVE_ENTRY;
                            if (!value_pass) value_pass<=1;
                            else if (head+1'b1<kv_heads[layer]) begin
                                head<=head+1'b1;
                                value_pass<=0;
                            end else if (position+1'b1<image_limit) begin
                                position<=position+1'b1;
                                head<=0;
                                value_pass<=0;
                            end else begin
                                length_we<=restoring;
                                length_value<=image_limit;
                                done<=1;
                                busy<=0;
                                state<=IDLE;
                            end
                        end else if (state_left == 0) begin
                            if (copying) state_copy[layer]<=!state_copy[layer];
                            else state_dirty[layer] <= 1;
                            done <= 1;
                            busy <= 0;
                            state <= IDLE;
                        end else
                            state <= copying ? COPY_ISSUE : W_COLLECT;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk)
        if (!reset && issue_request && chained && !chain_started && chain_words !== 32'(att_count) * (32'(heads_left) + 1) * dim32 * 2)
            $fatal(1, "chained attend starts before its length is known");
`endif
endmodule
