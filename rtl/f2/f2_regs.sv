`timescale 1ns/1ps

// Host registers behind the shell's OCL AXI4-Lite port (ADR-0017). 32-bit
// registers at word-aligned offsets; unused offsets read zero and ignore writes.
//
//   0x000 RO  identity 0x4D4C4132 ("MLA2")
//   0x004 RO  interface version (3: byte key and value cache, ADR-0019)
//   0x008 RO  {log2 ring slots[31:24], stream bytes[23:16], HBM lanes[15:0]}
//   0x00C RO  scratch words
//   0x010 RW  scratch register, for link tests
//   0x014 RW  control: bit 0 holds the core in reset (1 after load); bit 1 lets
//             that reset take effect with memory transactions still open
//   0x018 RO  status: 0 HBM ready, 1 core in reset, 2 ring fault, 3 memory
//             transactions open, 4 command error seen, 5 host address out of
//             range seen, 6 HBM error response seen
//   0x01C RO  {last failed tag[15:8], last completed tag[7:0]}
//   0x020 RW  ring base, bits 31:0   (written only while the core is in reset)
//   0x024 RW  ring base, bits 33:32
//   0x028 RW  ring producer cursor
//   0x02C RO  ring consumer cursor
//   0x030 RO  commands completed since reset
//   0x034 RO  SYNC commands completed since reset
//   0x038 RO  HBM ports that returned an error, one bit each
//   0x040 RO  cycles since reset, low half; reading it captures 0x044
//   0x044 RO  high half
//   0x048 RO  cycle of the last producer write, low half; captures 0x04C
//   0x04C RO  high half
//   0x050 RW  index of the SYNC stamp to read (modulo 256)
//   0x054 RO  cycle at which that SYNC completed, low half; captures 0x058
//   0x058 RO  high half
// Counters, stamps' index and command errors clear while the core is in reset. The
// address and HBM error flags clear when the host requests a reset.
module f2_regs #(
    parameter integer LG = 10,
    parameter integer PORTS = 11,
    parameter [31:0] SHAPE = 32'd0,
    parameter [31:0] VERSION = 32'd2,
    parameter [31:0] SCRATCH = 32'd0
) (
    input wire clk,
    input wire reset,

    input wire [31:0] s_awaddr,
    input wire s_awvalid,
    output wire s_awready,
    input wire [31:0] s_wdata,
    input wire [3:0] s_wstrb,
    input wire s_wvalid,
    output wire s_wready,
    output wire [1:0] s_bresp,
    output reg s_bvalid,
    input wire s_bready,
    input wire [31:0] s_araddr,
    input wire s_arvalid,
    output wire s_arready,
    output reg [31:0] s_rdata,
    output wire [1:0] s_rresp,
    output reg s_rvalid,
    input wire s_rready,

    output reg reset_request,
    output reg reset_force,
    output reg [33:0] ring_base,
    output reg [LG:0] producer,

    input wire hbm_ready,
    input wire core_reset,
    input wire ring_fault,
    input wire memory_open,
    input wire [LG:0] consumer,
    input wire completed,                          // a completion was accepted this cycle
    input wire completed_error,
    input wire [7:0] completed_tag,
    input wire sync_pulse,
    input wire range_error,
    input wire [PORTS-1:0] port_error
);
    reg [31:0] link_test, completions, syncs, high_half;
    reg command_error, range_seen, fault_seen;
    reg [7:0] last_tag, failed_tag, stamp_index;
    reg [PORTS-1:0] port_seen;
    reg [47:0] cycles, doorbell;
    reg [47:0] stamps [0:255];
    reg [47:0] stamp_q;

    // Write: address and data are taken together, then answered.
    wire write_go = s_awvalid && s_wvalid && !s_bvalid;
    assign s_awready = write_go;
    assign s_wready = write_go;
    assign s_bresp = 2'b00;
    assign s_rresp = 2'b00;
    wire [31:0] mask = {{8{s_wstrb[3]}}, {8{s_wstrb[2]}}, {8{s_wstrb[1]}}, {8{s_wstrb[0]}}};
    reg write_q;
    reg [7:0] write_at;
    reg [31:0] write_data, write_mask;
    always @(posedge clk) begin
        write_q <= !reset && write_go;
        write_at <= s_awaddr[9:2];
        write_data <= s_wdata & mask;
        write_mask <= mask;
        if (reset) begin
            s_bvalid <= 0;
            reset_request <= 1;
            reset_force <= 0;
            ring_base <= 0;
            producer <= 0;
            link_test <= 0;
            stamp_index <= 0;
        end else begin
            if (write_go) s_bvalid <= 1;
            else if (s_bready) s_bvalid <= 0;
            if (core_reset) producer <= 0;
            if (write_q) case (write_at)
                8'h04: link_test <= (link_test & ~write_mask) | write_data;
                8'h05: if (write_mask[0]) {reset_force, reset_request} <= write_data[1:0];
                8'h08: if (core_reset) ring_base[31:0] <= (ring_base[31:0] & ~write_mask) | write_data;
                8'h09: if (core_reset && write_mask[0]) ring_base[33:32] <= write_data[1:0];
                8'h0a: if (!core_reset && &write_mask) producer <= write_data[LG:0];
                8'h14: if (write_mask[0]) stamp_index <= write_data[7:0];
                default: ;
            endcase
        end
    end

    // Read: address, one word from each group of eight, then the group. The high
    // half of a 48-bit count is kept from the cycle that read its low half.
    reg read_q, read_select;
    reg [7:0] read_at;
    reg [31:0] group [0:2];
    // Fault bits clear one cycle after the core enters reset, so report it then.
    reg reset_settled;
    assign s_arready = !read_q && !read_select && !s_rvalid;
    always @(posedge clk) begin
        reset_settled <= core_reset;
        if (s_arvalid && s_arready) read_at <= s_araddr[9:2];
        if (read_q) begin
            case (read_at[2:0])
                3'd0: group[0] <= 32'h4d4c4132;
                3'd1: group[0] <= VERSION;
                3'd2: group[0] <= SHAPE;
                3'd3: group[0] <= SCRATCH;
                3'd4: group[0] <= link_test;
                3'd5: group[0] <= {30'd0, reset_force, reset_request};
                3'd6: group[0] <= {25'd0, |port_seen, range_seen, command_error, memory_open,
                                   fault_seen, core_reset && reset_settled, hbm_ready};
                3'd7: group[0] <= {16'd0, failed_tag, last_tag};
            endcase
            case (read_at[2:0])
                3'd0: group[1] <= ring_base[31:0];
                3'd1: group[1] <= {30'd0, ring_base[33:32]};
                3'd2: group[1] <= 32'(producer);
                3'd3: group[1] <= 32'(consumer);
                3'd4: group[1] <= completions;
                3'd5: group[1] <= syncs;
                3'd6: group[1] <= 32'(port_seen);
                default: group[1] <= 0;
            endcase
            case (read_at[2:0])
                3'd0: group[2] <= cycles[31:0];
                3'd2: group[2] <= doorbell[31:0];
                3'd4: group[2] <= 32'(stamp_index);
                3'd5: group[2] <= stamp_q[31:0];
                3'd1, 3'd3, 3'd6: group[2] <= high_half;
                default: group[2] <= 0;
            endcase
            case (read_at)
                8'h10: high_half <= 32'(cycles[47:32]);
                8'h12: high_half <= 32'(doorbell[47:32]);
                8'h15: high_half <= 32'(stamp_q[47:32]);
                default: ;
            endcase
        end
        if (read_select) case (read_at[7:3])
            5'd0: s_rdata <= group[0];
            5'd1: s_rdata <= group[1];
            5'd2: s_rdata <= group[2];
            default: s_rdata <= 0;
        endcase
        if (reset) begin
            read_q <= 0;
            read_select <= 0;
            s_rvalid <= 0;
        end else begin
            read_q <= s_arvalid && s_arready;
            read_select <= read_q;
            if (read_select) s_rvalid <= 1;
            else if (s_rready) s_rvalid <= 0;
        end
    end

    // Run state, cleared with the core.
    always @(posedge clk) begin
        stamp_q <= stamps[stamp_index];
        if (sync_pulse) stamps[syncs[7:0]] <= cycles;
        if (completed) last_tag <= completed_tag;
        if (completed && completed_error) failed_tag <= completed_tag;
        if (core_reset) begin
            completions <= 0;
            syncs <= 0;
            cycles <= 0;
            doorbell <= 0;
            command_error <= 0;
            fault_seen <= 0;
        end else begin
            cycles <= cycles + 1'b1;
            if (write_q && write_at == 8'h0a) doorbell <= cycles;
            if (completed) completions <= completions + 1'b1;
            if (completed && completed_error) command_error <= 1;
            if (sync_pulse) syncs <= syncs + 1'b1;
            if (ring_fault) fault_seen <= 1;
        end
        // The host loads memory while the core is in reset, so its own errors
        // clear when a reset begins, not for as long as it lasts.
        if (reset || (write_q && write_at == 8'h05 && write_data[0] && !reset_request)) begin
            range_seen <= 0;
            port_seen <= 0;
        end else begin
            if (range_error) range_seen <= 1;
            port_seen <= port_seen | port_error;
        end
    end
endmodule
