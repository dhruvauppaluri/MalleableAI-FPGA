// Single producer, single consumer. One zero-extended command per 256-bit
// HBM slot. Publish producer only after writes are visible. Keep base stable
// from reset. Cursor MSB distinguishes full from empty. Consumer advances
// when a slot enters the FIFO. Reset the accelerator and reader together.
module command_ring #(parameter integer LG = 10) (
    input wire clk, reset,
    input wire [33:0] base,
    input wire [LG:0] producer,
    output reg [LG:0] consumer,
    output wire [33:0] araddr,
    output wire [7:0] arlen,
    output wire [2:0] arsize,
    output wire [1:0] arburst,
    output reg arvalid, input wire arready,
    input wire [255:0] rdata, input wire [1:0] rresp,
    input wire rlast, rvalid, output wire rready,
    output wire [127:0] command, output wire command_valid,
    input wire command_ready,
    input wire completion_valid, completion_error,
    input wire [7:0] completion_tag,
    output wire completion_ready,
    output reg sync_pulse, fault
);
    reg [127:0] fifo [0:3];
    reg [2:0] rd, wr;
    reg waiting, active;
    reg [15:0] issued;
    wire [LG:0] distance = producer - consumer;
    wire [34:0] limit = {1'b0,base} + (35'd32 << LG);
    wire illegal = base[4:0] != 0 || limit > (35'd1 << 34) ||
                   distance > (1 << LG);
    assign araddr = base + (34'(consumer[LG-1:0]) << 5);
    assign arlen = 0;
    assign arsize = 5;
    assign arburst = 1;
    assign rready = waiting;
    assign command = fifo[rd[1:0]];
    assign command_valid = !reset && !fault && !active && wr != rd;
    assign completion_ready = active;
    always @(posedge clk) begin
        if (reset) begin
            consumer <= 0;
            rd <= 0;
            wr <= 0;
            arvalid <= 0;
            waiting <= 0;
            active <= 0;
            sync_pulse <= 0;
            fault <= 0;
        end else begin
            sync_pulse <= 0;
            if (illegal) fault <= 1;
            if (!fault && !illegal && !arvalid && !waiting && distance != 0 &&
                (wr - rd) != 3'd4) arvalid <= 1;
            if (arvalid && arready) begin
                arvalid <= 0;
                waiting <= 1;
            end
            if (rvalid && rready) begin
                waiting <= !rlast;
                if (!rlast || rresp != 0 || rdata[255:128] != 0) fault <= 1;
                else if (!fault && !illegal) begin
                    fifo[wr[1:0]] <= rdata[127:0];
                    wr <= wr + 1'b1;
                    consumer <= consumer + 1'b1;
                end
            end
            if (command_valid && command_ready) begin
                issued <= command[15:0];
                active <= 1;
                rd <= rd + 1'b1;
            end
            if (completion_valid && completion_ready) begin
                active <= 0;
                if (completion_error || completion_tag != issued[15:8]) fault <= 1;
                else if (issued[7:0] == 5) sync_pulse <= 1;
            end
        end
    end
endmodule
