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
    reg waiting;
    // One foreground and one background command may finish in either
    // order. A SYNC drains both slots before it can be issued.
    reg [1:0] occupied;
    reg [7:0] tag0, tag1;
    reg fence;
    wire match0=occupied[0] && completion_tag==tag0;
    wire match1=occupied[1] && completion_tag==tag1;
    wire duplicate=(occupied[0] && command[15:8]==tag0) ||
                   (occupied[1] && command[15:8]==tag1);
    wire is_sync=command[7:0]==5;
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
    // A fetched slot is registered and checked first, then stored a cycle later.
    reg fetched, fetched_bad;
    reg [127:0] fetched_command;
    wire bad_fetch=fetched && fetched_bad;
    wire bad_response=completion_valid && (completion_error || !(match0 || match1));
    wire stopping=reset || fault || illegal || bad_fetch || bad_response;
    assign command_valid = !stopping && !fence && wr!=rd &&
                           occupied!=3 && !duplicate && (!is_sync || occupied==0);
    assign completion_ready = !reset;
    always @(posedge clk) begin
        if (reset) begin
            consumer <= 0;
            rd <= 0;
            wr <= 0;
            arvalid <= 0;
            waiting <= 0;
            occupied <= 0;
            fence <= 0;
            sync_pulse <= 0;
            fault <= 0;
            fetched <= 0;
        end else begin
            sync_pulse <= 0;
            if (illegal || bad_fetch || bad_response) fault <= 1;
            if (!stopping && !arvalid && !waiting && !fetched && distance != 0 &&
                (wr - rd) != 3'd4) arvalid <= 1;
            if (arvalid && arready) begin
                arvalid <= 0;
                waiting <= 1;
            end
            fetched <= rvalid && rready;
            fetched_bad <= !rlast || rresp!=0 || rdata[255:128]!=0;
            fetched_command <= rdata[127:0];
            if (rvalid && rready) waiting <= !rlast;
            if (fetched && !stopping) begin
                fifo[wr[1:0]] <= fetched_command;
                wr <= wr + 1'b1;
                consumer <= consumer + 1'b1;
            end
            if (command_valid && command_ready) begin
                if (!occupied[0]) begin
                    tag0<=command[15:8];
                    occupied[0]<=1;
                end else begin
                    tag1<=command[15:8];
                    occupied[1]<=1;
                end
                fence<=is_sync;
                rd <= rd + 1'b1;
            end
            if (completion_valid && completion_ready) begin
                if (match0) occupied[0]<=0;
                if (match1) occupied[1]<=0;
                if (fence) begin
                    fence<=0;
                    if (!stopping) sync_pulse<=1;
                end
            end
        end
    end
endmodule
