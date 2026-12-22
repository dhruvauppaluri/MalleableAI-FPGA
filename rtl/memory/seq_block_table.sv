`timescale 1ns/1ps
// Sequence zero uses the legacy contiguous layout. IDs 1..2^SID reserve
// physical block IDs from a host-seeded FIFO. All layers use the same
// logical-to-physical permutation within their own per-head regions.
module seq_block_table #(
    parameter integer SID=2, PID=7
)(
    input wire clk, reset, start,
    input wire [127:0] command,
    output wire legal, active,
    output reg done,
    input wire [7:0] query_sequence,
    output wire opened,
    output wire [PID:0] reserved, extent,
    output wire destination_live,
    output wire [PID:0] destination_length, destination_extent,
    input wire [SID-1:0] lookup,
    input wire [PID-1:0] logical_block,
    output wire [PID-1:0] physical_block,
    // First block of a sequence, for prefetch hints.
    input wire [SID-1:0] first_lookup,
    output wire [PID-1:0] first_block
);
    localparam integer S=1<<SID, P=1<<PID;
    localparam [7:0] SEED=25, OPEN=26, CLOSE=27;
    reg [PID-1:0] physical [0:S*P-1];
    reg [PID-1:0] free_ids [0:P-1];
    reg [P-1:0] seeded;
    reg [S-1:0] live;
    reg [PID:0] length [0:S-1], span [0:S-1];
    reg [PID:0] available, left;
    reg [PID-1:0] head, tail, cursor;
    reg [SID-1:0] owner;
    reg closing;
    wire [7:0] op=command[7:0], id=command[23:16];
    wire [15:0] block_id=command[31:16], count=command[39:24];
    wire [SID-1:0] index=SID'(id-1'b1);
    wire [SID-1:0] query=SID'(query_sequence-1'b1);
    wire [PID-1:0] next_id=free_ids[head];
    wire [PID:0] next_extent={1'b0,next_id}+1'b1;
    assign legal=left==0 && (op==SEED ?
        command[127:32]==0 && 32'(block_id)<P && !seeded[block_id[PID-1:0]] :
        id!=0 && 32'(id)<=S &&
        ((op==OPEN && command[127:40]==0 && !live[index] && count!=0 && count<=16'(available)) ||
         (op==CLOSE && command[127:24]==0 && live[index])));
    assign opened=query_sequence!=0 && 32'(query_sequence)<=S && live[query];
    wire [SID-1:0] destination=SID'(command[39:32]-1'b1);
    assign destination_live=command[39:32]!=0 && 32'(command[39:32])<=S && live[destination];
    assign destination_length=length[destination];
    assign destination_extent=span[destination];
    assign reserved=length[query];
    assign extent=span[query];
    assign active=|live || left!=0;
    assign physical_block=physical[{lookup,logical_block}];
    assign first_block=physical[{first_lookup,{PID{1'b0}}}];

    always @(posedge clk) begin
        if (reset) begin
            seeded<=0; live<=0; available<=0; left<=0;
            head<=0; tail<=0; done<=0; closing<=0;
            owner<=0; cursor<=0;
        end else begin
            done<=0;
            if (start && legal) begin
                if (op==SEED) begin
                    seeded[block_id[PID-1:0]]<=1;
                    free_ids[tail]<=block_id[PID-1:0];
                    tail<=tail+1'b1;
                    available<=available+1'b1;
                    done<=1;
                end else begin
                    owner<=index;
                    cursor<=0;
                    closing<=op==CLOSE;
                    left<=op==CLOSE ? length[index] : count[PID:0];
                    if (op==OPEN) begin
                        length[index]<=count[PID:0];
                        span[index]<=0;
                    end
                end
            end else if (left!=0) begin
                if (closing) begin
                    free_ids[tail]<=physical[{owner,cursor}];
                    tail<=tail+1'b1;
                    available<=available+1'b1;
                end else begin
                    physical[{owner,cursor}]<=next_id;
                    head<=head+1'b1;
                    available<=available-1'b1;
                    if (span[owner]<next_extent) span[owner]<=next_extent;
                end
                cursor<=cursor+1'b1;
                left<=left-1'b1;
                if (left==1) begin
                    live[owner]<=!closing;
                    done<=1;
                end
            end
        end
    end
endmodule
