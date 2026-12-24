// Experimental ADR-0016 selector. Logits arrive in ascending expert ID.
// Stable insertion keeps the earlier ID on a tie, including INT32_MIN.
// Emit selected table indices and checked addresses, one per handshake.
// No top-level opcode or runtime personality is enabled by this block.
module expert_rank #(
    parameter integer N=64, K=4, IW=$clog2(N)
) (
    input wire clk, reset,
    input wire start, output wire ready, output reg error,
    input wire [31:0] base, stride,
    input wire signed [31:0] logit, input wire in_valid, output wire in_ready,
    output wire out_valid, input wire out_ready,
    output wire [IW-1:0] expert, output wire [12:0] exp_bin,
    output wire [31:0] address, output wire last
);
    localparam [1:0] IDLE=0, INPUTS=1, OUTPUTS=2;
    reg [1:0] state;
    reg [31:0] origin, spacing;
    reg [IW-1:0] idx, rank;
    reg signed [31:0] best [0:K-1];
    reg [IW-1:0] ids [0:K-1];
    reg [K-1:0] occupied;
    wire [63:0] extent = {32'd0,base} + {32'd0,stride}*N;
    assign ready = state == IDLE;
    assign in_ready = state == INPUTS;
    assign out_valid = state == OUTPUTS;
    assign expert = ids[rank];
    assign address = origin + spacing * expert;
    assign last = rank == K-1;
    wire signed [32:0] gap = {best[0][31],best[0]} - {best[rank][31],best[rank]};
    wire [32:0] rounded = $unsigned(gap) + 33'd128;
    assign exp_bin = rounded[32:8] > 4096 ? 13'd4096 : rounded[20:8];
    integer j, place;
    always @* begin
        place=K;
        for (j=K-1;j>=0;j=j-1)
            if (!occupied[j] || logit > best[j]) place=j;
    end
    integer k;
    always @(posedge clk) begin
        error <= 0;
        if (reset) state <= IDLE;
        else case (state)
            IDLE: if (start) begin
                if (stride == 0 || base[4:0] != 0 || stride[4:0] != 0 ||
                    extent > 64'h100000000) error <= 1;
                else begin
                    occupied <= 0;
                    idx <= 0;
                    rank <= 0;
                    origin <= base;
                    spacing <= stride;
                    state <= INPUTS;
                end
            end
            INPUTS: if (in_valid) begin
                for (k=K-1;k>0;k=k-1)
                    if (place < k) begin
                        best[k] <= best[k-1];
                        ids[k] <= ids[k-1];
                        occupied[k] <= occupied[k-1];
                    end
                if (place < K) begin
                    best[place] <= logit;
                    ids[place] <= idx;
                    occupied[place] <= 1;
                end
                idx <= idx+1'b1;
                if (idx == N-1) state <= OUTPUTS;
            end
            OUTPUTS: if (out_ready) begin
                if (last) state <= IDLE;
                else rank <= rank+1'b1;
            end
            default: state <= IDLE;
        endcase
    end
endmodule
