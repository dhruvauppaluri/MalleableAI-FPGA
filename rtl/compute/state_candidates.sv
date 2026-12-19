// Standalone ADR-0015 experiments. Host controls commit or rollback.
// Inputs are held while busy. No STATE opcode is exposed on the top.
module conv3_candidate(
    input wire signed [31:0] oldest, previous, sample, tap0, tap1, tap2,
    output wire signed [31:0] result, output wire overflow
);
    wire signed [65:0] sum = oldest*tap0 + previous*tap1 + sample*tap2;
    wire signed [65:0] mag = sum < 0 ? -sum : sum;
    wire signed [65:0] rounded = (mag + 66'sd536870912) >>> 30;
    wire signed [65:0] restored = sum < 0 ? -rounded : rounded;
    assign overflow = restored[65:31] != {35{restored[31]}};
    assign result = restored[31:0];
endmodule

// One value column. A head uses the same q, k, beta and decay for all
// columns. Input and output slots are K signed words, dimension zero low.
// F=16 uses 32-bit slots, F=30 uses 64-bit slots. Intermediate width
// covers the wide products for the normalized fixture and K <= 256.
module delta_column #(parameter integer K=8, F=16, SW=(F==16?32:64)) (
    input wire clk, reset, start,
    input wire [K*32-1:0] query, key,
    input wire signed [31:0] value,
    input wire [31:0] decay, beta,
    input wire [K*SW-1:0] slot,
    output reg [K*SW-1:0] shadow,
    output reg signed [31:0] result,
    output reg done, error, output wire busy
);
    localparam [2:0] IDLE=0, DECAY=1, PREDICT=2, CORRECT=3, UPDATE=4, OUTPUT_DOT=5;
    reg [2:0] state;
    reg [$clog2(K)-1:0] i;
    reg signed [127:0] acc, delta;
    wire signed [31:0] q = query[i*32 +: 32];
    wire signed [31:0] k = key[i*32 +: 32];
    wire signed [SW-1:0] old = slot[i*SW +: SW];
    wire signed [SW-1:0] current = shadow[i*SW +: SW];
    function automatic signed [127:0] rounded(input signed [127:0] x, input integer bits);
        reg signed [127:0] magnitude;
        begin
            magnitude = ((x<0 ? -x : x) + (128'sd1 <<< (bits-1))) >>> bits;
            rounded = x<0 ? -magnitude : magnitude;
        end
    endfunction
    wire signed [127:0] decayed = rounded(old * $signed({1'b0,decay}),30);
    wire signed [127:0] prediction = acc + k * current;
    wire signed [127:0] difference = (128'($signed(value)) <<< (F-16)) - rounded(acc,16);
    wire signed [127:0] change = rounded(k*delta,16);
    wire signed [127:0] updated = current + change;
    wire signed [127:0] dot = acc + q * current;
    wire signed [127:0] output_q16 = rounded(dot,F);
    assign busy = state != IDLE;
    always @(posedge clk) begin
        done <= 0;
        error <= 0;
        if(reset) state <= IDLE;
        else case(state)
            IDLE: if(start) begin
                if (decay > (1<<30) || beta > (1<<30)) begin
                    error <= 1;
                    done <= 1;
                end else begin
                    i <= 0;
                    acc <= 0;
                    state <= DECAY;
                end
            end
            DECAY: begin
                if (q < -65536 || q > 65536 || k < -65536 || k > 65536) begin
                    error <= 1;
                    done <= 1;
                    state <= IDLE;
                end else begin
                    shadow[i*SW +: SW] <= decayed[SW-1:0];
                    i <= i+1'b1;
                    if(i==K-1) begin
                        i <= 0;
                        state <= PREDICT;
                    end
                end
            end
            PREDICT: begin
                acc <= prediction;
                i <= i+1'b1;
                if(i==K-1) state <= CORRECT;
            end
            CORRECT: begin
                delta <= rounded(difference * $signed({1'b0,beta}),30);
                i <= 0;
                acc <= 0;
                state <= UPDATE;
            end
            UPDATE: begin
                if(updated[127:SW-1] != {(129-SW){updated[SW-1]}}) begin
                    error <= 1;
                    done <= 1;
                    state <= IDLE;
                end else begin
                    shadow[i*SW +: SW] <= updated[SW-1:0];
                    i <= i+1'b1;
                    if(i==K-1) begin
                        i <= 0;
                        state <= OUTPUT_DOT;
                    end
                end
            end
            OUTPUT_DOT: begin
                acc <= dot;
                i <= i+1'b1;
                if(i==K-1) begin
                    result <= output_q16[31:0];
                    error <= output_q16[127:31] != {97{output_q16[31]}};
                    done <= 1;
                    state <= IDLE;
                end
            end
            default: state <= IDLE;
        endcase
    end
endmodule
