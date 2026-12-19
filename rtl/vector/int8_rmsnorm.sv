// Regression only. The V2 product top does not instantiate this module.
`timescale 1ns/1ps

// Integer RMSNorm floors x * gain / isqrt(mean(x^2)). gain is Q8 (256=1.0).
module int8_rmsnorm #(
    parameter integer DIM = 8
) (
    input  wire                      clk,
    input  wire                      reset,
    input  wire                      start,
    input  wire [DIM*8-1:0]          x,
    input  wire signed [15:0]        gain,
    output reg                       busy,
    output reg                       done,
    output reg  [DIM*8-1:0]          y
);

integer i;
integer prod;
reg signed [7:0] sample;
reg [31:0] sumsq;
reg [31:0] mean_sq;
reg [15:0] rms;
reg signed [31:0] scaled;
reg signed [31:0] numerator;
reg [1:0] state;
reg [31:0] isqrt_n;
reg [31:0] isqrt_bit;
reg [31:0] isqrt_root;
reg [31:0] isqrt_trial;
reg [DIM*8-1:0] x_hold;
reg signed [15:0] gain_hold;

localparam [1:0] ST_IDLE = 2'd0;
localparam [1:0] ST_LOAD = 2'd1;
localparam [1:0] ST_SQRT = 2'd2;
localparam [1:0] ST_OUT  = 2'd3;

function automatic signed [7:0] sat8;
    input signed [31:0] value;
    begin
        if (value > 32'sd127)
            sat8 = 8'sd127;
        else if (value < -32'sd128)
            sat8 = -8'sd128;
        else
            sat8 = value[7:0];
    end
endfunction

always @(*)
begin
    sumsq = 32'd0;
    for (i = 0; i < DIM; i = i + 1)
    begin
        prod = $signed(x_hold[i*8 +: 8]);
        sumsq = sumsq + prod * prod;
    end
    mean_sq = sumsq / DIM;
end

always @(posedge clk)
begin
    if (reset)
    begin
        busy <= 1'b0;
        done <= 1'b0;
        y <= {DIM*8{1'b0}};
        state <= ST_IDLE;
        rms <= 16'd1;
        x_hold <= {DIM*8{1'b0}};
        gain_hold <= 16'sd256;
        isqrt_n <= 32'd0;
        isqrt_bit <= 32'd0;
        isqrt_root <= 32'd0;
    end
    else
    begin
        done <= 1'b0;
        case (state)
            ST_IDLE:
            begin
                if (start && !busy)
                begin
                    x_hold <= x;
                    gain_hold <= gain;
                    busy <= 1'b1;
                    state <= ST_LOAD;
                end
            end
            ST_LOAD:
            begin
                isqrt_n <= mean_sq;
                isqrt_bit <= 32'h40000000;
                isqrt_root <= 32'd0;
                state <= ST_SQRT;
            end
            ST_SQRT:
            begin
                if (isqrt_bit > isqrt_n)
                    isqrt_bit <= isqrt_bit >> 2;
                else if (isqrt_bit != 32'd0)
                begin
                    isqrt_trial = isqrt_root + isqrt_bit;
                    if (isqrt_n >= isqrt_trial)
                    begin
                        isqrt_n <= isqrt_n - isqrt_trial;
                        isqrt_root <= (isqrt_root >> 1) + isqrt_bit;
                    end
                    else
                        isqrt_root <= isqrt_root >> 1;
                    isqrt_bit <= isqrt_bit >> 2;
                end
                else
                begin
                    rms <= (isqrt_root[15:0] == 16'd0) ? 16'd1 : isqrt_root[15:0];
                    state <= ST_OUT;
                end
            end
            ST_OUT:
            begin
                for (i = 0; i < DIM; i = i + 1)
                begin
                    sample = $signed(x_hold[i*8 +: 8]);
                    numerator = sample * gain_hold;
                    if (numerator < 0)
                        numerator = numerator - $signed({1'b0, rms}) + 32'sd1;
                    scaled = numerator / $signed({1'b0, rms});
                    y[i*8 +: 8] <= sat8(scaled);
                end
                busy <= 1'b0;
                done <= 1'b1;
                state <= ST_IDLE;
            end
            default: state <= ST_IDLE;
        endcase
    end
end

endmodule
