// Exact shared-divisor unsigned vector pipeline. Input numerators already
// include rounding bias. Hold a configured reciprocal until the pipe drains.
// Load only on cfg_ready. A zero divisor invalidates the prior configuration.
module reciprocal_vector #(
    parameter integer NW=64, DW=32, QB=32, LANES=4
) (
    input wire clk, reset, flush,
    input wire cfg_valid, output wire cfg_ready,
    input wire [DW-1:0] divisor, output reg cfg_error,
    input wire in_valid, output wire in_ready,
    input wire [LANES*NW-1:0] num,
    output wire out_valid,
    output wire [LANES*QB-1:0] quotient,
    output wire [LANES-1:0] overflow
);
    reg [DW-1:0] den;
    reg [NW:0] reciprocal;
    reg configured;
    reg [2:0] pipe_valid;
    wire busy, done, bad;
    wire [NW:0] inverse;
    assign cfg_ready = !busy && !done && pipe_valid == 0 && !reset && !flush;
    assign in_ready = configured && !cfg_valid && !reset && !flush;
    assign out_valid = pipe_valid[2] && !flush && !reset;
    div_seq #(.NW(NW+1),.DW(DW),.QB(NW+1)) setup (
        .clk(clk),.reset(reset),.start(cfg_valid && cfg_ready && divisor != 0),
        .num({1'b1,{NW{1'b0}}}),.den(divisor),.busy(busy),.done(done),
        .quotient(inverse),.overflow(bad));
    always @(posedge clk) begin
        cfg_error <= 0;
        if (reset) configured <= 0;
        else if (cfg_valid && cfg_ready) begin
            den <= divisor;
            configured <= 0;
            cfg_error <= divisor == 0;
        end else if (done) begin
            reciprocal <= inverse;
            configured <= !bad;
            cfg_error <= bad;
        end
        if (reset || flush) pipe_valid <= 0;
        else pipe_valid <= {pipe_valid[1:0], in_valid && in_ready};
    end
    genvar k;
    generate for (k=0;k<LANES;k=k+1) begin : lane
        reg [NW-1:0] n, estimate;
        reg [2*NW:0] product;
        reg [NW+DW-1:0] residual;
        reg [NW:0] corrected;
        always @(posedge clk) begin
            if (in_valid && in_ready) begin
                n <= num[k*NW +: NW];
                product <= num[k*NW +: NW] * reciprocal;
            end
            if (pipe_valid[0]) begin
                estimate <= product[2*NW-1:NW];
                residual <= {{DW{1'b0}},n} - product[2*NW-1:NW] * den;
            end
            if (pipe_valid[1])
                corrected <= {1'b0,estimate} + (residual >= den);
        end
        assign overflow[k] = |corrected[NW:QB];
        assign quotient[k*QB +: QB] = overflow[k] ? {QB{1'b1}} : corrected[QB-1:0];
    end endgenerate
endmodule
