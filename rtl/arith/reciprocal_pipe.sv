`timescale 1ns/1ps
// One exact unsigned division per cycle, including changing denominators.
// For D=den/2^bits in [1/2,1), x is a lower bound on 1/D in Q1.F.
// Seed at the upper endpoint of each bucket. Rounding D*x up and the
// Newton update down preserves the lower bound. See the arithmetic contract.
module reciprocal_pipe #(
    parameter integer NW=64, DW=32, QB=32, SIDE=1, LANES=1
) (
    input wire clk, reset, flush, in_valid,
    input wire [NW*LANES-1:0] num,
    input wire [DW-1:0] den,
    input wire [SIDE-1:0] in_side,
    output wire out_valid,
    output wire [LANES-1:0] overflow,
    output wire [LANES-1:0] past_word,             // QB > 32: a signed 32-bit word of in_side's sign cannot hold it
    output wire [QB*LANES-1:0] quotient,
    output wire [SIDE-1:0] out_side
);
    localparam integer F=QB+4, W=F+1, B=$clog2(DW+1);
    localparam integer ITER=QB<=7 ? 0 : QB<=17 ? 2 : 3;
    // Every wide product has two result registers, so it can use the pipeline
    // registers inside its DSP blocks.
    // SENT is the stage at which every lane holds its own copy of the reciprocal: the
    // lanes lie far apart, and one register cannot feed all their multipliers in time.
    // The copy takes two registers, the second of them for the inputs of the DSP blocks.
    localparam integer STEP=5, LAST=1+STEP*ITER, SENT=LAST+2, END_STAGE=SENT+7;
    initial if (DW<9 || QB<7 || QB>33 || NW<=QB || NW>DW+QB)
        $fatal(1,"unsupported reciprocal geometry");

    function automatic [B-1:0] bit_count(input [DW-1:0] value);
        integer i;
        begin
            bit_count=0;
            for (i=0;i<DW;i=i+1)
                if (value[i]) bit_count=B'(i+1);
        end
    endfunction
    wire [B-1:0] bits=bit_count(den);
    reg [DW-1:0] normalized [0:LAST];
    reg [W-1:0] x [0:LAST];
    reg [B-1:0] shift [0:SENT+2];
    reg [DW-1:0] d [0:SENT+5];
    reg [SIDE-1:0] tag [0:END_STAGE];
    reg [END_STAGE:0] valid;
    wire [W-1:0] seed [0:255];
    genvar g;
    generate for (g=0;g<256;g=g+1) begin: rom
        // Elaboration constants only. The leading normalized bit is implicit.
        assign seed[g]=W'((64'd1 << (F+9))/(257+g));
    end endgenerate

    integer k;
    always @(posedge clk) begin
        if (reset || flush) valid<=0;
        else valid<={valid[END_STAGE-1:0],in_valid};
        tag[0]<=in_side;
        d[0]<=den;
        shift[0]<=bits;
        normalized[0]<=den << (B'(DW)-bits);
        x[1]<=seed[normalized[0][DW-2 -: 8]];
        for (k=1;k<=END_STAGE;k=k+1) tag[k]<=tag[k-1];
        for (k=1;k<=SENT+5;k=k+1) begin
            d[k]<=d[k-1];
        end
        for (k=1;k<=SENT+2;k=k+1) shift[k]<=shift[k-1];
        for (k=1;k<=LAST;k=k+1) normalized[k]<=normalized[k-1];
    end
    // Five stages per iteration: D*x (two), the factor 2 - D*x, the update (two).
    generate for (g=1;g<LAST;g=g+STEP) begin: refine
        reg [W+DW-1:0] dx_m, dx;
        reg [W-1:0] factor;
        reg [2*W-1:0] updated;
        always @(posedge clk) begin
            dx_m<=normalized[g]*x[g];
            dx<=dx_m;
            factor<= -dx[DW +: W] - W'(|dx[DW-1:0]);
            x[g+1]<=x[g];
            x[g+2]<=x[g+1];
            x[g+3]<=x[g+2];
            updated<=x[g+3]*factor;
            x[g+5]<=updated[F +: W];
        end
    end endgenerate

    // One seed and refinement path serves all adjacent numerators.
    generate for (g=0;g<LANES;g=g+1) begin: correct
        wire [NW-1:0] numerator=num[g*NW +: NW];
        reg [NW-1:0] n [0:SENT+5];
        (* keep = "true" *) reg [W-1:0] mine;
        reg [W-1:0] factor;
        reg [END_STAGE:0] saturated;
        reg [NW+W-1:0] product_m, product;
        reg [QB-1:0] estimate, delayed1, delayed2, delayed3, answer;
        reg [DW+QB-1:0] consumed_m, consumed;
        reg one_more;
        integer j;
        always @(posedge clk) begin
            saturated<={saturated[END_STAGE-1:0],(numerator >> QB) >= NW'(den)};
            n[0]<=numerator;
            for (j=1;j<=SENT+5;j=j+1) n[j]<=n[j-1];
            mine<=x[LAST];
            factor<=mine;
            product_m<=n[SENT]*factor;
            product<=product_m;
            estimate<=QB'((product >> F) >> shift[SENT+2]);
            consumed_m<=estimate*d[SENT+3];
            consumed<=consumed_m;
            one_more<=((DW+QB)'(n[SENT+5])-consumed)>=(DW+QB)'(d[SENT+5]);
            delayed1<=estimate;
            delayed2<=delayed1;
            delayed3<=delayed2;
            answer<=delayed3+QB'(one_more);
        end
        assign overflow[g]=saturated[END_STAGE];
        // Compared beside the last addition, once for each value of one_more, so that the
        // flag leaves a register and not a comparator behind `answer`.
        if (QB>32 && SIDE>=LANES) begin: word
            localparam [QB-1:0] TOP=QB'(64'd1 << 31);
            reg past_as_is, past_plus_one, past;
            wire negative=tag[END_STAGE-2][g];
            always @(posedge clk) begin
                past_as_is<=delayed2>=TOP+QB'(negative);
                past_plus_one<=delayed2>=(negative ? TOP : TOP-1'b1);
                past<=saturated[END_STAGE-1] || (one_more ? past_plus_one : past_as_is);
            end
            assign past_word[g]=past;
        end else begin: no_word
            assign past_word[g]=1'b0;
        end
        assign quotient[g*QB +: QB]=overflow[g] ? {QB{1'b1}} : answer;
    end endgenerate
    assign out_valid=valid[END_STAGE];
    assign out_side=tag[END_STAGE];
endmodule
