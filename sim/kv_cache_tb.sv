`timescale 1ns/1ps
module kv_cache_tb;
localparam integer DIM = 8;
localparam integer MAX_SEQ = 8;
reg clk, reset, cfg_strobe, wr_en, rd_start, rd_ready;
reg [DIM*8-1:0] wr_k, wr_v;
wire wr_ready, rd_valid, rd_last, empty;
wire [DIM*8-1:0] rd_k, rd_v;
wire [15:0] seq_len;
integer t, i, errors, seen;

kv_cache #(.DIM(DIM), .MAX_SEQ(MAX_SEQ)) dut (
    .clk(clk), .reset(reset), .cfg_strobe(cfg_strobe),
    .wr_en(wr_en), .wr_k(wr_k), .wr_v(wr_v), .wr_ready(wr_ready),
    .rd_start(rd_start), .rd_ready(rd_ready), .rd_valid(rd_valid),
    .rd_last(rd_last), .rd_k(rd_k), .rd_v(rd_v), .seq_len(seq_len), .empty(empty)
);

always #5 clk = ~clk;

initial
begin
    clk = 0;
    reset = 1;
    cfg_strobe = 0;
    wr_en = 0;
    rd_start = 0;
    rd_ready = 0;
    wr_k = 0;
    wr_v = 0;
    errors = 0;
    seen = 0;
    repeat (4) @(posedge clk);
    reset = 0;
    @(posedge clk);

    for (t = 0; t < 4; t = t + 1)
    begin
        wr_k = 0;
        wr_v = 0;
        for (i = 0; i < DIM; i = i + 1)
        begin
            wr_k[i*8 +: 8] = t + 1;
            wr_v[i*8 +: 8] = -(t + 1);
        end
        @(negedge clk);
        if (!wr_ready) $fatal(1, "not ready to write t=%0d seq=%0d", t, seq_len);
        wr_en = 1;
        @(negedge clk);
        wr_en = 0;
    end
    @(posedge clk);
    if (seq_len !== 16'd4) $fatal(1, "seq after writes=%0d", seq_len);

    @(negedge clk);
    cfg_strobe = 1;
    @(negedge clk);
    cfg_strobe = 0;
    if (seq_len !== 16'd4) $fatal(1, "config strobe cleared KV seq=%0d", seq_len);

    @(negedge clk);
    rd_ready = 1;
    rd_start = 1;
    @(posedge clk);
    #1;
    if (!rd_valid) $fatal(1, "no first KV beat");
    if ($signed(rd_k[7:0]) !== 1) begin
        $display("ERROR k got=%0d exp=1", $signed(rd_k[7:0])); errors = errors + 1;
    end
    seen = 1;
    @(negedge clk);
    rd_start = 0;
    repeat (8)
    begin
        @(posedge clk);
        #1;
        if (rd_valid)
        begin
            if ($signed(rd_k[7:0]) !== (seen + 1))
            begin
                $display("ERROR k got=%0d exp=%0d", $signed(rd_k[7:0]), seen + 1);
                errors = errors + 1;
            end
            if ($signed(rd_v[7:0]) !== -(seen + 1))
            begin
                $display("ERROR v got=%0d", $signed(rd_v[7:0]));
                errors = errors + 1;
            end
            if ((seen == 3) !== rd_last)
            begin
                $display("ERROR last seen=%0d last=%0d", seen, rd_last);
                errors = errors + 1;
            end
            seen = seen + 1;
        end
    end
    if (seen !== 4) $fatal(1, "saw %0d tokens", seen);
    if (seq_len !== 16'd4) $fatal(1, "seq after read=%0d", seq_len);
    if (errors) $fatal(1, "FAIL kv_cache errors=%0d", errors);
    $display("PASS: kv cache persist across config strobe");
    $finish;
end
endmodule
