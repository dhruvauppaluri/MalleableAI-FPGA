`timescale 1ns/1ps

// f2_host_bridge and f2_word_bridge against the HBM model. The host side sends
// random bursts with byte strobes, unaligned starts and several bursts in
// flight; the word side sends random 32-bit bursts. A mirror of the memory
// decides what every read must return. +stall=0..2 selects the model's stalls.
module f2_bridges_tb;
    localparam integer WORDS = 1 << 16;
    reg clk = 0;
    always #2 clk = !clk;
    reg reset = 1;
    reg [1:0] stall = 1;
    integer seed = 1;

    // Port 0 host, port 1 words. Neither is tied to a 2 GB region.
    wire [67:0] l_araddr, l_awaddr;
    wire [7:0] arlen, awlen;
    wire [1:0] arvalid, arready, rlast, rvalid, rready, awvalid, awready, wlast, wvalid, wready, bvalid, bready;
    wire [511:0] rdata, wdata;
    wire [63:0] wstrb;
    wire [3:0] rresp, bresp;
    `include "f2_address_map.svh"
    hbm_axi3_model #(.PORTS(2), .WORDS(WORDS)) hbm (
        .clk(clk), .reset(reset), .stall(stall),
        .araddr({f2_physical(l_araddr[67:34]), f2_physical(l_araddr[33:0])}), .arlen(arlen), .arid(2'b00), .rid(), .arvalid(arvalid),
        .arready(arready), .rdata(rdata), .rresp(rresp), .rlast(rlast), .rvalid(rvalid), .rready(rready),
        .awaddr({f2_physical(l_awaddr[67:34]), f2_physical(l_awaddr[33:0])}), .awlen(awlen), .awvalid(awvalid),
        .awready(awready), .wdata(wdata), .wstrb(wstrb), .wlast(wlast), .wvalid(wvalid), .wready(wready),
        .bresp(bresp), .bvalid(bvalid), .bready(bready));

    reg [15:0] h_awid = 0, h_arid = 0;
    reg [63:0] h_awaddr = 0, h_araddr = 0;
    reg [7:0] h_awlen = 0, h_arlen = 0;
    reg h_awvalid = 0, h_wvalid = 0, h_wlast = 0, h_arvalid = 0, h_bready = 0, h_rready = 0;
    reg [511:0] h_wdata = 0;
    reg [63:0] h_wstrb = 0;
    wire h_awready, h_wready, h_bvalid, h_arready, h_rvalid, h_rlast, range_error;
    wire [15:0] h_bid, h_rid;
    wire [1:0] h_bresp, h_rresp;
    wire [511:0] h_rdata;
    f2_host_bridge host (
        .clk(clk), .reset(reset), .range_error(range_error),
        .s_awid(h_awid), .s_awaddr(h_awaddr), .s_awlen(h_awlen), .s_awvalid(h_awvalid), .s_awready(h_awready),
        .s_wdata(h_wdata), .s_wstrb(h_wstrb), .s_wlast(h_wlast), .s_wvalid(h_wvalid), .s_wready(h_wready),
        .s_bid(h_bid), .s_bresp(h_bresp), .s_bvalid(h_bvalid), .s_bready(h_bready),
        .s_arid(h_arid), .s_araddr(h_araddr), .s_arlen(h_arlen), .s_arvalid(h_arvalid), .s_arready(h_arready),
        .s_rid(h_rid), .s_rdata(h_rdata), .s_rresp(h_rresp), .s_rlast(h_rlast), .s_rvalid(h_rvalid), .s_rready(h_rready),
        .m_araddr(l_araddr[33:0]), .m_arlen(arlen[3:0]), .m_arvalid(arvalid[0]), .m_arready(arready[0]),
        .m_rdata(rdata[255:0]), .m_rresp(rresp[1:0]), .m_rlast(rlast[0]), .m_rvalid(rvalid[0]), .m_rready(rready[0]),
        .m_awaddr(l_awaddr[33:0]), .m_awlen(awlen[3:0]), .m_awvalid(awvalid[0]), .m_awready(awready[0]),
        .m_wdata(wdata[255:0]), .m_wstrb(wstrb[31:0]), .m_wlast(wlast[0]), .m_wvalid(wvalid[0]), .m_wready(wready[0]),
        .m_bresp(bresp[1:0]), .m_bvalid(bvalid[0]), .m_bready(bready[0]));

    reg [31:0] c_araddr = 0, c_awaddr = 0, c_wdata = 0;
    reg [7:0] c_arlen = 0, c_awlen = 0;
    reg [3:0] c_wstrb = 0;
    reg c_arvalid = 0, c_rready = 0, c_awvalid = 0, c_wvalid = 0, c_wlast = 0, c_bready = 0;
    wire c_arready, c_rvalid, c_rlast, c_awready, c_wready, c_bvalid;
    wire [31:0] c_rdata;
    wire [1:0] c_rresp, c_bresp;
    f2_word_bridge words (
        .clk(clk), .reset(reset), .s_araddr(c_araddr), .s_arlen(c_arlen), .s_arvalid(c_arvalid), .s_arready(c_arready),
        .s_rdata(c_rdata), .s_rresp(c_rresp), .s_rlast(c_rlast), .s_rvalid(c_rvalid), .s_rready(c_rready),
        .s_awaddr(c_awaddr), .s_awlen(c_awlen), .s_awvalid(c_awvalid), .s_awready(c_awready), .s_wdata(c_wdata),
        .s_wstrb(c_wstrb), .s_wlast(c_wlast), .s_wvalid(c_wvalid), .s_wready(c_wready), .s_bresp(c_bresp),
        .s_bvalid(c_bvalid), .s_bready(c_bready),
        .m_araddr(l_araddr[67:34]), .m_arlen(arlen[7:4]), .m_arvalid(arvalid[1]), .m_arready(arready[1]),
        .m_rdata(rdata[511:256]), .m_rresp(rresp[3:2]), .m_rlast(rlast[1]), .m_rvalid(rvalid[1]), .m_rready(rready[1]),
        .m_awaddr(l_awaddr[67:34]), .m_awlen(awlen[7:4]), .m_awvalid(awvalid[1]), .m_awready(awready[1]),
        .m_wdata(wdata[511:256]), .m_wstrb(wstrb[63:32]), .m_wlast(wlast[1]), .m_wvalid(wvalid[1]), .m_wready(wready[1]),
        .m_bresp(bresp[3:2]), .m_bvalid(bvalid[1]), .m_bready(bready[1]));

    // The host owns the lower half of the memory and the word port the upper half.
    reg [7:0] mirror [0:4*WORDS-1];
    integer i;

    // ----- Host side -----
    reg [15:0] want_bid [0:255];
    reg [1:0] want_bresp [0:255];
    integer b_sent = 0, b_seen = 0;
    always @(negedge clk) h_bready = $urandom % 4 != 0;
    always @(posedge clk) if (!reset && h_bvalid && h_bready) begin
        if (b_seen == b_sent || h_bid !== want_bid[b_seen % 256] || h_bresp !== want_bresp[b_seen % 256])
            $fatal(1, "host write response %0d: id %h resp %b", b_seen, h_bid, h_bresp);
        b_seen = b_seen + 1;
    end
    task automatic host_write(input [63:0] address, input integer beats, input bad);
        integer b, k, base;
        begin
            @(negedge clk);
            h_awaddr = address; h_awlen = beats - 1; h_awid = $urandom; h_awvalid = 1;
            want_bid[b_sent % 256] = h_awid;
            want_bresp[b_sent % 256] = bad ? 2'b10 : 2'b00;
            b_sent = b_sent + 1;
            do @(posedge clk); while (!h_awready);
            @(negedge clk) h_awvalid = 0;
            base = address[17:0] & ~63;
            for (b = 0; b < beats; b = b + 1) begin
                while ($urandom % 4 == 0) @(negedge clk);
                for (k = 0; k < 64; k = k + 1) begin
                    h_wdata[8*k +: 8] = $urandom;
                    h_wstrb[k] = $urandom % 4 != 0 && (b != 0 || k >= address[5:0]);
                    if (h_wstrb[k] && !bad) mirror[base + 64*b + k] = h_wdata[8*k +: 8];
                end
                h_wlast = b == beats - 1;
                h_wvalid = 1;
                do @(posedge clk); while (!h_wready);
                @(negedge clk) h_wvalid = 0;
            end
        end
    endtask
    task automatic host_quiet;
        while (b_seen != b_sent) @(posedge clk);
    endtask
    reg [63:0] rq_address [0:7];
    integer rq_beats [0:7];
    reg [15:0] rq_id [0:7];
    // `count` reads are sent back to back, then checked in order.
    task automatic host_reads(input integer count);
        integer q, b, k, base;
        begin
            for (q = 0; q < count; q = q + 1) begin
                rq_beats[q] = 1 + $urandom % 64;
                rq_address[q] = $urandom % (2*WORDS - 4096);
                if (rq_address[q][11:6] + rq_beats[q] > 64) rq_beats[q] = 64 - rq_address[q][11:6];
                rq_id[q] = $urandom;
            end
            fork
                begin : ask
                    integer s;
                    for (s = 0; s < count; s = s + 1) begin
                        @(negedge clk);
                        h_araddr = rq_address[s]; h_arlen = rq_beats[s] - 1; h_arid = rq_id[s]; h_arvalid = 1;
                        do @(posedge clk); while (!h_arready);
                        @(negedge clk) h_arvalid = 0;
                    end
                end
                for (q = 0; q < count; q = q + 1)
                    for (b = 0; b < rq_beats[q]; b = b + 1) begin
                        do begin
                            @(negedge clk) h_rready = $urandom % 4 != 0;
                            @(posedge clk);
                        end while (!(h_rvalid && h_rready));
                        base = (rq_address[q][17:0] & ~63) + 64*b;
                        if (h_rid !== rq_id[q] || h_rresp !== 0 || h_rlast !== (b == rq_beats[q] - 1))
                            $fatal(1, "host read %0d beat %0d: id %h last %b", q, b, h_rid, h_rlast);
                        for (k = 0; k < 64; k = k + 1)
                            if (h_rdata[8*k +: 8] !== mirror[base + k])
                                $fatal(1, "host read byte %h: %h, expected %h", base + k, h_rdata[8*k +: 8], mirror[base + k]);
                    end
            join
            @(negedge clk) h_rready = 0;
        end
    endtask

    // ----- Word side -----
    task automatic word_write(input [31:0] address, input integer count);
        integer k;
        begin
            @(negedge clk);
            c_awaddr = address; c_awlen = count - 1; c_awvalid = 1;
            do @(posedge clk); while (!c_awready);
            @(negedge clk) c_awvalid = 0;
            for (k = 0; k < count; k = k + 1) begin
                while (stall != 0 && $urandom % 5 == 0) @(negedge clk);
                c_wdata = $urandom; c_wstrb = 4'hf; c_wlast = k == count - 1; c_wvalid = 1;
                {mirror[address+4*k+3], mirror[address+4*k+2], mirror[address+4*k+1], mirror[address+4*k]} = c_wdata;
                do @(posedge clk); while (!c_wready);
                @(negedge clk) c_wvalid = 0;
            end
            c_bready = 1;
            do @(posedge clk); while (!c_bvalid);
            if (c_bresp !== 0) $fatal(1, "word write response");
            @(negedge clk) c_bready = 0;
        end
    endtask
    task automatic word_read(input [31:0] address, input integer count);
        integer k;
        begin
            @(negedge clk);
            c_araddr = address; c_arlen = count - 1; c_arvalid = 1;
            do @(posedge clk); while (!c_arready);
            @(negedge clk) c_arvalid = 0;
            for (k = 0; k < count; k = k + 1) begin
                do begin
                    @(negedge clk) c_rready = stall == 0 || $urandom % 5 != 0;
                    @(posedge clk);
                end while (!(c_rvalid && c_rready));
                if (c_rlast !== (k == count - 1) || c_rresp !== 0 || c_rdata !==
                    {mirror[address+4*k+3], mirror[address+4*k+2], mirror[address+4*k+1], mirror[address+4*k]})
                    $fatal(1, "word read %h word %0d: %h", address, k, c_rdata);
            end
            @(negedge clk) c_rready = 0;
        end
    endtask

    integer range_errors = 0;
    always @(posedge clk) if (range_error === 1) range_errors = range_errors + 1;
    task automatic bad_read;
        begin
            @(negedge clk);
            h_araddr = 64'd1 << 34; h_arlen = 0; h_arid = 16'h55aa; h_arvalid = 1;
            do @(posedge clk); while (!h_arready);
            @(negedge clk) h_arvalid = 0;
            h_rready = 1;
            do @(posedge clk); while (!h_rvalid);
            if (h_rresp !== 2'b10 || h_rid !== 16'h55aa || h_rlast !== 1) $fatal(1, "out-of-range read passed");
            @(negedge clk) h_rready = 0;
        end
    endtask

    initial #40000000 $fatal(1, "bridge timeout");
    integer h, c, n;
    reg [31:0] a, ca;
    integer beats, count;
    initial begin
        void'($value$plusargs("stall=%d", stall));
        for (i = 0; i < WORDS; i = i + 1) begin
            hbm.memory[i] = $urandom;
            {mirror[4*i+3], mirror[4*i+2], mirror[4*i+1], mirror[4*i]} = hbm.memory[i];
        end
        repeat (4) @(negedge clk);
        reset = 0;
        fork
            begin
                for (h = 0; h < 60; h = h + 1) begin
                    // Several writes in flight, then reads that must see them.
                    for (n = 0; n < 6; n = n + 1) begin
                        beats = 1 + $urandom % 64;
                        a = $urandom % (2*WORDS - 4096);
                        if (a[11:6] + beats > 64) beats = 64 - a[11:6];
                        host_write(64'(a), beats, 0);
                    end
                    host_quiet();
                    host_reads(1 + $urandom % 8);
                end
                host_write((64'd1 << 34) + 64'd64, 3, 1);
                host_quiet();
                bad_read();
                host_reads(8);
            end
            for (c = 0; c < 250; c = c + 1) begin
                count = c < 2 ? 256 : 1 + $urandom % 256;
                ca = 2*WORDS + 4 * ($urandom % (WORDS/2 - 1024));
                if (c < 2) ca = 2*WORDS + 4096*c + (c == 0 ? 0 : 1024*4 - 256*4);
                if (ca[11:2] + count > 1024) count = 1024 - ca[11:2];
                word_write(ca, count);
                word_read(ca, count);
                count = 1 + $urandom % 256;
                ca = 2*WORDS + 4 * ($urandom % (WORDS/2 - 1024));
                if (ca[11:2] + count > 1024) count = 1024 - ca[11:2];
                word_read(ca, count);
            end
        join
        if (range_errors != 2) $fatal(1, "%0d range errors", range_errors);
        for (i = 0; i < WORDS; i = i + 1)
            if (hbm.memory[i] !== {mirror[4*i+3], mirror[4*i+2], mirror[4*i+1], mirror[4*i]})
                $fatal(1, "memory word %h differs", 4*i);
        $display("PASS: F2 bridges, stall %0d: %0d host writes, %0d HBM host beats, %0d HBM word beats", stall,
                 b_seen, hbm.read_beats[0] + hbm.write_beats[0], hbm.read_beats[1] + hbm.write_beats[1]);
        $finish;
    end
endmodule
