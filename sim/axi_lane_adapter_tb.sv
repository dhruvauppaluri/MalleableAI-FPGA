`timescale 1ns/1ps

// axi_lane_adapter: RATIO*256-bit AXI4 compute side to 256-bit AXI3 HBM side.
// Random read bursts (up to 4 KB, never crossing 4 KB) must return the right wide
// beats with RLAST on the last; every narrow burst must be at most 16 beats
// and contiguous. Random writes of up to 16 narrow beats with random word strobes
// must update exactly the strobed words. Random stalls on both sides.
module axi_lane_adapter_tb #(parameter integer RATIO = 2);
    localparam integer NB = 32, WB = NB * RATIO, AB = 34, MEM_WORDS = 1 << 16;
    reg clk = 0;
    always #5 clk = !clk;
    reg reset = 1;

    reg [AB-1:0] s_araddr = 0, s_awaddr = 0;
    reg [7:0] s_arlen = 0, s_awlen = 0;
    reg s_arvalid = 0, s_rready = 0, s_awvalid = 0, s_wvalid = 0, s_wlast = 0, s_bready = 0;
    reg [8*WB-1:0] s_wdata = 0;
    reg [WB-1:0] s_wstrb = 0;
    wire s_arready, s_rlast, s_rvalid, s_awready, s_wready, s_bvalid;
    wire [8*WB-1:0] s_rdata;
    wire [1:0] s_rresp, s_bresp;

    wire [AB-1:0] m_araddr, m_awaddr;
    wire [3:0] m_arlen, m_awlen;
    wire [2:0] m_arsize, m_awsize;
    wire [1:0] m_arburst, m_awburst;
    wire m_arvalid, m_rready, m_awvalid, m_wlast, m_wvalid, m_bready;
    reg m_arready, m_rlast, m_rvalid, m_awready, m_wready, m_bvalid;
    reg [8*NB-1:0] m_rdata;
    wire [8*NB-1:0] m_wdata;
    wire [NB-1:0] m_wstrb;
    reg [1:0] m_rresp = 0, m_bresp = 0;

    axi_lane_adapter #(.NARROW_BYTES(NB), .RATIO(RATIO), .ADDR_BITS(AB)) dut (.*);

    reg [31:0] memory [0:MEM_WORDS-1];
    reg [31:0] lfsr = 32'h7f4a7c15;
    always @(posedge clk) lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};

    // HBM side model: queued AXI3 reads, one write burst at a time.
    reg [AB-1:0] rq_addr [0:15];
    integer rq_len [0:15];
    integer rq_head = 0, rq_tail = 0, rq_count = 0, r_left = 0, w_left = 0;
    reg [AB-1:0] r_addr, w_addr;
    reg aw_got = 0, b_pend = 0;
    integer i;
    always_comb begin
        m_arready = rq_count < 16 && lfsr[0];
        m_rvalid = r_left != 0 && lfsr[2];
        m_rlast = r_left == 1;
        for (i = 0; i < NB / 4; i = i + 1)
            m_rdata[32*i +: 32] = memory[(r_addr >> 2) + i];
        m_awready = !aw_got && !b_pend && lfsr[4];
        m_wready = aw_got && w_left != 0 && lfsr[5];
        m_bvalid = b_pend && lfsr[6];
    end
    always @(posedge clk) begin
        if (m_arvalid && m_arready) begin
            if (m_arlen > 15 || m_arsize != 5 || m_arburst != 1 || m_araddr % NB != 0 ||
                (m_araddr & 4095) + NB * (m_arlen + 1) > 4096)
                $fatal(1, "illegal AXI3 read burst %h len %0d", m_araddr, m_arlen);
            rq_addr[rq_tail] = m_araddr;
            rq_len[rq_tail] = m_arlen + 1;
            rq_tail = (rq_tail + 1) % 16;
            rq_count = rq_count + 1;
        end
        if (m_rvalid && m_rready) begin
            r_left = r_left - 1;
            r_addr = r_addr + NB;
        end
        if (r_left == 0 && rq_count != 0) begin
            r_addr = rq_addr[rq_head];
            r_left = rq_len[rq_head];
            rq_head = (rq_head + 1) % 16;
            rq_count = rq_count - 1;
        end
        if (m_awvalid && m_awready) begin
            if (m_awlen > 15 || m_awaddr % NB != 0) $fatal(1, "illegal AXI3 write burst");
            aw_got = 1;
            w_addr = m_awaddr;
            w_left = m_awlen + 1;
        end
        if (m_wvalid && m_wready) begin
            if (m_wlast != (w_left == 1)) $fatal(1, "AXI3 WLAST mismatch");
            for (i = 0; i < NB / 4; i = i + 1)
                if (m_wstrb[4*i +: 4] == 4'hf)
                    memory[(w_addr >> 2) + i] = m_wdata[32*i +: 32];
            w_addr = w_addr + NB;
            w_left = w_left - 1;
            if (m_wlast) begin
                aw_got = 0;
                b_pend = 1;
            end
        end
        if (m_bvalid && m_bready)
            b_pend = 0;
    end

    task automatic wide_read(input [AB-1:0] a, input integer beats);
        integer got, k, guard;
        begin
            @(negedge clk);
            s_araddr = a; s_arlen = beats - 1; s_arvalid = 1;
            while (!s_arready) @(negedge clk);
            @(negedge clk);
            s_arvalid = 0;
            got = 0;
            guard = 0;
            while (got < beats) begin
                s_rready = lfsr[9];
                @(posedge clk);
                if (s_rvalid && s_rready) begin
                    for (k = 0; k < WB / 4; k = k + 1)
                        if (s_rdata[32*k +: 32] !== memory[(a >> 2) + got * (WB / 4) + k])
                            $fatal(1, "wide beat %0d word %0d mismatch", got, k);
                    if (s_rlast != (got == beats - 1)) $fatal(1, "RLAST at beat %0d of %0d", got, beats);
                    got = got + 1;
                end
                @(negedge clk);
                s_rready = 0;
                guard = guard + 1;
                if (guard > 100000) $fatal(1, "read timeout");
            end
        end
    endtask

    task automatic wide_write(input [AB-1:0] a, input integer beats);
        integer b, k, guard;
        reg [31:0] expect_mem [0:255];
        begin
            for (k = 0; k < beats * (WB / 4); k = k + 1)
                expect_mem[k] = memory[(a >> 2) + k];
            @(negedge clk);
            s_awaddr = a; s_awlen = beats - 1; s_awvalid = 1;
            while (!s_awready) @(negedge clk);
            @(negedge clk);
            s_awvalid = 0;
            for (b = 0; b < beats; b = b + 1) begin
                for (k = 0; k < WB / 4; k = k + 1) begin
                    s_wdata[32*k +: 32] = $urandom;
                    s_wstrb[4*k +: 4] = $urandom % 3 == 0 ? 4'h0 : 4'hf;
                    if (s_wstrb[4*k +: 4] == 4'hf) expect_mem[b * (WB / 4) + k] = s_wdata[32*k +: 32];
                end
                s_wlast = b == beats - 1;
                s_wvalid = 1;
                guard = 0;
                @(posedge clk);
                while (!s_wready) begin @(posedge clk); guard = guard + 1; if (guard > 10000) $fatal(1, "W timeout"); end
                @(negedge clk);
                s_wvalid = 0;
            end
            s_bready = 1;
            while (!s_bvalid) @(negedge clk);
            @(negedge clk);
            s_bready = 0;
            for (k = 0; k < beats * (WB / 4); k = k + 1)
                if (memory[(a >> 2) + k] !== expect_mem[k]) $fatal(1, "write word %0d mismatch", k);
        end
    endtask

    // The next wide data can arrive before its address is accepted.
    // Hold both until the stalled response releases the previous burst.
    task automatic adjacent_writes;
        integer j;
        begin
            @(negedge clk);
            s_awlen=0; s_wlast=1; s_wstrb='1;
            for (j=0; j<2; j=j+1) begin
                s_awaddr=j*WB; s_wdata={WB{8'(j+1)}};
                s_awvalid=1; s_wvalid=1;
                if (j==1) begin
                    repeat (4) begin
                        @(negedge clk);
                        if (m_wvalid || s_wready || s_awready)
                            $fatal(1,"next write leaked before previous B response");
                    end
                    s_bready=1;
                    do @(posedge clk); while (!s_bvalid);
                    @(negedge clk);
                    s_bready=0;
                end
                do @(posedge clk); while (!s_awready);
                @(negedge clk);
                s_awvalid=0;
                do @(posedge clk); while (!s_wready);
                @(negedge clk);
                s_wvalid=0;
            end
            s_bready=1;
            do @(posedge clk); while (!s_bvalid);
            @(negedge clk);
            s_bready=0;
            for (j=0; j<WB/4; j=j+1)
                if (memory[j]!==32'h01010101 || memory[WB/4+j]!==32'h02020202)
                    $fatal(1,"adjacent write payload");
        end
    endtask

    initial #10000000 $fatal(1,"adapter timeout");
    integer t, beats;
    reg [AB-1:0] a;
    initial begin
        for (i = 0; i < MEM_WORDS; i = i + 1) memory[i] = $urandom;
        repeat (3) @(negedge clk);
        reset = 0;
        adjacent_writes();
        for (t = 0; t < 300; t = t + 1) begin
            beats = 1 + $urandom % (4096 / WB);
            a = ($urandom % (MEM_WORDS * 4 - 8192)) & ~(WB - 1);
            if ((a & 4095) + beats * WB > 4096) a = a & ~4095;
            wide_read(a, beats);
            if (t % 3 == 0) begin
                beats = 1 + $urandom % (16 / RATIO);
                wide_write(($urandom % (MEM_WORDS * 4 - 8192)) & ~(WB - 1) & ~4095, beats);
            end
        end
        $display("PASS: axi_lane_adapter %0d-bit AXI4 <-> 256-bit AXI3: 300 random reads (<=16-beat bursts), 100 random strobed writes and adjacent writes under delayed B", 8*WB);
        $finish;
    end
endmodule
