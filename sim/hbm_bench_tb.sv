`timescale 1ns/1ps

// hbm_bench against a lane model (one memory per lane, fixed latency, optional
// rate limit and stalls). Checks integrity (write then verified read, mixed
// random traffic), mismatch and error detection, latency accounting, and prints
// a bandwidth sweep over outstanding depth. Simulation figures describe the
// lane model only; F2 figures come from running the same RTL on the board.
module hbm_bench_tb;
    localparam integer LANES = 4, DB = 32, AB = 34, WORDS = DB / 4;
    localparam integer LAT = 20, REGION_LOG2 = 16, MEM_WORDS = (1 << REGION_LOG2) / 4;
    reg clk = 0;
    always #5 clk = !clk;
    reg reset = 1;
    reg start = 0;
    reg [LANES-1:0] lane_mask = {LANES{1'b1}};
    reg [1:0] mode = 0;
    reg pattern = 0, verify = 0;
    reg [8:0] burst_beats = 16;
    reg [7:0] outstanding = 8;
    reg [31:0] bursts = 64;
    reg [5:0] region_log2 = REGION_LOG2;
    wire busy, done;
    reg [1:0] result_lane = 0;
    reg [2:0] result_index = 0;
    wire [63:0] result_value;
    wire [LANES*AB-1:0] m_axi_araddr, m_axi_awaddr;
    wire [LANES*8-1:0] m_axi_arlen, m_axi_awlen;
    wire [LANES*3-1:0] m_axi_arsize, m_axi_awsize;
    wire [LANES*2-1:0] m_axi_arburst, m_axi_awburst;
    wire [LANES-1:0] m_axi_arvalid, m_axi_rready, m_axi_awvalid, m_axi_wlast, m_axi_wvalid, m_axi_bready;
    reg [LANES-1:0] m_axi_arready, m_axi_rlast, m_axi_rvalid, m_axi_awready, m_axi_wready, m_axi_bvalid;
    reg [LANES*8*DB-1:0] m_axi_rdata;
    wire [LANES*8*DB-1:0] m_axi_wdata;
    wire [LANES*DB-1:0] m_axi_wstrb;
    reg [LANES*2-1:0] m_axi_rresp, m_axi_bresp;

    hbm_bench #(.LANES(LANES), .DATA_BYTES(DB), .ADDR_BITS(AB), .MAX_BURST(16), .MAX_OUTSTANDING(32)) dut (.*);

    reg [31:0] mem [0:LANES-1][0:MEM_WORDS-1];
    integer cycle = 0;
    always @(posedge clk) cycle <= cycle + 1;
    integer rate = 1, fault_lane = -1;
    reg [AB-1:0] qa [0:LANES-1][0:63];
    integer qn [0:LANES-1][0:63], qr [0:LANES-1][0:63];
    integer qh [0:LANES-1], qt [0:LANES-1], qc [0:LANES-1], rleft [0:LANES-1];
    reg [AB-1:0] raddr [0:LANES-1], waddr [0:LANES-1];
    reg awgot [0:LANES-1], bpend [0:LANES-1];
    integer l, w;
    always_comb begin
        for (l = 0; l < LANES; l = l + 1) begin
            m_axi_arready[l] = qc[l] < 64;
            m_axi_rvalid[l] = rleft[l] != 0 && cycle % rate == 0;
            m_axi_rlast[l] = rleft[l] == 1;
            m_axi_rresp[2*l +: 2] = l == fault_lane ? 2'b10 : 2'b00;
            for (w = 0; w < WORDS; w = w + 1)
                m_axi_rdata[l*8*DB + 32*w +: 32] = mem[l][((raddr[l] >> 2) + w) % MEM_WORDS];
            m_axi_awready[l] = !awgot[l] && !bpend[l];
            m_axi_wready[l] = awgot[l];
            m_axi_bvalid[l] = bpend[l];
            m_axi_bresp[2*l +: 2] = 2'b00;
        end
    end
    always @(posedge clk) begin
        for (l = 0; l < LANES; l = l + 1) begin
            if (reset) begin
                qh[l] = 0; qt[l] = 0; qc[l] = 0; rleft[l] = 0; awgot[l] = 0; bpend[l] = 0;
            end else begin
                if (m_axi_arvalid[l] && m_axi_arready[l]) begin
                    if ((m_axi_araddr[l*AB +: AB] & 4095) + DB * (m_axi_arlen[8*l +: 8] + 1) > 4096 ||
                        m_axi_araddr[l*AB +: AB] >= (1 << REGION_LOG2))
                        $fatal(1, "bench read burst out of region or across 4 KB");
                    qa[l][qt[l]] = m_axi_araddr[l*AB +: AB];
                    qn[l][qt[l]] = m_axi_arlen[8*l +: 8] + 1;
                    qr[l][qt[l]] = cycle + LAT;
                    qt[l] = (qt[l] + 1) % 64;
                    qc[l] = qc[l] + 1;
                end
                if (m_axi_rvalid[l] && m_axi_rready[l]) begin
                    rleft[l] = rleft[l] - 1;
                    raddr[l] = raddr[l] + DB;
                end
                if (rleft[l] == 0 && qc[l] != 0 && cycle >= qr[l][qh[l]]) begin
                    raddr[l] = qa[l][qh[l]];
                    rleft[l] = qn[l][qh[l]];
                    qh[l] = (qh[l] + 1) % 64;
                    qc[l] = qc[l] - 1;
                end
                if (m_axi_awvalid[l] && m_axi_awready[l]) begin
                    awgot[l] = 1;
                    waddr[l] = m_axi_awaddr[l*AB +: AB];
                end
                if (m_axi_wvalid[l] && m_axi_wready[l]) begin
                    for (w = 0; w < WORDS; w = w + 1)
                        mem[l][((waddr[l] >> 2) + w) % MEM_WORDS] = m_axi_wdata[l*8*DB + 32*w +: 32];
                    waddr[l] = waddr[l] + DB;
                    if (m_axi_wlast[l]) begin
                        awgot[l] = 0;
                        bpend[l] = 1;
                    end
                end
                if (m_axi_bvalid[l] && m_axi_bready[l])
                    bpend[l] = 0;
            end
        end
    end

    function automatic [63:0] res(input integer lane_id, input integer index);
        res = dut.results[lane_id][index];
    endfunction

    task automatic run(input [1:0] m, input p, input v, input integer beats, input integer depth,
                       input integer n);
        begin
            @(negedge clk);
            mode = m; pattern = p; verify = v; burst_beats = beats; outstanding = depth; bursts = n;
            start = 1;
            @(negedge clk);
            start = 0;
            while (!done) @(negedge clk);
        end
    endtask

    integer k, depth, total_beats;
    real bw;
    initial begin
        for (l = 0; l < LANES; l = l + 1)
            for (k = 0; k < MEM_WORDS; k = k + 1)
                mem[l][k] = 32'hdeadbeef;
        repeat (3) @(negedge clk);
        reset = 0;
        // Integrity: sequential write pass, verified read pass.
        run(2'd1, 0, 0, 16, 8, 64);
        for (l = 0; l < LANES; l = l + 1)
            if (res(l, 1) != 64 * 16 || res(l, 7) != 0) $fatal(1, "write pass lane %0d", l);
        run(2'd0, 0, 1, 16, 8, 64);
        for (l = 0; l < LANES; l = l + 1) begin
            if (res(l, 0) != 64 * 16 || res(l, 6) != 0 || res(l, 7) != 0)
                $fatal(1, "read pass lane %0d beats %0d mismatches %0d", l, res(l, 0), res(l, 6));
            if (res(l, 3) < LAT || res(l, 5) < res(l, 3)) $fatal(1, "latency accounting lane %0d", l);
        end
        // The result port reads the same registers.
        result_lane = 3;
        result_index = 0;
        #1 if (result_value != 64 * 16) $fatal(1, "result port");
        // Mixed random traffic verifies.
        run(2'd2, 1, 1, 8, 4, 100);
        for (l = 0; l < LANES; l = l + 1)
            if (res(l, 6) != 0 || res(l, 0) != 800 || res(l, 1) != 800) $fatal(1, "mixed lane %0d mism %0d rd %0d wr %0d err %0d", l, res(l,6), res(l,0), res(l,1), res(l,7));
        // A corrupted word is detected.
        run(2'd1, 0, 0, 16, 8, 4);
        mem[2][37] = ~mem[2][37];
        run(2'd0, 0, 1, 16, 8, 4);
        if (res(2, 6) != 1 || res(1, 6) != 0) $fatal(1, "corruption not detected exactly once");
        // A bus error is counted.
        fault_lane = 1;
        run(2'd0, 0, 0, 16, 8, 2);
        if (res(1, 7) != 32 || res(0, 7) != 0) $fatal(1, "bus errors not counted");
        fault_lane = -1;
        // Bandwidth sweep (lane model: latency LAT, one beat per cycle).
        for (depth = 1; depth <= 32; depth = depth * 2) begin
            run(2'd0, 0, 0, 16, depth, 128);
            total_beats = 0;
            for (l = 0; l < LANES; l = l + 1) total_beats = total_beats + res(l, 0);
            bw = 1.0 * res(0, 0) / res(0, 2);
            $display("SWEEP outstanding=%0d burst=16 beats/cycle/lane=%0.3f mean_latency=%0d",
                     depth, bw, res(0, 4) / 128);
        end
        $display("PASS: hbm_bench %0d lanes: write/verify, mixed random, corruption and bus-error detection, latency accounting", LANES);
        $finish;
    end
endmodule
