    // Dedicated 256-bit HBM model. A 64-entry ring forces repeated wrap.
    wire [33:0] ring_addr;
    wire [6:0] ring_head;
    reg [6:0] ring_tail;
    wire ring_arvalid, ring_ready, ring_fault, ring_pulse, ring_valid, ring_ack;
    wire [127:0] ring_word;
    reg ring_rvalid;
    reg [255:0] ring_data;
    integer ring_sent, ring_syncs;
    wire ring_accept = cycle % 5 != 0;
    command_ring #(.LG(6)) reader (
        .clk(clk), .reset(reset), .base(34'h100000000), .producer(ring_tail),
        .consumer(ring_head), .araddr(ring_addr), .arvalid(ring_arvalid),
        .arready(ring_accept), .arlen(), .arsize(), .arburst(),
        .rdata(ring_data), .rvalid(ring_rvalid), .rready(ring_ready),
        .rlast(1'b1), .rresp(2'b0), .command(ring_word), .command_valid(ring_valid),
        .command_ready(command_ready), .completion_valid(completion_valid),
        .completion_error(completion_error), .completion_tag(completion_tag),
        .completion_ready(ring_ack), .fault(ring_fault), .sync_pulse(ring_pulse));
    always @(posedge clk) begin
        if (reset) begin
            ring_sent <= 0;
            ring_syncs <= 0;
            ring_tail <= 0;
            ring_rvalid <= 0;
        end else begin
            if (ring_fault) $fatal(1, "command ring fault");
            if (ring_pulse) ring_syncs <= ring_syncs + 1;
            if ((ring_tail - ring_head) == 0 && ring_sent < decoder_sizes[0])
                ring_tail <= ring_tail + 7'((decoder_sizes[0]-ring_sent > 64) ? 64 : decoder_sizes[0]-ring_sent);
            if (ring_rvalid && ring_ready) ring_rvalid <= 0;
            if (ring_arvalid && ring_accept) begin
                if (ring_addr != 34'h100000000 + 32 * (ring_sent % 64) ||
                    ring_sent >= decoder_sizes[0]) $fatal(1, "ring cursor");
                ring_data <= {128'b0,decoder_program[ring_sent]};
                ring_sent <= ring_sent + 1;
                ring_rvalid <= 1;
            end
        end
    end
