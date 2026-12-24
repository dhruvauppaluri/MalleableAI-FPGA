`timescale 1ns/1ps

// The core's 32-bit AXI4 data port to one 256-bit AXI3 HBM port (ADR-0017).
// HBM takes only full-width beats, so words are gathered into beats with
// strobes on the way out and picked from beats on the way in. One read and one
// write burst are open at a time, which is all the core's word DMA issues.
module f2_word_bridge (
    input wire clk,
    input wire reset,

    input wire [31:0] s_araddr,
    input wire [7:0] s_arlen,
    input wire s_arvalid,
    output wire s_arready,
    output wire [31:0] s_rdata,
    output wire [1:0] s_rresp,
    output wire s_rlast,
    output wire s_rvalid,
    input wire s_rready,
    input wire [31:0] s_awaddr,
    input wire [7:0] s_awlen,
    input wire s_awvalid,
    output wire s_awready,
    input wire [31:0] s_wdata,
    input wire [3:0] s_wstrb,
    input wire s_wlast,
    input wire s_wvalid,
    output wire s_wready,
    output reg [1:0] s_bresp,
    output reg s_bvalid,
    input wire s_bready,

    // Logical addresses; the parent applies the address map.
    output reg [33:0] m_araddr,
    output reg [3:0] m_arlen,
    output reg m_arvalid,
    input wire m_arready,
    input wire [255:0] m_rdata,
    input wire [1:0] m_rresp,
    input wire m_rlast,
    input wire m_rvalid,
    output wire m_rready,
    output reg [33:0] m_awaddr,
    output reg [3:0] m_awlen,
    output reg m_awvalid,
    input wire m_awready,
    output reg [255:0] m_wdata,
    output reg [31:0] m_wstrb,
    output reg m_wlast,
    output reg m_wvalid,
    input wire m_wready,
    input wire [1:0] m_bresp,
    input wire m_bvalid,
    output wire m_bready
);
    // 256-bit beats touched by a burst of len+1 words starting at word `first`.
    function automatic [5:0] beats_of(input [2:0] first, input [7:0] len);
        beats_of = 6'((10'(first) + 10'(len) + 10'd8) >> 3);
    endfunction

    // ----- Read -----
    // The port is shared with the weight engine, so a whole burst (33 beats at
    // most) is buffered: the port never waits for the words to be taken.
    reg r_busy, held_valid;
    reg [255:0] held;
    reg [1:0] held_resp;
    (* ram_style = "distributed" *) reg [257:0] buffer [0:63];
    reg [5:0] buffer_in, buffer_out;
    reg buffer_some;
    wire buffer_take;
    reg [2:0] r_select;
    reg [8:0] r_words;                             // words still to deliver
    reg [5:0] r_beats;                             // beats without an address yet
    reg [33:0] r_address;
    wire [5:0] r_piece = r_beats < 6'd16 ? r_beats : 6'd16;
    assign s_arready = !r_busy;
    assign s_rvalid = held_valid;
    assign s_rdata = held[32*r_select +: 32];
    assign s_rresp = held_resp;
    assign s_rlast = r_words == 9'd1;
    wire r_word = s_rvalid && s_rready;
    wire r_used = r_word && (r_select == 3'd7 || s_rlast);
    assign m_rready = 1'b1;
    assign buffer_take = buffer_some && (!held_valid || r_used);
    wire ar_go = r_beats != 0 && (!m_arvalid || m_arready);
    always @(posedge clk) begin
        if (m_rvalid) buffer[buffer_in] <= {m_rresp, m_rdata};
        if (buffer_take) {held_resp, held} <= buffer[buffer_out];
        if (ar_go) begin
            m_araddr <= r_address;
            m_arlen <= 4'(r_piece - 6'd1);
        end
        if (reset) begin
            r_busy <= 0;
            held_valid <= 0;
            buffer_in <= 0;
            buffer_out <= 0;
            buffer_some <= 0;
            r_beats <= 0;
            r_words <= 0;
            m_arvalid <= 0;
        end else begin
            buffer_in <= buffer_in + 6'(m_rvalid);
            buffer_out <= buffer_out + 6'(buffer_take);
            buffer_some <= m_rvalid || buffer_in != 6'(buffer_out + 6'(buffer_take));
            if (buffer_take) held_valid <= 1;
            else if (r_used) held_valid <= 0;
            if (ar_go) m_arvalid <= 1;
            else if (m_arready) m_arvalid <= 0;
            if (s_arvalid && s_arready) begin
                r_busy <= 1;
                r_select <= s_araddr[4:2];
                r_words <= {1'b0, s_arlen} + 9'd1;
                r_beats <= beats_of(s_araddr[4:2], s_arlen);
                r_address <= {2'd0, s_araddr[31:5], 5'd0};
            end else begin
                if (ar_go) begin
                    r_beats <= r_beats - r_piece;
                    r_address <= r_address + 34'd512;
                end
                if (r_word) begin
                    r_select <= r_select + 1'b1;
                    r_words <= r_words - 1'b1;
                    if (s_rlast) r_busy <= 0;
                end
            end
        end
    end

    // ----- Write -----
    reg w_busy, w_open;                            // burst open; words still expected
    reg [2:0] w_select;
    reg [3:0] w_beat;                              // beat within its AXI3 burst
    reg [5:0] w_beats;                             // beats without an address yet
    reg [2:0] w_responses;
    reg [33:0] w_address;
    wire [5:0] w_piece = w_beats < 6'd16 ? w_beats : 6'd16;
    wire aw_go = w_beats != 0 && (!m_awvalid || m_awready);
    assign s_awready = !w_busy;
    assign s_wready = w_open && (!m_wvalid || m_wready);
    assign m_bready = w_busy && !s_bvalid;
    wire w_word = s_wvalid && s_wready;
    wire w_full = w_word && (w_select == 3'd7 || s_wlast);
    always @(posedge clk) begin
        if (w_word) m_wdata[32*w_select +: 32] <= s_wdata;
        if (w_full) m_wlast <= s_wlast || w_beat == 4'd15;
        if (aw_go) begin
            m_awaddr <= w_address;
            m_awlen <= 4'(w_piece - 6'd1);
        end
        if (reset) begin
            w_busy <= 0;
            w_open <= 0;
            w_beats <= 0;
            m_awvalid <= 0;
            m_wvalid <= 0;
            m_wstrb <= 0;
            s_bvalid <= 0;
        end else begin
            if (m_wvalid && m_wready) begin
                m_wvalid <= 0;
                m_wstrb <= 0;
            end
            if (w_word) m_wstrb[4*w_select +: 4] <= s_wstrb;
            if (w_full) m_wvalid <= 1;
            if (aw_go) m_awvalid <= 1;
            else if (m_awready) m_awvalid <= 0;
            if (s_awvalid && s_awready) begin
                w_busy <= 1;
                w_open <= 1;
                w_select <= s_awaddr[4:2];
                w_beat <= 0;
                w_beats <= beats_of(s_awaddr[4:2], s_awlen);
                w_responses <= 3'((beats_of(s_awaddr[4:2], s_awlen) + 6'd15) >> 4);
                w_address <= {2'd0, s_awaddr[31:5], 5'd0};
                s_bresp <= 0;
            end else begin
                if (aw_go) begin
                    w_beats <= w_beats - w_piece;
                    w_address <= w_address + 34'd512;
                end
                if (w_word) begin
                    w_select <= w_select + 1'b1;
                    if (s_wlast) w_open <= 0;
                end
                if (w_full) w_beat <= w_beat + 1'b1;
                if (m_bvalid && m_bready) begin
                    w_responses <= w_responses - 1'b1;
                    s_bresp <= s_bresp | m_bresp;
                    if (w_responses == 3'd1) s_bvalid <= 1;
                end
                if (s_bvalid && s_bready) begin
                    s_bvalid <= 0;
                    w_busy <= 0;
                end
            end
        end
    end
endmodule
