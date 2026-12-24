`timescale 1ns/1ps

// One HBM port shared by a unit of the design (AXI ID 0) and the weight engine
// (AXI ID 1, reads only, its own pseudo-channel only). The unit goes first: its
// requests are few and somebody waits for each. The ID routes the read data, so
// the two orders are independent. Weight data is always taken.
module hbm_port_share #(
    parameter integer PORT = 0,
    parameter integer UNIT = 1                     // 0: weights only
) (
    input wire clk, reset,
    input wire weight_stop,                        // accept no new weight reads
    output reg weight_open,                        // weight reads are on their way
    output reg weight_error,

    input wire [37:0] a_ar,                        // length, address
    input wire a_arvalid,
    output wire a_arready,
    output wire [258:0] a_r,                       // last, response, data
    output wire a_rvalid,
    input wire a_rready,

    input wire [28:0] b_araddr,                    // in 32-byte beats
    input wire [3:0] b_arlen,
    input wire b_arvalid,
    output wire b_arready,
    output wire [255:0] b_rdata,
    output wire b_rerror, b_rlast, b_rvalid,

    output wire [33:0] m_araddr,
    output wire [3:0] m_arlen,
    output wire m_arid,
    output wire m_arvalid,
    input wire m_arready,
    input wire [255:0] m_rdata,
    input wire [1:0] m_rresp,
    input wire m_rid, m_rlast, m_rvalid,
    output wire m_rready
);
    wire unit = UNIT != 0 && a_arvalid;
    wire weight = b_arvalid && !weight_stop;
    wire ready;
    assign a_arready = UNIT != 0 && ready;
    assign b_arready = ready && !unit && !weight_stop;
    axi_slice #(39) ar (.clk(clk), .reset(reset), .s_valid(unit || weight), .s_ready(ready),
        .s_data(unit ? {1'b0, a_ar} : {1'b1, b_arlen, 5'(PORT), b_araddr[23:0], 5'd0}),
        .m_valid(m_arvalid), .m_ready(m_arready), .m_data({m_arid, m_arlen, m_araddr}));

    wire id, valid;
    wire [258:0] data;
    generate if (UNIT != 0) begin : shared
        axi_slice #(260) r (.clk(clk), .reset(reset), .s_valid(m_rvalid), .s_ready(m_rready),
            .s_data({m_rid, m_rlast, m_rresp, m_rdata}), .m_valid(valid), .m_ready(id || a_rready),
            .m_data({id, data}));
    end else begin : alone
        reg [258:0] data_q;
        reg valid_q;
        always @(posedge clk) begin
            data_q <= {m_rlast, m_rresp, m_rdata};
            valid_q <= !reset && m_rvalid;
        end
        assign m_rready = 1'b1;
        assign id = 1'b1;
        assign valid = valid_q;
        assign data = data_q;
    end endgenerate
    assign a_r = data;
    assign a_rvalid = valid && !id;
    assign {b_rlast, b_rdata} = {data[258], data[255:0]};
    assign b_rerror = data[257:256] != 0;
    assign b_rvalid = valid && id;

    reg [7:0] reads;
    always @(posedge clk) begin
        weight_error <= !reset && b_rvalid && b_rerror;
        if (reset) begin
            reads <= 0;
            weight_open <= 0;
        end else begin
            reads <= reads + 8'(b_arvalid && b_arready) - 8'(b_rvalid && b_rlast);
            weight_open <= reads != 0;
        end
    end
endmodule
