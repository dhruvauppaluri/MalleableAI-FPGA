`timescale 1ns/1ps

// Hardware command transport v1. Descriptors execute in order and completion
// remains valid until accepted. Reset is required after a failed descriptor.
module v2_axi_top #(
    parameter integer LANES = 4,
    parameter integer LOCAL_WORDS = 256
) (
    input wire clk,
    input wire reset,
    input wire command_valid,
    output wire command_ready,
    input wire [127:0] command,
    output reg completion_valid,
    input wire completion_ready,
    output reg completion_error,
    output reg [7:0] completion_tag,

    output wire [31:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen,
    output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,
    output wire m_axi_arvalid,
    input wire m_axi_arready,
    input wire [31:0] m_axi_rdata,
    input wire [1:0] m_axi_rresp,
    input wire m_axi_rlast,
    input wire m_axi_rvalid,
    output wire m_axi_rready,

    output wire [31:0] m_axi_awaddr,
    output wire [7:0] m_axi_awlen,
    output wire [2:0] m_axi_awsize,
    output wire [1:0] m_axi_awburst,
    output wire m_axi_awvalid,
    input wire m_axi_awready,
    output wire [31:0] m_axi_wdata,
    output wire [3:0] m_axi_wstrb,
    output wire m_axi_wlast,
    output wire m_axi_wvalid,
    input wire m_axi_wready,
    input wire [1:0] m_axi_bresp,
    input wire m_axi_bvalid,
    output wire m_axi_bready
);
    localparam [7:0] CONFIG_UPDATE = 1, DMA_LOAD = 2, GEMV = 3,
                     DMA_STORE = 4, SYNC = 5;
    localparam [2:0] IDLE = 0, DMA_WAIT = 1, DOT_START = 2,
                     DOT_TILE = 3, DOT_WAIT = 4;

    reg [2:0] state;
    reg halted;
    reg [15:0] active_lanes;
    reg [31:0] scratch [0:LOCAL_WORDS-1];
    reg [15:0] activation_base, weight_base, output_base;
    reg [15:0] rows, columns, row, column;
    reg [15:0] weight_stride;

    wire [7:0] opcode = command[7:0];
    wire [31:0] external_address = command[47:16];
    wire [15:0] local_base = command[63:48];
    wire [15:0] word_count = command[79:64];
    wire [15:0] gemv_a = command[31:16];
    wire [15:0] gemv_w = command[47:32];
    wire [15:0] gemv_y = command[63:48];
    wire [15:0] gemv_rows = command[79:64];
    wire [15:0] gemv_columns = command[95:80];
    wire [15:0] stride = ({2'b0, gemv_columns} + 18'd3) >> 2;
    wire [31:0] activation_end = {16'b0, gemv_a} + {16'b0, stride};
    wire [31:0] weight_end = {16'b0, gemv_w} + gemv_rows * {16'b0, stride};
    wire [31:0] output_end = {16'b0, gemv_y} + {16'b0, gemv_rows};

    wire config_legal;
    wire [15:0] requested_lanes;
    wire [3:0] requested_tile, requested_mode;
    wire [7:0] requested_columns;
    fabric_config_decode #(.LANES(LANES)) decode (
        .cfg_kind(3'd7), .cfg_addr(16'd0), .cfg_data(external_address),
        .fabric_kind(), .request_legal(config_legal), .lanes(requested_lanes),
        .tile_log2(requested_tile), .exec_mode(requested_mode),
        .columns(requested_columns)
    );

    wire is_dma = opcode == DMA_LOAD || opcode == DMA_STORE;
    wire dma_bounds = ({1'b0, local_base} + {1'b0, word_count}) <= LOCAL_WORDS
                      && command[127:80] == 0;
    wire dma_ready, dma_done, dma_error, local_write;
    wire [15:0] dma_local;
    wire [31:0] local_write_data;
    wire [31:0] local_read_data = scratch[dma_local];
    assign command_ready = state == IDLE && !completion_valid && !halted &&
                           (!is_dma || dma_ready);
    wire dispatch = command_valid && command_ready;

    axi_word_dma dma (
        .clk(clk), .reset(reset), .request_valid(dispatch && is_dma && dma_bounds),
        .request_ready(dma_ready), .request_write(opcode == DMA_STORE),
        .request_address(external_address), .request_local(local_base),
        .request_words(word_count), .completion_valid(dma_done),
        .completion_error(dma_error), .local_address(dma_local),
        .local_write(local_write), .local_write_data(local_write_data),
        .local_read_data(local_read_data),
        .m_axi_araddr(m_axi_araddr),
        .m_axi_arlen(m_axi_arlen),
        .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst),
        .m_axi_arvalid(m_axi_arvalid),
        .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata),
        .m_axi_rresp(m_axi_rresp),
        .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid),
        .m_axi_rready(m_axi_rready),
        .m_axi_awaddr(m_axi_awaddr),
        .m_axi_awlen(m_axi_awlen),
        .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst),
        .m_axi_awvalid(m_axi_awvalid),
        .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata),
        .m_axi_wstrb(m_axi_wstrb),
        .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid),
        .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp),
        .m_axi_bvalid(m_axi_bvalid),
        .m_axi_bready(m_axi_bready)
    );

    reg [8*LANES-1:0] activations, weights;
    wire tile_ready, dot_done, dot_overflow;
    wire signed [31:0] dot_result;
    wire [16:0] next_column = {1'b0, column} + {1'b0, active_lanes};
    wire tile_last = next_column >= {1'b0, columns};
    integer lane, element;
    always @* begin
        activations = 0;
        weights = 0;
        element = 0;
        if (state == DOT_TILE) begin
            for (lane = 0; lane < LANES; lane = lane + 1) begin
                element = column + lane;
                if (lane < active_lanes && element < columns) begin
                    activations[8*lane +: 8] = scratch[activation_base + element / 4][8*(element % 4) +: 8];
                    weights[8*lane +: 8] = scratch[weight_base + element / 4][8*(element % 4) +: 8];
                end
            end
        end
    end

    int8_tiled_accumulator #(.LANES(LANES)) dot (
        .clk(clk), .reset(reset), .start(state == DOT_START),
        .tile_valid(state == DOT_TILE), .tile_ready(tile_ready), .tile_last(tile_last),
        .activations(activations), .weights(weights), .result(dot_result),
        .busy(), .done(dot_done), .overflow(dot_overflow)
    );

    wire gemv_legal = command[127:96] == 0 && gemv_rows != 0 && gemv_columns != 0 &&
                      activation_end <= LOCAL_WORDS && weight_end <= LOCAL_WORDS &&
                      output_end <= LOCAL_WORDS &&
                      (output_end <= gemv_a || gemv_y >= activation_end) &&
                      (output_end <= gemv_w || gemv_y >= weight_end);

    task finish_command;
        input failed;
        begin
            completion_valid <= 1;
            completion_error <= failed;
            halted <= failed;
            state <= IDLE;
        end
    endtask

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            halted <= 0;
            active_lanes <= LANES;
            completion_valid <= 0;
            completion_error <= 0;
            completion_tag <= 0;
            activation_base <= 0;
            weight_base <= 0;
            output_base <= 0;
            rows <= 0;
            columns <= 0;
            row <= 0;
            column <= 0;
            weight_stride <= 0;
        end else begin
            if (completion_valid && completion_ready)
                completion_valid <= 0;
            if (local_write)
                scratch[dma_local] <= local_write_data;
            case (state)
                IDLE: if (dispatch) begin
                    completion_tag <= command[15:8];
                    case (opcode)
                        CONFIG_UPDATE: begin
                            if (config_legal && requested_columns == 1 &&
                                requested_mode == 1 && requested_tile == 0 &&
                                command[127:48] == 0) begin
                                active_lanes <= requested_lanes;
                                finish_command(1'b0);
                            end else
                                finish_command(1'b1);
                        end
                        DMA_LOAD, DMA_STORE: begin
                            if (dma_bounds)
                                state <= DMA_WAIT;
                            else
                                finish_command(1'b1);
                        end
                        GEMV: begin
                            if (gemv_legal) begin
                                activation_base <= gemv_a;
                                weight_base <= gemv_w;
                                output_base <= gemv_y;
                                rows <= gemv_rows;
                                columns <= gemv_columns;
                                weight_stride <= stride;
                                row <= 0;
                                column <= 0;
                                state <= DOT_START;
                            end else
                                finish_command(1'b1);
                        end
                        SYNC: finish_command(command[127:16] != 0);
                        default: finish_command(1'b1);
                    endcase
                end
                DMA_WAIT: if (dma_done)
                    finish_command(dma_error);
                DOT_START: state <= DOT_TILE;
                DOT_TILE: if (tile_ready) begin
                    if (tile_last)
                        state <= DOT_WAIT;
                    else
                        column <= next_column[15:0];
                end
                DOT_WAIT: if (dot_done) begin
                    if (dot_overflow)
                        finish_command(1'b1);
                    else begin
                        scratch[output_base + row] <= dot_result;
                        if (row + 1'b1 == rows)
                            finish_command(1'b0);
                        else begin
                            row <= row + 1'b1;
                            column <= 0;
                            weight_base <= weight_base + weight_stride;
                            state <= DOT_START;
                        end
                    end
                end
                default: finish_command(1'b1);
            endcase
        end
    end
endmodule
