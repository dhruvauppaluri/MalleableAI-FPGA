`timescale 1ns/1ps

// Runtime fabric configuration: lane updates at layer boundaries must keep
// ping-pong activations, descriptors, and numeric results intact.
module malleable_runtime_config_tb;

localparam integer LANES = 4;
localparam integer MAX_LAYERS = 4;
localparam integer MAX_DIM = 16;
localparam integer WEIGHT_DEPTH = 1024;
localparam integer PARAM_DEPTH = 64;

localparam [2:0] CFG_DESCRIPTOR = 3'd0;
localparam [2:0] CFG_INPUT      = 3'd1;
localparam [2:0] CFG_WEIGHT     = 3'd2;
localparam [2:0] CFG_BIAS       = 3'd3;
localparam [2:0] CFG_MULTIPLIER = 3'd4;
localparam [2:0] CFG_SHIFT      = 3'd5;
localparam [2:0] CFG_LANES      = 3'd6;
localparam [2:0] CFG_FABRIC     = 3'd7;

reg clk;
reg reset;
reg cfg_valid;
wire cfg_ready;
reg [2:0] cfg_kind;
reg [15:0] cfg_addr;
reg [31:0] cfg_data;
reg start;
wire busy;
wire done;
wire overflow_error;
wire config_error;
reg result_read_en;
reg [15:0] result_read_addr;
wire signed [7:0] result_read_data;
wire result_read_valid;
wire [15:0] result_count;
wire [63:0] cycles, tiles, useful_macs, compute_cycles, controller_cycles;
wire [63:0] configuration_writes, result_reads, config_transitions;
wire [15:0] committed_active_lanes;
wire pending_config;

integer errors;
integer timeout;
integer acc;
integer expected_hidden0;
integer expected_hidden1;
integer expected_out;
integer observed0;
integer observed1;
integer seen_first_layer;
integer seen_second_layer;
integer first_layer_lanes;
integer second_layer_lanes;
integer captured_hidden;
integer captured_hidden_after;

malleable_accelerator_top #(
    .LANES(LANES),
    .MAX_LAYERS(MAX_LAYERS),
    .MAX_DIM(MAX_DIM),
    .WEIGHT_DEPTH(WEIGHT_DEPTH),
    .PARAM_DEPTH(PARAM_DEPTH)
) dut (
    .clk(clk),
    .reset(reset),
    .cfg_valid(cfg_valid),
    .cfg_ready(cfg_ready),
    .cfg_kind(cfg_kind),
    .cfg_addr(cfg_addr),
    .cfg_data(cfg_data),
    .start(start),
    .busy(busy),
    .done(done),
    .overflow_error(overflow_error),
    .config_error(config_error),
    .result_read_en(result_read_en),
    .result_read_addr(result_read_addr),
    .result_read_data(result_read_data),
    .result_read_valid(result_read_valid),
    .result_count(result_count),
    .cycles(cycles),
    .tiles(tiles),
    .useful_macs(useful_macs),
    .compute_cycles(compute_cycles),
    .controller_cycles(controller_cycles),
    .configuration_writes(configuration_writes),
    .result_reads(result_reads),
    .committed_active_lanes(committed_active_lanes),
    .pending_config(pending_config),
    .config_transitions(config_transitions)
);

always #5 clk = ~clk;

function integer requantize;
    input integer accumulator_value;
    input integer bias_value;
    input integer multiplier_value;
    input integer shift_value;
    reg signed [63:0] product_value;
    reg        [63:0] magnitude_value;
    reg signed [63:0] rounded_value;
    begin
        product_value = (accumulator_value + bias_value) * multiplier_value;
        if (product_value < 0)
            magnitude_value = -product_value;
        else
            magnitude_value = product_value;
        if (shift_value == 0)
            rounded_value = magnitude_value;
        else
            rounded_value =
                (magnitude_value + (64'd1 << (shift_value - 1))) >> shift_value;
        if (product_value < 0)
            rounded_value = -rounded_value;
        if (rounded_value > 127)
            requantize = 127;
        else if (rounded_value < -128)
            requantize = -128;
        else
            requantize = rounded_value;
    end
endfunction

task idle_write;
    input [2:0] write_kind;
    input integer write_addr;
    input signed [31:0] write_data;
    begin
        @(negedge clk);
        if (!cfg_ready)
        begin
            $display("ERROR: idle configuration interface was not ready");
            errors = errors + 1;
        end
        cfg_kind  = write_kind;
        cfg_addr  = write_addr[15:0];
        cfg_data  = write_data;
        cfg_valid = 1'b1;
        @(negedge clk);
        cfg_valid = 1'b0;
    end
endtask

task runtime_write;
    input [2:0] write_kind;
    input integer write_addr;
    input signed [31:0] write_data;
    begin
        cfg_kind  = write_kind;
        cfg_addr  = write_addr[15:0];
        cfg_data  = write_data;
        @(negedge clk);
        timeout = 0;
        while (!cfg_ready && timeout < 1000)
        begin
            @(negedge clk);
            timeout = timeout + 1;
        end
        if (!cfg_ready)
        begin
            $display("ERROR: runtime fabric write never became ready");
            errors = errors + 1;
        end
        cfg_valid = 1'b1;
        @(negedge clk);
        cfg_valid = 1'b0;
    end
endtask

task pulse_start;
    begin
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
    end
endtask

task wait_for_done;
    begin
        timeout = 0;
        while (!done && timeout < 20000)
        begin
            @(negedge clk);
            timeout = timeout + 1;
        end
        if (timeout >= 20000)
        begin
            $display("ERROR: accelerator timed out");
            errors = errors + 1;
        end
    end
endtask

task read_result;
    input integer read_index;
    output integer value;
    begin
        @(negedge clk);
        result_read_addr = read_index[15:0];
        result_read_en   = 1'b1;
        @(posedge clk);
        #1;
        if (!result_read_valid)
        begin
            $display("ERROR: result %0d was not marked valid", read_index);
            errors = errors + 1;
            value = 0;
        end
        else
            value = result_read_data;
        @(negedge clk);
        result_read_en = 1'b0;
    end
endtask

task load_two_layer_fixture;
    begin
        idle_write(CFG_DESCRIPTOR, 0, 2);
        idle_write(CFG_DESCRIPTOR, 1, 4);
        idle_write(CFG_DESCRIPTOR, 2, 2);
        idle_write(CFG_DESCRIPTOR, 3, 0);
        idle_write(CFG_DESCRIPTOR, 4, 0);
        idle_write(CFG_DESCRIPTOR, 5, 0);
        idle_write(CFG_DESCRIPTOR, 9, 2);
        idle_write(CFG_DESCRIPTOR, 10, 1);
        idle_write(CFG_DESCRIPTOR, 11, 8);
        idle_write(CFG_DESCRIPTOR, 12, 2);
        idle_write(CFG_DESCRIPTOR, 13, 0);

        idle_write(CFG_INPUT, 0, 3);
        idle_write(CFG_INPUT, 1, -2);
        idle_write(CFG_INPUT, 2, 1);
        idle_write(CFG_INPUT, 3, 4);

        idle_write(CFG_WEIGHT, 0, 1);
        idle_write(CFG_WEIGHT, 1, 2);
        idle_write(CFG_WEIGHT, 2, -1);
        idle_write(CFG_WEIGHT, 3, 0);
        idle_write(CFG_WEIGHT, 4, 3);
        idle_write(CFG_WEIGHT, 5, -2);
        idle_write(CFG_WEIGHT, 6, 1);
        idle_write(CFG_WEIGHT, 7, -1);

        idle_write(CFG_BIAS, 0, 1);
        idle_write(CFG_BIAS, 1, -1);
        idle_write(CFG_MULTIPLIER, 0, 1);
        idle_write(CFG_MULTIPLIER, 1, 1);
        idle_write(CFG_SHIFT, 0, 0);
        idle_write(CFG_SHIFT, 1, 0);

        idle_write(CFG_WEIGHT, 8, 2);
        idle_write(CFG_WEIGHT, 9, -3);
        idle_write(CFG_BIAS, 2, 5);
        idle_write(CFG_MULTIPLIER, 2, 1);
        idle_write(CFG_SHIFT, 2, 0);
    end
endtask

initial
begin
    clk = 0;
    reset = 1;
    cfg_valid = 0;
    cfg_kind = 0;
    cfg_addr = 0;
    cfg_data = 0;
    start = 0;
    result_read_en = 0;
    result_read_addr = 0;
    errors = 0;

    acc = 3*1 + (-2)*2 + 1*(-1) + 4*0;
    expected_hidden0 = requantize(acc, 1, 1, 0);
    acc = 3*3 + (-2)*(-2) + 1*1 + 4*(-1);
    expected_hidden1 = requantize(acc, -1, 1, 0);
    acc = expected_hidden0*2 + expected_hidden1*(-3);
    expected_out = requantize(acc, 5, 1, 0);

    repeat (2) @(posedge clk);
    reset = 0;

    load_two_layer_fixture();
    idle_write(CFG_LANES, 0, 4);
    pulse_start();
    wait_for_done();
    if (config_error || overflow_error)
    begin
        $display("ERROR: baseline two-layer run failed");
        errors = errors + 1;
    end
    read_result(0, observed0);
    if (observed0 !== expected_out)
    begin
        $display("ERROR: baseline result expected=%0d observed=%0d", expected_out, observed0);
        errors = errors + 1;
    end

    reset = 1;
    repeat (2) @(posedge clk);
    reset = 0;

    load_two_layer_fixture();
    idle_write(CFG_FABRIC, 0, 4);
    seen_first_layer = 0;
    seen_second_layer = 0;
    first_layer_lanes = 0;
    second_layer_lanes = 0;
    captured_hidden = 32'hdead;
    fork
        begin
            pulse_start();
            timeout = 0;
            while (!busy && timeout < 20)
            begin
                @(negedge clk);
                timeout = timeout + 1;
            end
            runtime_write(CFG_LANES, 0, 1);
            if (!pending_config)
            begin
                $display("ERROR: busy lane write did not become pending");
                errors = errors + 1;
            end
            if (committed_active_lanes != 16'd4)
            begin
                $display("ERROR: pending write committed mid-layer");
                errors = errors + 1;
            end
            cfg_kind = CFG_DESCRIPTOR;
            cfg_addr = 0;
            cfg_data = 1;
            @(negedge clk);
            if (cfg_ready)
            begin
                $display("ERROR: descriptor writes were ready while busy");
                errors = errors + 1;
            end
            cfg_valid = 1'b1;
            @(negedge clk);
            cfg_valid = 1'b0;
            runtime_write(CFG_LANES, 0, 0);
            if (!config_error)
            begin
                $display("ERROR: illegal busy lane write was accepted");
                errors = errors + 1;
            end
            if (committed_active_lanes != 16'd4)
            begin
                $display("ERROR: illegal busy write mutated committed lanes");
                errors = errors + 1;
            end
            wait_for_done();
        end
        begin
            while (!done)
            begin
                @(posedge clk);
                #1;
                if (busy && dut.layer_index == 0)
                begin
                    seen_first_layer = 1;
                    first_layer_lanes = committed_active_lanes;
                end
                if (busy && dut.layer_index == 1)
                begin
                    if (!seen_second_layer)
                        captured_hidden = dut.activation_bank_b[0];
                    seen_second_layer = 1;
                    second_layer_lanes = committed_active_lanes;
                end
            end
        end
    join

    if (!seen_first_layer || !seen_second_layer)
    begin
        $display("ERROR: did not observe both layers");
        errors = errors + 1;
    end
    if (first_layer_lanes != 4)
    begin
        $display("ERROR: first layer used %0d lanes", first_layer_lanes);
        errors = errors + 1;
    end
    if (second_layer_lanes != 1)
    begin
        $display("ERROR: second layer used %0d lanes after boundary commit", second_layer_lanes);
        errors = errors + 1;
    end
    if (config_transitions != 64'd1)
    begin
        $display("ERROR: expected one in-flight transition, got %0d", config_transitions);
        errors = errors + 1;
    end
    if (pending_config)
    begin
        $display("ERROR: pending config stuck after boundary commit");
        errors = errors + 1;
    end
    captured_hidden_after = dut.activation_bank_b[0];
    if (captured_hidden !== captured_hidden_after)
    begin
        $display("ERROR: layer-boundary lane commit mutated stored activations");
        errors = errors + 1;
    end
    read_result(0, observed1);
    if (observed1 !== expected_out)
    begin
        $display("ERROR: runtime-reconfigured result expected=%0d observed=%0d", expected_out, observed1);
        errors = errors + 1;
    end

    idle_write(CFG_FABRIC, 0, 32'h02000004);
    if (!config_error)
    begin
        $display("ERROR: reserved fabric bits were accepted");
        errors = errors + 1;
    end
    if (committed_active_lanes != 16'd1)
        $fatal(1, "rejected idle fabric write erased the committed lane count");
    idle_write(CFG_FABRIC, 0, 32'h00002104);
    if (!config_error)
    begin
        $display("ERROR: illegal exec_mode was accepted");
        errors = errors + 1;
    end

    reset = 1;
    repeat (2) @(posedge clk);
    reset = 0;
    idle_write(CFG_FABRIC, 0, 4);
    if (config_error || dut.committed_tile_width != 16'd4)
    begin
        $display("ERROR: default tile width should equal lanes");
        errors = errors + 1;
    end
    idle_write(CFG_FABRIC, 0, 32'h00000104);
    if (config_error || dut.committed_tile_width != 16'd2)
    begin
        $display("ERROR: tile_log2=1 should cap width at 2, width=%0d err=%0d",
                 dut.committed_tile_width, config_error);
        errors = errors + 1;
    end

    if (errors == 0)
        $display("PASS: runtime fabric lane commits preserve state and numeric results");
    else
        $fatal(1, "FAIL: runtime fabric errors=%0d", errors);

    $finish;
end

endmodule
