BUILD_DIR := build
IVERILOG ?= iverilog
VVP ?= vvp
VERILATOR ?= verilator
YOSYS ?= yosys
PYTHON ?= python3
CHECK_RTL = $(PYTHON) sim/checked_rtl.py

ACCELERATOR_RTL := \
	rtl/int8_dot_product.sv \
	rtl/int8_tiled_accumulator.sv \
	rtl/int8_postprocess.sv \
	rtl/controller/fabric_config.sv \
	rtl/malleable_accelerator_top.sv

V2_AXI_RTL := rtl/arith/reciprocal_pipe.sv rtl/arith/div_seq.sv rtl/memory/scratch_mem.sv rtl/memory/axi_stream_reader.sv rtl/memory/hbm_striped_reader.sv rtl/memory/hbm_lane_fabric.sv rtl/memory/axi_slice.sv rtl/memory/seq_block_table.sv rtl/memory/seq_state_engine.sv rtl/compute/stream_gemv.sv rtl/compute/wide_gemv.sv rtl/int8_dot_product.sv rtl/int8_tiled_accumulator.sv rtl/int8_postprocess.sv \
	rtl/controller/fabric_config.sv rtl/memory/axi_word_dma.sv rtl/controller/v2_axi_top.sv \
	rtl/controller/v2_transformer_ops.sv rtl/controller/v2_scaled_ops.sv rtl/attention/kv8_unit.sv rtl/controller/vector_side.sv rtl/attention/streaming_attention.sv \
	rtl/vector/int8_residual.sv rtl/vector/int8_swiglu.sv rtl/vector/int8_rope.sv

.PHONY: all test test-rtl test-v2-arith test-v2-axi test-v2-decoder test-v2-checkpoint test-v2-checkpoint-quality test-v2-scaled-requantize test-host lint synth synth-v2-axi formal-v2-dma verify verify-llm ui clean release-tiny release-check full-release-check verify-evidence

all: verify

test: test-rtl test-host

test-host:
	$(PYTHON) -m unittest discover -s tests -v

test-rtl: test-v2-axi test-v2-decoder test-v2-scaled-requantize test-v2-scaled-decoder test-v2-arith test-v2-product test-scratch-mem test-v2-ultra test-seq-state test-v2-seq test-v2-hbm test-v2-wide-heads \
	$(BUILD_DIR)/int8_mac_tb.out \
	$(BUILD_DIR)/int8_dot_product_tb.out \
	$(BUILD_DIR)/int8_tiled_accumulator_tb.out \
	$(BUILD_DIR)/int8_postprocess_tb.out \
	$(BUILD_DIR)/malleable_accelerator_top_tb.out \
	$(BUILD_DIR)/malleable_runtime_config_tb.out \
	$(BUILD_DIR)/pingpong_scratchpad_tb.out \
	$(BUILD_DIR)/perf_counters_tb.out \
	$(BUILD_DIR)/scheduler_lut_tb.out \
	$(BUILD_DIR)/int8_residual_tb.out \
	$(BUILD_DIR)/int8_rope_tb.out \
	$(BUILD_DIR)/int8_rmsnorm_tb.out \
	$(BUILD_DIR)/streaming_attention_tb.out \
	$(BUILD_DIR)/dma_overlap_tb.out \
	$(BUILD_DIR)/block_scale_acc_tb.out \
	$(BUILD_DIR)/int8_swiglu_tb.out \
	$(BUILD_DIR)/kv_cache_tb.out \
	$(BUILD_DIR)/int4_unpack_tb.out
	$(VVP) $(BUILD_DIR)/int8_mac_tb.out
	$(VVP) $(BUILD_DIR)/int8_dot_product_tb.out
	$(VVP) $(BUILD_DIR)/int8_tiled_accumulator_tb.out
	$(VVP) $(BUILD_DIR)/int8_postprocess_tb.out
	$(VVP) $(BUILD_DIR)/malleable_accelerator_top_tb.out
	$(VVP) $(BUILD_DIR)/malleable_runtime_config_tb.out
	$(VVP) $(BUILD_DIR)/pingpong_scratchpad_tb.out
	$(VVP) $(BUILD_DIR)/perf_counters_tb.out
	$(VVP) $(BUILD_DIR)/scheduler_lut_tb.out
	$(VVP) $(BUILD_DIR)/int8_residual_tb.out
	$(VVP) $(BUILD_DIR)/int8_rope_tb.out
	$(VVP) $(BUILD_DIR)/int8_rmsnorm_tb.out
	$(VVP) $(BUILD_DIR)/streaming_attention_tb.out
	$(VVP) $(BUILD_DIR)/dma_overlap_tb.out
	$(VVP) $(BUILD_DIR)/block_scale_acc_tb.out
	$(VVP) $(BUILD_DIR)/int8_swiglu_tb.out
	$(VVP) $(BUILD_DIR)/kv_cache_tb.out
	$(VVP) $(BUILD_DIR)/int4_unpack_tb.out

test-v2-axi: $(BUILD_DIR)/v2_axi_top_tb.out $(BUILD_DIR)/v2_axi_fixture.hex
	$(VVP) $(BUILD_DIR)/v2_axi_top_tb.out +fixture=$(BUILD_DIR)/v2_axi_fixture.hex

test-v2-decoder: $(BUILD_DIR)/v2_decoder_tb.out $(BUILD_DIR)/v2_decoder_head8_tb.out
	PYTHONPATH=. $(PYTHON) sim/v2_decoder_fixture.py $(BUILD_DIR)/v2_decoder_fixture
	$(VVP) $< +decoder=$(BUILD_DIR)/v2_decoder_fixture
	PYTHONPATH=. $(PYTHON) sim/v2_decoder_fixture.py $(BUILD_DIR)/v2_decoder_reconfigure --reconfigure --weight-policy prefetch
	$(VVP) $< +decoder=$(BUILD_DIR)/v2_decoder_reconfigure +stall_mode=3 +replay_epochs
	PYTHONPATH=. $(PYTHON) sim/v2_decoder_fixture.py $(BUILD_DIR)/v2_decoder_head8 --head-dim 8 --width 32
	$(VVP) $(BUILD_DIR)/v2_decoder_head8_tb.out +decoder=$(BUILD_DIR)/v2_decoder_head8

$(BUILD_DIR)/v2_decoder_head8_tb.out: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s v2_axi_top_tb -P v2_axi_top_tb.HEAD_DIM=8 -P v2_axi_top_tb.SCRATCH_WORDS=2048 -o $@ $^

$(BUILD_DIR)/v2_decoder_tb.out: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s v2_axi_top_tb -P v2_axi_top_tb.SCRATCH_WORDS=2048 -o $@ $^

# A passing RTL smoke test alone does not satisfy checkpoint quality.
test-v2-checkpoint-quality:
	@test -n "$(CHECKPOINT)" -a -n "$(TOKENIZER)" || (echo 'Set CHECKPOINT and TOKENIZER to the pinned Stories260K files'; exit 2)
	PYTHONPATH=.:$$PYTHONPATH $(PYTHON) sim/validate_v2_checkpoint.py "$(CHECKPOINT)" "$(TOKENIZER)" --require-pass

test-v2-checkpoint: $(BUILD_DIR)/v2_checkpoint_tb.out
	@test -n "$(CHECKPOINT)" || (echo 'Set CHECKPOINT to the pinned Stories260K binary'; exit 2)
	PYTHONPATH=. $(PYTHON) sim/v2_decoder_fixture.py $(BUILD_DIR)/v2_checkpoint_fixture --checkpoint "$(CHECKPOINT)" --decode-steps 1 --measure
	$(VVP) $< +decoder=$(BUILD_DIR)/v2_checkpoint_fixture +stall_mode=0

$(BUILD_DIR)/v2_checkpoint_tb.out: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s v2_axi_top_tb -P v2_axi_top_tb.HEAD_DIM=8 -P v2_axi_top_tb.SCRATCH_WORDS=32768 -P v2_axi_top_tb.AXI_WORDS=131072 -P v2_axi_top_tb.WATCHDOG_NS=20000000 -o $@ $^

$(BUILD_DIR)/v2_axi_top_tb.out: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s v2_axi_top_tb -o $@ $^

$(BUILD_DIR)/v2_axi_fixture.hex: sim/v2_axi_fixture.py compiler/codegen.py compiler/fabric.py compiler/frontend.py compiler/graph.py compiler/isa.py | $(BUILD_DIR)
	PYTHONPATH=. $(PYTHON) $< > $@.tmp && mv $@.tmp $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/int8_mac_tb.out: rtl/int8_mac.sv sim/int8_mac_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_mac_tb -o $@ $^

$(BUILD_DIR)/int8_dot_product_tb.out: rtl/int8_dot_product.sv sim/int8_dot_product_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_dot_product_tb -o $@ $^

$(BUILD_DIR)/int8_tiled_accumulator_tb.out: rtl/int8_dot_product.sv rtl/int8_tiled_accumulator.sv sim/int8_tiled_accumulator_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_tiled_accumulator_tb -o $@ $^

$(BUILD_DIR)/int8_postprocess_tb.out: rtl/int8_postprocess.sv sim/int8_postprocess_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_postprocess_tb -o $@ $^

$(BUILD_DIR)/malleable_accelerator_top_tb.out: $(ACCELERATOR_RTL) sim/malleable_accelerator_top_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s malleable_accelerator_top_tb -o $@ $^

$(BUILD_DIR)/malleable_runtime_config_tb.out: $(ACCELERATOR_RTL) sim/malleable_runtime_config_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s malleable_runtime_config_tb -o $@ $^

$(BUILD_DIR)/pingpong_scratchpad_tb.out: rtl/memory/pingpong_scratchpad.sv sim/pingpong_scratchpad_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s pingpong_scratchpad_tb -o $@ $^

$(BUILD_DIR)/perf_counters_tb.out: rtl/telemetry/perf_counters.sv sim/perf_counters_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s perf_counters_tb -o $@ $^

$(BUILD_DIR)/scheduler_lut_tb.out: rtl/controller/scheduler_lut.sv sim/scheduler_lut_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s scheduler_lut_tb -o $@ $^

$(BUILD_DIR)/int8_residual_tb.out: rtl/vector/int8_residual.sv sim/int8_residual_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_residual_tb -o $@ $^

$(BUILD_DIR)/int8_rope_tb.out: rtl/vector/int8_rope.sv sim/int8_rope_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_rope_tb -o $@ $^

$(BUILD_DIR)/int8_rmsnorm_tb.out: rtl/vector/int8_rmsnorm.sv sim/int8_rmsnorm_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_rmsnorm_tb -o $@ $^

$(BUILD_DIR)/streaming_attention_tb.out: rtl/attention/streaming_attention.sv sim/streaming_attention_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s streaming_attention_tb -o $@ $^

$(BUILD_DIR)/dma_overlap_tb.out: rtl/memory/dma_overlap.sv sim/dma_overlap_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s dma_overlap_tb -o $@ $^

$(BUILD_DIR)/block_scale_acc_tb.out: rtl/quantization/block_scale_acc.sv sim/block_scale_acc_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s block_scale_acc_tb -o $@ $^

$(BUILD_DIR)/int8_swiglu_tb.out: rtl/vector/int8_swiglu.sv sim/int8_swiglu_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int8_swiglu_tb -o $@ $^

$(BUILD_DIR)/kv_cache_tb.out: rtl/memory/kv_cache.sv sim/kv_cache_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s kv_cache_tb -o $@ $^

$(BUILD_DIR)/int4_unpack_tb.out: rtl/quantization/int4_unpack.sv sim/int4_unpack_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s int4_unpack_tb -o $@ $^

lint:
	$(VERILATOR) --lint-only --Wall -Wno-fatal --top-module int8_mac rtl/int8_mac.sv
	@for lanes in 1 2 4 8; do \
		$(VERILATOR) --lint-only --Wall -Wno-fatal \
		-Wno-WIDTH -Wno-BLKSEQ -Wno-UNUSEDSIGNAL -GLANES=$$lanes \
		--top-module malleable_accelerator_top $(ACCELERATOR_RTL) || exit 1; \
	done

synth: | $(BUILD_DIR)
	@for lanes in 1 2 4 8; do \
		$(YOSYS) -q -l $(BUILD_DIR)/synthesis-$$lanes.log -p \
		"read_verilog -sv $(ACCELERATOR_RTL); chparam -set LANES $$lanes malleable_accelerator_top; synth -top malleable_accelerator_top -run begin:fine; select -assert-none t:\$$dlatch p:*; check -assert; stat" || exit 1; \
	done

synth-v2-axi: | $(BUILD_DIR)
	@for config in '1 4' '1 16' '2 16' '4 16' '8 16'; do \
		set -- $$config; \
		$(YOSYS) -q -l $(BUILD_DIR)/synthesis-v2-axi-$$1x$$2.log -p \
		"read_verilog -sv $(V2_AXI_RTL); chparam -set MATRIX_COLUMNS $$1 -set LANES $$2 v2_axi_top; hierarchy -check -top v2_axi_top; proc; select -assert-none t:\$$dlatch; opt; memory_collect; opt; check -assert; stat" || exit 1; \
	done
	$(YOSYS) -q -l $(BUILD_DIR)/synthesis-v2-axi-legacy.log -p \
		"read_verilog -sv $(V2_AXI_RTL); chparam -set MATRIX_COLUMNS 8 -set LANES 16 -set LEGACY_OPS 1 v2_axi_top; hierarchy -check -top v2_axi_top; proc; select -assert-none t:\$$dlatch; opt; memory_collect; opt; check -assert; stat"


formal-v2-dma: | $(BUILD_DIR)
	$(YOSYS) -q -l $(BUILD_DIR)/formal-v2-dma.log -p 'read_verilog -formal -sv rtl/memory/axi_word_dma.sv; prep -top axi_word_dma; async2sync; chformal -lower; sat -seq 16 -set-at 1 reset 1 -set-assumes -prove-asserts -verify'

verify: test lint synth

ui:
	npm --prefix frontend ci
	npm --prefix frontend run build

verify-llm:
	$(PYTHON) -c "import torch, transformers, safetensors, fastapi, httpx"
	$(MAKE) verify PYTHON=$(PYTHON)
	$(PYTHON) -m unittest tests.test_v2 tests.test_v2_datapath tests.test_v2_phase2 tests.test_v2_plan tests.test_llm_rtl tests.test_fabric_decode tests.test_system
	npm --prefix frontend run check
	npm --prefix frontend run build

release-tiny:
	PYTHONPATH=. $(PYTHON) tools/export_tiny_rtl_evidence.py --output $(BUILD_DIR)/release-evidence/tiny

release-check:
	@test -n "$(RELEASE_MANIFEST)" || (echo 'Set RELEASE_MANIFEST=path/to/standalone.json' && exit 2)
	$(PYTHON) -m malleable.llm.cli release-check --manifest $(RELEASE_MANIFEST)

full-release-check:
	@test -n "$(FULL_RELEASE_MANIFEST)" || (echo 'Set FULL_RELEASE_MANIFEST=path/to/full-release.json' && exit 2)
	$(PYTHON) -m malleable.llm.cli full-release-check --manifest $(FULL_RELEASE_MANIFEST)

verify-evidence:
	PYTHONPATH=. $(PYTHON) tools/verify_local_release.py --output $(BUILD_DIR)/release-evidence/verification

clean:
	rm -f $(BUILD_DIR)/*_tb.out
	@echo 'Checkpoint folders, experiments, traces and unrelated build data are preserved.'

# Scale restoration is exercised through both arithmetic boundaries and AXI.
.PHONY: test-v2-scaled-requantize
test-v2-scaled-requantize: $(BUILD_DIR)/v2_axi_top_tb.out
	$(IVERILOG) -g2012 -s scaled_requantize_tb -o $(BUILD_DIR)/scaled_requantize.out sim/scaled_requantize_tb.sv $(V2_AXI_RTL)
	$(VVP) $(BUILD_DIR)/scaled_requantize.out
	PYTHONPATH=. $(PYTHON) sim/scaled_requantize_fixture.py $(BUILD_DIR)/scaled_requantize_fixture
	$(VVP) $< +decoder=$(BUILD_DIR)/scaled_requantize_fixture +stall_mode=3

# Differential checks use both head sizes and deterministic AXI backpressure.
.PHONY: test-v2-scaled-decoder
test-v2-scaled-decoder: $(BUILD_DIR)/v2_scaled_head4_tb.out $(BUILD_DIR)/v2_scaled_head8_tb.out
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +scaled_boundaries
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/v2_scaled_head4 --head-dim 4
	$(VVP) $(BUILD_DIR)/v2_scaled_head4_tb.out +decoder=$(BUILD_DIR)/v2_scaled_head4 +stall_mode=3
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/v2_scaled_head8 --head-dim 8
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +decoder=$(BUILD_DIR)/v2_scaled_head8 +stall_mode=3
	$(MAKE) test-v2-stream PYTHON=$(PYTHON)
	$(MAKE) test-v2-lanes PYTHON=$(PYTHON)

# Exact division: unit tests for the dividers, fault ordering of the pipelined
# stages, and random extreme-value vector operations against the Python reference.
.PHONY: test-v2-arith
test-v2-arith: $(BUILD_DIR)/div_tb.out $(BUILD_DIR)/v2_scaled_head8_tb.out $(BUILD_DIR)/v2_scaled_head4_tb.out $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb
	$(VVP) $(BUILD_DIR)/div_tb.out
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +arith_faults
	PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/arith_head4 --head-dim 4 --cases 36 --seed 4
	$(VVP) $(BUILD_DIR)/v2_scaled_head4_tb.out +decoder=$(BUILD_DIR)/arith_head4 +stall_mode=3
	@for seed in 1 2 3; do \
		PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/arith_head8_$$seed --head-dim 8 --cases 600 --seed $$seed || exit 1; \
		$(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/arith_head8_$$seed +stall_mode=3 | grep -E '^PASS' || exit 1; \
	done
	PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/arith_long --head-dim 8 --cases 84 --seed 7 --long-attention
	$(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/arith_long +stall_mode=3 | grep -E '^PASS'

$(BUILD_DIR)/div_tb.out: rtl/arith/div_pipe.sv rtl/arith/div_seq.sv sim/div_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s div_tb -o $@ $^

# The product build (LEGACY_OPS=0, the Verilator binary) runs the same stream, boundary,
# fault and streamed-decoder checks, and must refuse legacy opcodes.
.PHONY: test-v2-product test-scratch-mem
# Each check must print a PASS line; a crash or a missing line fails the target.
PRODUCT_TB = $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb
test-v2-product: $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb
	@for plus in +stream_directed +scaled_boundaries +arith_faults; do \
		$(CHECK_RTL) $(PRODUCT_TB) $$plus > $(BUILD_DIR)/product_check.log 2>&1 || { cat $(BUILD_DIR)/product_check.log; exit 1; }; \
		grep -E '^PASS' $(BUILD_DIR)/product_check.log | tail -1 || { tail -4 $(BUILD_DIR)/product_check.log; echo "FAIL: $$plus"; exit 1; }; \
	done
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/product_stream8 --head-dim 8 --stream-bytes 32 --telemetry
	@for mode in 0 3; do \
		$(CHECK_RTL) $(PRODUCT_TB) +decoder=$(BUILD_DIR)/product_stream8 +stall_mode=$$mode > $(BUILD_DIR)/product_check.log 2>&1 || { cat $(BUILD_DIR)/product_check.log; exit 1; }; \
		grep -E '^PASS' $(BUILD_DIR)/product_check.log || { tail -4 $(BUILD_DIR)/product_check.log; echo "FAIL: streamed decoder stall $$mode"; exit 1; }; \
	done
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/product_staged --head-dim 8
	@if $(PRODUCT_TB) +decoder=$(BUILD_DIR)/product_staged +stall_mode=0 >/dev/null 2>&1; then \
		echo 'FAIL: product build accepted a legacy-opcode program'; exit 1; \
	else echo 'PASS: product build rejects legacy opcodes (staged GEMV, requantise)'; fi

# The product build with its scratch in UltraRAM form (SCRATCH_ULTRA=1).
.PHONY: test-v2-ultra
test-v2-ultra: $(BUILD_DIR)/scaled_ultra/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/ultra_stream8 --head-dim 8 --stream-bytes 32 --telemetry
	@for mode in 0 3; do \
		$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/ultra_stream8 +stall_mode=$$mode > $(BUILD_DIR)/ultra_check.log 2>&1 || { cat $(BUILD_DIR)/ultra_check.log; exit 1; }; \
		grep -E '^PASS' $(BUILD_DIR)/ultra_check.log || { tail -4 $(BUILD_DIR)/ultra_check.log; echo "FAIL: UltraRAM scratch stall $$mode"; exit 1; }; \
	done

$(BUILD_DIR)/scaled_ultra/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 -GAXI_WORDS=262144 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=200000000 -GLEGACY_OPS=0 -GSCRATCH_ULTRA=1 --Mdir $(BUILD_DIR)/scaled_ultra $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

SCRATCH_MODES := 000 010 100 110 111
test-scratch-mem: $(foreach m,$(SCRATCH_MODES),$(BUILD_DIR)/scratch_mem_tb_$(m).out)
	@for m in $(SCRATCH_MODES); do $(VVP) $(BUILD_DIR)/scratch_mem_tb_$$m.out | tee $(BUILD_DIR)/scratch_mem_$$m.log; \
		grep -q '^PASS' $(BUILD_DIR)/scratch_mem_$$m.log || exit 1; done

# Suffix: SYNC_READ, WRITE_STAGE, ULTRA.
$(BUILD_DIR)/scratch_mem_tb_%.out: rtl/memory/scratch_mem.sv sim/scratch_mem_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s scratch_mem_tb -P scratch_mem_tb.SYNC_READ=$(word 1,$(subst _, ,$(shell echo $* | sed 's/./& /g'))) \
		-P scratch_mem_tb.WRITE_STAGE=$(word 2,$(shell echo $* | sed 's/./& /g')) \
		-P scratch_mem_tb.ULTRA=$(word 3,$(shell echo $* | sed 's/./& /g')) -o $@ $^

# The F2 synthesis scripts, tested against stubs (needs tclsh; Vivado itself is not exercised).
.PHONY: test-f2-tools
test-f2-tools:
	tools/f2/test_synth_tcl.sh
	tools/f2/test_run_synth.sh

# Sequence state engine unit test: FULL and WINDOW modes, unaligned bases,
# error injection; head sizes 4/8, attention lanes 1/4/8, with and without stalls.
# Head dimension, vector lanes, bus bytes.
SEQ_STATE_CONFIGS := 8_4_32 4_4_32 8_8_32 8_1_32 4_1_32 8_4_64 8_4_128 4_4_128
.PHONY: test-seq-state
test-seq-state: $(foreach c,$(SEQ_STATE_CONFIGS),$(BUILD_DIR)/seq_state_engine_tb_$(c).out)
	@for c in $(SEQ_STATE_CONFIGS); do for m in 0 1; do \
		$(VVP) $(BUILD_DIR)/seq_state_engine_tb_$$c.out +stall_mode=$$m > $(BUILD_DIR)/seq_state_$${c}_$$m.log 2>&1; \
		grep -E '^PASS' $(BUILD_DIR)/seq_state_$${c}_$$m.log || { tail -4 $(BUILD_DIR)/seq_state_$${c}_$$m.log; exit 1; }; \
	done; done

$(BUILD_DIR)/seq_state_engine_tb_%.out: rtl/memory/hbm_striped_reader.sv rtl/memory/seq_block_table.sv rtl/memory/seq_state_engine.sv sim/seq_state_engine_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s seq_state_engine_tb -P seq_state_engine_tb.HEAD_DIM=$(word 1,$(subst _, ,$*)) \
		-P seq_state_engine_tb.VLANES=$(word 2,$(subst _, ,$*)) \
		-P seq_state_engine_tb.DATA_BYTES=$(word 3,$(subst _, ,$*)) -o $@ $^

# The KV cache through the sequence state engine (SEQ_CFG / SEQ_APPEND /
# SEQ_ATTEND): directed fail-closed checks, whole decoders (head 4/8, one and
# two KV heads, stall modes 0 and 3, vector lanes 1/4/8, staged and streamed
# weights), extreme-value attention including sliding-window rings, and
# attention up to the 4,096-position gate. Every observation, logit, token and
# KV word must match the ADR-0012 reference bit for bit.
.PHONY: test-v2-seq
SEQ_PRODUCT = $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb
SEQ_LONG_PROMPT = 3,10,17,24,31,6,13,20,27,2,9,16,23,30,5,12,19,26,1,8,15,22,29,4,11,18,25,0,7,14,21,28,3,10,17,24,31,6,13,20
test-v2-seq: $(BUILD_DIR)/v2_scaled_head4_tb.out $(BUILD_DIR)/v2_scaled_head8_tb.out $(BUILD_DIR)/v2_lanes1_tb.out \
		$(BUILD_DIR)/v2_lanes8_tb.out $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb $(BUILD_DIR)/seq_long/Vv2_axi_top_tb
	@for t in v2_scaled_head4 v2_scaled_head8 v2_lanes1 v2_lanes8; do \
		$(CHECK_RTL) $(VVP) $(BUILD_DIR)/$${t}_tb.out +seq_directed > $(BUILD_DIR)/seq_check.log 2>&1 || { cat $(BUILD_DIR)/seq_check.log; exit 1; }; \
		grep -E '^PASS' $(BUILD_DIR)/seq_check.log || { tail -4 $(BUILD_DIR)/seq_check.log; echo "FAIL: $$t +seq_directed"; exit 1; }; done
	@$(CHECK_RTL) $(SEQ_PRODUCT) +seq_directed > $(BUILD_DIR)/seq_check.log 2>&1 || { cat $(BUILD_DIR)/seq_check.log; exit 1; }; grep -E '^PASS' $(BUILD_DIR)/seq_check.log || { tail -4 $(BUILD_DIR)/seq_check.log; exit 1; }
	@for hd in 4 8; do for kv in 1 2; do \
		PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/seq_h$${hd}_kv$${kv} --head-dim $$hd --kv-heads $$kv \
			--stream-bytes 32 --telemetry --seq-engine || exit 1; \
		for m in 0 3; do $(VVP) $(BUILD_DIR)/v2_scaled_head$${hd}_tb.out +decoder=$(BUILD_DIR)/seq_h$${hd}_kv$${kv} +stall_mode=$$m \
			> $(BUILD_DIR)/seq_check.log 2>&1 || { cat $(BUILD_DIR)/seq_check.log; exit 1; }; grep -E '^PASS' $(BUILD_DIR)/seq_check.log || { tail -4 $(BUILD_DIR)/seq_check.log; exit 1; }; done; \
	done; done
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/seq_lanes --head-dim 8 --kv-heads 2 --stream-bytes 32 --seq-engine
	$(VVP) $(BUILD_DIR)/v2_lanes1_tb.out +decoder=$(BUILD_DIR)/seq_lanes +stall_mode=3 | grep -E '^PASS'
	$(VVP) $(BUILD_DIR)/v2_lanes8_tb.out +decoder=$(BUILD_DIR)/seq_lanes +stall_mode=3 | grep -E '^PASS'
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/seq_staged --head-dim 4 --kv-heads 2 --seq-engine
	$(VVP) $(BUILD_DIR)/v2_scaled_head4_tb.out +decoder=$(BUILD_DIR)/seq_staged +stall_mode=3 | grep -E '^PASS'
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/seq_long_kv2 --head-dim 8 --kv-heads 2 --stream-bytes 32 \
		--telemetry --seq-engine --decode-steps 8 --no-intermediates --prompt $(SEQ_LONG_PROMPT)
	$(SEQ_PRODUCT) +decoder=$(BUILD_DIR)/seq_long_kv2 +stall_mode=3 | grep -E '^PASS'
	@for seed in 1 2; do \
		PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/seq_arith8_$$seed --head-dim 8 --cases 420 --seed $$seed --seq-engine || exit 1; \
		$(SEQ_PRODUCT) +decoder=$(BUILD_DIR)/seq_arith8_$$seed +stall_mode=3 | grep -E '^PASS' || exit 1; done
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/seq_window --head-dim 8 --kv-heads 2 --stream-bytes 32 \
		--telemetry --seq-engine --layer-types sliding,full --window 8 --decode-steps 8 --no-intermediates --prompt $(SEQ_LONG_PROMPT)
	$(SEQ_PRODUCT) +decoder=$(BUILD_DIR)/seq_window +stall_mode=3 | grep -E '^PASS'
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/seq_window4 --head-dim 8 --kv-heads 2 --stream-bytes 32 \
		--telemetry --seq-engine --layer-types full,sliding --window 4 --decode-steps 8 --prompt $(SEQ_LONG_PROMPT)
	$(SEQ_PRODUCT) +decoder=$(BUILD_DIR)/seq_window4 +stall_mode=0 | grep -E '^PASS'
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/seq_window_unbatched --head-dim 8 --kv-heads 1 --stream-bytes 32 \
		--unfused --seq-engine --layer-types sliding,sliding --window 2 --prompt 1,7,11 --decode-steps 2 --no-intermediates
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +decoder=$(BUILD_DIR)/seq_window_unbatched +stall_mode=3 | grep -E '^PASS'
	PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/seq_arith4 --head-dim 4 --cases 98 --seed 9 --seq-engine
	$(VVP) $(BUILD_DIR)/v2_scaled_head4_tb.out +decoder=$(BUILD_DIR)/seq_arith4 +stall_mode=3 | grep -E '^PASS'
	PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/seq_arith_long --head-dim 8 --cases 112 --seed 7 --long-attention --seq-engine
	$(BUILD_DIR)/seq_long/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/seq_arith_long +stall_mode=3 | grep -E '^PASS'

# HBM lanes (ADR-0014): the striped reader and the 512/256 lane adapter alone,
# then the whole top level with 2, 8 and 32 lanes (small stripes so the small
# fixtures spread over every lane, AXI3 16-beat bursts, local and global
# addressing). Results must be bit-identical to one lane.
.PHONY: test-v2-hbm
HBM_TB_RTL = $(V2_AXI_RTL) sim/v2_axi_top_tb.sv
HBM_READER_CONFIGS := 4_32_16_1024_1 2_64_16_4096_1 8_32_64_2048_0 1_128_128_4096_0 8_128_128_4096_0 8_128_128_4096_1
test-v2-hbm: $(foreach c,$(HBM_READER_CONFIGS),$(BUILD_DIR)/hbm_reader_$(c).out) $(foreach n,1 2 4,$(BUILD_DIR)/axi_lane_adapter$(n)_tb.out) \
		$(BUILD_DIR)/v2_hbm2_tb.out $(BUILD_DIR)/v2_hbm4_tb.out $(BUILD_DIR)/v2_hbm8_tb.out $(BUILD_DIR)/hbm32/Vv2_axi_top_tb $(BUILD_DIR)/hbm_bench_tb.out test-v2-seq
	@for c in $(HBM_READER_CONFIGS); do $(VVP) $(BUILD_DIR)/hbm_reader_$$c.out +stall_mode=1 | grep -E '^PASS' || exit 1; done
	@set -e; for n in 1 2 4; do $(VVP) $(BUILD_DIR)/axi_lane_adapter$${n}_tb.out | grep -E '^PASS'; done
	$(VVP) $(BUILD_DIR)/hbm_bench_tb.out | grep -E '^(PASS|SWEEP)'
	@for t in v2_hbm2 v2_hbm4 v2_hbm8; do for plus in +stream_directed +seq_directed; do \
		$(CHECK_RTL) $(VVP) $(BUILD_DIR)/$${t}_tb.out $$plus > $(BUILD_DIR)/hbm_check.log 2>&1 || { cat $(BUILD_DIR)/hbm_check.log; exit 1; }; \
		grep -E '^PASS' $(BUILD_DIR)/hbm_check.log | tail -1 || { tail -4 $(BUILD_DIR)/hbm_check.log; exit 1; }; done; \
		for f in seq_h8_kv2 seq_lanes; do $(VVP) $(BUILD_DIR)/$${t}_tb.out +decoder=$(BUILD_DIR)/$$f +stall_mode=3 \
			| grep -E '^PASS' || exit 1; done; done
	$(BUILD_DIR)/hbm32/Vv2_axi_top_tb +seq_directed | grep -E '^PASS'
	$(BUILD_DIR)/hbm32/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/seq_long_kv2 +stall_mode=3 | grep -E '^PASS'
	$(BUILD_DIR)/hbm32/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/seq_arith_long +stall_mode=3 | grep -E '^PASS'

$(BUILD_DIR)/hbm_reader_%.out: rtl/memory/hbm_striped_reader.sv sim/hbm_striped_reader_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s hbm_striped_reader_tb -P hbm_striped_reader_tb.LANES=$(word 1,$(subst _, ,$*)) \
		-P hbm_striped_reader_tb.DATA_BYTES=$(word 2,$(subst _, ,$*)) -P hbm_striped_reader_tb.MAX_BURST=$(word 3,$(subst _, ,$*)) \
		-P hbm_striped_reader_tb.STRIPE_BYTES=$(word 4,$(subst _, ,$*)) \
		-P hbm_striped_reader_tb.LOCAL_ADDRESSING=$(word 5,$(subst _, ,$*)) -o $@ $^

$(BUILD_DIR)/hbm_bench_tb.out: rtl/memory/hbm_bench.sv sim/hbm_bench_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s hbm_bench_tb -o $@ $^

$(BUILD_DIR)/axi_lane_adapter%_tb.out: rtl/memory/axi_lane_adapter.sv sim/axi_lane_adapter_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s axi_lane_adapter_tb -P axi_lane_adapter_tb.RATIO=$* -o $@ $^

$(BUILD_DIR)/v2_hbm2_tb.out: $(HBM_TB_RTL) | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s v2_axi_top_tb -P v2_axi_top_tb.HEAD_DIM=8 -P v2_axi_top_tb.SCRATCH_WORDS=8192 -P v2_axi_top_tb.AXI_WORDS=16384 \
		-P v2_axi_top_tb.HBM_LANES=2 -P v2_axi_top_tb.LANE_STRIPE=256 -P v2_axi_top_tb.LANE_MAX_BURST=16 \
		-P v2_axi_top_tb.LANE_LOCAL_ADDRESSING=1 -o $@ $(HBM_TB_RTL)

$(BUILD_DIR)/v2_hbm4_tb.out: $(HBM_TB_RTL) | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s v2_axi_top_tb -P v2_axi_top_tb.HEAD_DIM=8 -P v2_axi_top_tb.SCRATCH_WORDS=8192 -P v2_axi_top_tb.AXI_WORDS=16384 \
		-P v2_axi_top_tb.HBM_LANES=4 -P v2_axi_top_tb.LANE_STRIPE=256 -P v2_axi_top_tb.LANE_MAX_BURST=16 \
		-P v2_axi_top_tb.LANE_LOCAL_ADDRESSING=1 -o $@ $(HBM_TB_RTL)

$(BUILD_DIR)/v2_hbm8_tb.out: $(HBM_TB_RTL) | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s v2_axi_top_tb -P v2_axi_top_tb.HEAD_DIM=8 -P v2_axi_top_tb.SCRATCH_WORDS=8192 -P v2_axi_top_tb.AXI_WORDS=16384 \
		-P v2_axi_top_tb.HBM_LANES=8 -P v2_axi_top_tb.LANE_STRIPE=64 -P v2_axi_top_tb.LANE_MAX_BURST=16 \
		-P v2_axi_top_tb.LANE_LOCAL_ADDRESSING=0 -o $@ $(HBM_TB_RTL)

# The F2 shape: 32 lanes, native AXI3 (16-beat bursts), local addressing.
$(BUILD_DIR)/hbm32/Vv2_axi_top_tb: $(HBM_TB_RTL) Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=1048576 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		-GHBM_LANES=32 -GLANE_STRIPE=256 -GLANE_MAX_BURST=16 -GLANE_LOCAL_ADDRESSING=1 --Mdir $(BUILD_DIR)/hbm32 $(HBM_TB_RTL)

# Head dimensions beyond 4 and 8 (Qwen3-0.6B uses 128): decoders through the
# staged path and the sequence state engine, with and without Qwen3-style
# per-head Q/K RMSNorm, and extreme-value operator sweeps
# including long and sliding-window attention, at head 16 and 128.
.PHONY: test-v2-wide-heads
WIDE_HEADS := 16 128 256
test-v2-wide-heads: $(foreach h,$(WIDE_HEADS),$(BUILD_DIR)/wide_hd$(h)/Vv2_axi_top_tb)
	@for hd in $(WIDE_HEADS); do T=$(BUILD_DIR)/wide_hd$$hd/Vv2_axi_top_tb; \
		for seq in "" "--seq-engine"; do for qk in "" "--qk-norm"; do \
			PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/wide_hd$${hd}_fx$${seq:+_seq}$${qk:+_qk} --head-dim $$hd \
				--kv-heads 1 --stream-bytes 32 --telemetry $$seq $$qk --prompt 1,7,11,3,9 --decode-steps 3 > /dev/null || exit 1; \
			$$T +decoder=$(BUILD_DIR)/wide_hd$${hd}_fx$${seq:+_seq}$${qk:+_qk} +stall_mode=3 | grep -E '^PASS' || exit 1; done; done; \
		PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/wide_hd$${hd}_arith --head-dim $$hd --cases 140 --seed 1 \
			--seq-engine > /dev/null || exit 1; \
		$$T +decoder=$(BUILD_DIR)/wide_hd$${hd}_arith +stall_mode=3 | grep -E '^PASS' || exit 1; \
		PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/wide_hd$${hd}_arith_staged --head-dim $$hd --cases 70 \
			--seed 3 > /dev/null || exit 1; \
		$$T +decoder=$(BUILD_DIR)/wide_hd$${hd}_arith_staged +stall_mode=3 | grep -E '^PASS' || exit 1; done

$(BUILD_DIR)/wide_hd%/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=$* -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=1048576 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=262144 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		--Mdir $(BUILD_DIR)/wide_hd$* $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

# Results must not depend on the vector lane count.
.PHONY: test-v2-lanes
test-v2-lanes: $(BUILD_DIR)/v2_lanes1_tb.out $(BUILD_DIR)/v2_lanes8_tb.out
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/v2_lanes_head8 --head-dim 8 --stream-bytes 32
	$(VVP) $(BUILD_DIR)/v2_lanes1_tb.out +decoder=$(BUILD_DIR)/v2_lanes_head8 +stall_mode=3
	$(VVP) $(BUILD_DIR)/v2_lanes8_tb.out +decoder=$(BUILD_DIR)/v2_lanes_head8 +stall_mode=3
	$(VVP) $(BUILD_DIR)/v2_lanes8_tb.out +scaled_boundaries

$(BUILD_DIR)/v2_lanes%_tb.out: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s v2_axi_top_tb -P v2_axi_top_tb.HEAD_DIM=8 -P v2_axi_top_tb.SCRATCH_WORDS=8192 -P v2_axi_top_tb.AXI_WORDS=16384 -P v2_axi_top_tb.VECTOR_LANES=$* -o $@ $^

# Weight streaming (STREAM_GEMV + DMA_GATHER) must match the staged path bit for bit.
.PHONY: test-v2-stream
test-v2-stream: $(BUILD_DIR)/v2_scaled_head4_tb.out $(BUILD_DIR)/v2_scaled_head8_tb.out
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +stream_directed
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/v2_stream_head4 --head-dim 4 --stream-bytes 32 --telemetry
	$(VVP) $(BUILD_DIR)/v2_scaled_head4_tb.out +decoder=$(BUILD_DIR)/v2_stream_head4 +stall_mode=3
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/v2_stream_head8 --head-dim 8 --stream-bytes 32 --telemetry
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +decoder=$(BUILD_DIR)/v2_stream_head8 +stall_mode=0
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +decoder=$(BUILD_DIR)/v2_stream_head8 +stall_mode=3
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/v2_stream_unfused_head8 --head-dim 8 --stream-bytes 32 --unfused
	$(VVP) $(BUILD_DIR)/v2_scaled_head8_tb.out +decoder=$(BUILD_DIR)/v2_stream_unfused_head8 +stall_mode=3

$(BUILD_DIR)/v2_scaled_head%_tb.out: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(IVERILOG) -g2012 -Wall -s v2_axi_top_tb -P v2_axi_top_tb.HEAD_DIM=$* -P v2_axi_top_tb.SCRATCH_WORDS=8192 -P v2_axi_top_tb.AXI_WORDS=16384 -o $@ $^

# Large pretrained fixtures use Verilator to avoid quadratic array sensitivity elaboration.
.PHONY: test-v2-scaled-checkpoint
test-v2-scaled-checkpoint: $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb
	@test -n "$(CHECKPOINT)" || (echo 'Set CHECKPOINT to the pinned Stories260K binary'; exit 2)
	PYTHONPATH=. $(PYTHON) -m sim.scaled_decoder_fixture $(BUILD_DIR)/scaled_checkpoint_fixture --checkpoint "$(CHECKPOINT)"
	$< +decoder=$(BUILD_DIR)/scaled_checkpoint_fixture +stall_mode=0
	$< +decoder=$(BUILD_DIR)/scaled_checkpoint_fixture +stall_mode=3

# Vector-lane sweep binaries for sim/benchmark_stream.py --lanes.
$(BUILD_DIR)/scaled_vl%/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 -GAXI_WORDS=262144 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=200000000 -GLEGACY_OPS=0 -GVECTOR_LANES=$* --Mdir $(BUILD_DIR)/scaled_vl$* $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

# Long-context product build (4 MB of external memory) for attention up to the
# 4,096-position gate through the sequence state engine.
$(BUILD_DIR)/seq_long/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 -GAXI_WORDS=1048576 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 --Mdir $(BUILD_DIR)/seq_long $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

# Same testbench with the legacy operations enabled: the staged-GEMV baseline in the benchmark.
$(BUILD_DIR)/scaled_legacy/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 -GAXI_WORDS=262144 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=200000000 -GLEGACY_OPS=1 --Mdir $(BUILD_DIR)/scaled_legacy $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

$(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 -GAXI_WORDS=262144 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=200000000 -GLEGACY_OPS=0 --Mdir $(BUILD_DIR)/scaled_checkpoint $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

.PHONY: test-v2-qwen-shapes
test-v2-qwen-shapes: $(BUILD_DIR)/qwen8/Vv2_axi_top_tb $(BUILD_DIR)/qwen128/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/qvocab --large-vocab
	$(BUILD_DIR)/qwen8/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/qvocab +stall_mode=3
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/qvocab262 --large-vocab 262144
	$(BUILD_DIR)/qwen8/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/qvocab262 +stall_mode=3
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/qwidth
	$(BUILD_DIR)/qwen128/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/qwidth +stall_mode=3

$(BUILD_DIR)/qwen%/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=$* -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=8388608 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=2097152 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		--Mdir $(BUILD_DIR)/qwen$* $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

.PHONY: test-v2-qwen-checkpoint
test-v2-qwen-checkpoint: $(BUILD_DIR)/qwen_real/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_checkpoint.py $(BUILD_DIR)/qwen_real/decoder "$(QWEN_CHECKPOINT)" $(QWEN_FLAGS)
	$< +decoder=$(BUILD_DIR)/qwen_real/decoder +stall_mode=3

$(BUILD_DIR)/qwen_real/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=128 -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=268435456 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=2097152 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		--Mdir $(BUILD_DIR)/qwen_real $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

.PHONY: test-v2-qwen-full
test-v2-qwen-full: $(BUILD_DIR)/qwen_full/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_checkpoint.py $(BUILD_DIR)/qwen_full/decoder "$(QWEN_CHECKPOINT)" --layers 28
	$< +decoder=$(BUILD_DIR)/qwen_full/decoder +stall_mode=3

$(BUILD_DIR)/qwen_full/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=128 -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=335544320 -GPROGRAM_WORDS=16384 -GCHECK_WORDS=4194304 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		--Mdir $(BUILD_DIR)/qwen_full $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

.PHONY: formal-v2-lanes
formal-v2-dma: formal-v2-lanes
# A second burst must be reachable, so the bounded proof cannot pass
# solely because the AXI assumptions excluded multi-burst traffic.
.PHONY: formal-v2-multi
formal-v2-multi: | $(BUILD_DIR)
	@for mode in 0 1; do \
		log=$(BUILD_DIR)/formal-reader-multi-$$mode.log; \
		$(YOSYS) -q -l $$log -p "read_verilog -formal -D SYNTHESIS -sv rtl/memory/hbm_striped_reader.sv; \
			chparam -set ADDR_BITS 16 -set LANES 2 -set DATA_BYTES 4 -set STRIPE_BYTES 8 -set MAX_BURST 2 \
			-set OUTSTANDING 2 -set LOCAL_ADDRESSING $$mode -set ORDER_DEPTH 4 -set LANE_FIFO 4 hbm_striped_reader; \
			prep -top hbm_striped_reader; memory_map; opt; async2sync; chformal -lower; \
			sat -seq 11 -set-at 1 reset 1 -set-assumes -prove-asserts -verify; \
			sat -seq 11 -set-at 1 reset 1 -set-assumes -set-at 9 proof[0].queued 2 -set-at 11 pop 1 -show proof[0].queued -show pop; \
			sat -seq 11 -set-at 1 reset 1 -set-assumes -set-at 7 any_error 1 -set-at 8 reset 0 -set-at 9 reset 0 -set-at 10 reset 0 -set-at 11 reset 0 -set-at 11 done 1 -set-at 11 saw_bus_error 1 -show error -show done" || exit 1; \
		test "$$(grep -Fc 'SAT solving finished - model found' $$log)" = 2 || exit 1; \
	done

formal-v2-lanes: formal-v2-multi | $(BUILD_DIR)
	@for config in 'hbm_lane_fabric -set LANES 1 -set GRANTS 4' \
		'axi_lane_adapter -set QUEUE 4 -set NARROW_BYTES 4 -set RATIO 1' \
		'axi_lane_adapter -set QUEUE 4 -set NARROW_BYTES 4 -set RATIO 2' \
		'axi_lane_adapter -set QUEUE 4 -set NARROW_BYTES 4 -set RATIO 4' \
		'axi_lane_adapter -set QUEUE 4 -set NARROW_BYTES 4 -set RATIO 4 -set NARROW_WRITES 1' \
		'hbm_striped_reader -set LANES 2 -set DATA_BYTES 4 -set STRIPE_BYTES 8 -set MAX_BURST 2 -set OUTSTANDING 1 -set ORDER_DEPTH 4 -set LANE_FIFO 4'; do \
		set -- $$config; top=$$1; shift; \
		$(YOSYS) -q -l $(BUILD_DIR)/formal-$$top.log -p "read_verilog -formal -D SYNTHESIS -sv rtl/memory/$$top.sv; chparam -set ADDR_BITS 16 $$* $$top; prep -top $$top; memory_map; opt; async2sync; chformal -lower; sat -seq 10 -set-at 1 reset 1 -set-assumes -prove-asserts -verify" || exit 1; \
	done

.PHONY: test-v2-corrected test-v2-corrected-full
test-v2-corrected: $(BUILD_DIR)/qwen128/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/corrected --corrected
	$< +decoder=$(BUILD_DIR)/corrected +stall_mode=3

test-v2-corrected-full: $(BUILD_DIR)/corrected_full/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_checkpoint.py $(BUILD_DIR)/corrected_full/decoder "$(QWEN_CHECKPOINT)" --layers 28 --corrected $(QWEN_FLAGS)
	$< +decoder=$(BUILD_DIR)/corrected_full/decoder +stall_mode=3

$(BUILD_DIR)/corrected_full/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=128 -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=469762048 -GPROGRAM_WORDS=32768 -GCHECK_WORDS=8388608 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		--Mdir $(BUILD_DIR)/corrected_full $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

$(BUILD_DIR)/qwen_dot.so: sim/qwen_dot.cpp | $(BUILD_DIR)
	$(CXX) -std=c++17 -O3 -fPIC -shared $(QWEN_CPU_FLAGS) $< -o $@

.PHONY: test-v2-gqa
test-v2-gqa: $(BUILD_DIR)/qwen128/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/one_head --corrected --single-query
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/two_heads --corrected
	$(PYTHON) sim/check_pair_traffic.py $< $(BUILD_DIR)/one_head $(BUILD_DIR)/two_heads

.PHONY: test-v2-local-global
test-v2-local-global: $(BUILD_DIR)/wide_hd256/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/local_global_fixture.py $(BUILD_DIR)
	$< +decoder=$(BUILD_DIR)/local_global +stall_mode=3
	$< +decoder=$(BUILD_DIR)/partial +stall_mode=3
	$< +decoder=$(BUILD_DIR)/geglu +stall_mode=3

.PHONY: test-v2-context
test-v2-context: $(foreach n,8192 16384 32768,$(BUILD_DIR)/context$(n)/Vv2_axi_top_tb)
	@set -e; for n in 8192 16384 32768; do \
		dir=$(BUILD_DIR)/context$$n; echo "SCORE_WORDS=$$n"; \
		PYTHONPATH=. $(PYTHON) sim/context_boundary.py $$dir/decoder $$n; \
		$$dir/Vv2_axi_top_tb +decoder=$$dir/decoder +stall_mode=3; done

$(BUILD_DIR)/context%/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 3 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=8192 \
		-GSCORE_WORDS=$* -GAXI_WORDS=2097152 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		--Mdir $(BUILD_DIR)/context$* $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

.PHONY: test-v2-consumers
test-v2-consumers: $(foreach n,32 64 128,$(BUILD_DIR)/consumer$(n)/Vv2_axi_top_tb)
	@set -e; for n in 32 64 128; do \
		dir=$(BUILD_DIR)/consumer$$n; echo "STREAM_BYTES=$$n"; \
		PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $$dir/decoder --corrected --stream-bytes $$n; \
		$$dir/Vv2_axi_top_tb +decoder=$$dir/decoder +stall_mode=3; done

$(BUILD_DIR)/consumer%/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 3 --top-module v2_axi_top_tb -GHEAD_DIM=128 -GSCRATCH_WORDS=65536 \
		-GSTREAM_BYTES=$* -GAXI_WORDS=8388608 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=2097152 -GWATCHDOG_NS=2000000000 \
		-GLEGACY_OPS=0 --Mdir $(BUILD_DIR)/consumer$* $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

.PHONY: test-v2-ring
test-v2-ring: $(BUILD_DIR)/ring/Vv2_axi_top_tb $(BUILD_DIR)/ring8/Vv2_axi_top_tb
	$(PYTHON) -m sim.sequence_prefetch $(BUILD_DIR)/ring8/Vv2_axi_top_tb $(BUILD_DIR)/ring8 --ring
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/ring/decoder --corrected
	$< +decoder=$(BUILD_DIR)/ring/decoder +stall_mode=3

$(BUILD_DIR)/ring/Vv2_axi_top_tb: $(V2_AXI_RTL) rtl/controller/command_ring.sv sim/v2_axi_top_tb.sv sim/ring_driver.svh | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -DRING_TEST -Wno-fatal -j 3 --top-module v2_axi_top_tb -GHEAD_DIM=128 -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=8388608 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=2097152 -GWATCHDOG_NS=2000000000 \
		-GLEGACY_OPS=0 --Mdir $(BUILD_DIR)/ring $(filter %.sv,$^)

.PHONY: test-v2-tied
test-v2-tied: $(BUILD_DIR)/qwen128/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/tied --corrected --compact-tied
	$< +decoder=$(BUILD_DIR)/tied +stall_mode=3

.PHONY: test-v2-qwen-wide
test-v2-qwen-wide: $(BUILD_DIR)/wide_full/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_checkpoint.py $(BUILD_DIR)/wide_full/decoder "$(QWEN_CHECKPOINT)" --layers 28 --corrected --compact-tied --four --stream-bytes 128 $(QWEN_FLAGS)
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/wide_full/decoder +stall_mode=3

$(BUILD_DIR)/wide_full/Vv2_axi_top_tb: $(V2_AXI_RTL) sim/v2_axi_top_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 3 --top-module v2_axi_top_tb -GHEAD_DIM=128 -GSCRATCH_WORDS=65536 \
		-GSTREAM_BYTES=128 -GAXI_WORDS=402653184 -GPROGRAM_WORDS=32768 -GCHECK_WORDS=8388608 -GWATCHDOG_NS=2000000000 \
		-GLEGACY_OPS=0 --Mdir $(BUILD_DIR)/wide_full $(V2_AXI_RTL) sim/v2_axi_top_tb.sv

.PHONY: test-v2-pages
test-v2-pages: | $(BUILD_DIR)
	PYTHONPATH=. $(PYTHON) sim/page_trace.py > $(BUILD_DIR)/pages.trace
	$(IVERILOG) -g2012 -s sequence_pages_tb -o $(BUILD_DIR)/pages.out rtl/memory/sequence_pages.sv sim/sequence_pages_tb.sv
	$(VVP) $(BUILD_DIR)/pages.out +trace=$(BUILD_DIR)/pages.trace
	$(IVERILOG) -g2012 -DPAGE_AXI -s sequence_pages_tb -o $(BUILD_DIR)/pages_axi.out rtl/memory/sequence_pages.sv rtl/memory/page_axi.sv sim/page_axi_ram.sv sim/sequence_pages_tb.sv
	$(VVP) $(BUILD_DIR)/pages_axi.out +trace=$(BUILD_DIR)/pages.trace
	$(IVERILOG) -g2012 -s page_axi_fault_tb -o $(BUILD_DIR)/page_fault.out rtl/memory/page_axi.sv sim/page_axi_fault_tb.sv
	$(VVP) $(BUILD_DIR)/page_fault.out

.PHONY: test-v2-reciprocal
test-v2-reciprocal: | $(BUILD_DIR)
	@set -e; for shape in '32 32 7' '64 32 32' '48 32 17' '76 43 33' '79 46 33'; do \
		set -- $$shape; $(IVERILOG) -g2012 -s reciprocal_vector_tb -P reciprocal_vector_tb.NW=$$1 \
		-P reciprocal_vector_tb.DW=$$2 -P reciprocal_vector_tb.QB=$$3 -o $(BUILD_DIR)/reciprocal.out \
		rtl/arith/div_seq.sv rtl/arith/reciprocal_vector.sv sim/reciprocal_vector_tb.sv; \
		$(VVP) $(BUILD_DIR)/reciprocal.out; done

.PHONY: test-v2-ring-faults
test-v2-ring-faults: | $(BUILD_DIR)
	$(IVERILOG) -g2012 -s command_ring_tb -o $(BUILD_DIR)/ring_faults.out rtl/controller/command_ring.sv sim/command_ring_tb.sv
	$(VVP) $(BUILD_DIR)/ring_faults.out

.PHONY: test-v2-expert
test-v2-expert: | $(BUILD_DIR)
	PYTHONPATH=. $(PYTHON) sim/expert_trace.py > $(BUILD_DIR)/expert.trace
	$(IVERILOG) -g2012 -s expert_rank_tb -o $(BUILD_DIR)/expert.out rtl/compute/expert_rank.sv sim/expert_rank_tb.sv
	$(VVP) $(BUILD_DIR)/expert.out +trace=$(BUILD_DIR)/expert.trace

.PHONY: test-v2-state-candidates
test-v2-state-candidates: | $(BUILD_DIR)
	PYTHONPATH=. $(PYTHON) sim/state_trace.py > $(BUILD_DIR)/state.trace
	$(IVERILOG) -g2012 -s state_candidates_tb -o $(BUILD_DIR)/state.out rtl/compute/state_candidates.sv sim/state_candidates_tb.sv
	$(VVP) $(BUILD_DIR)/state.out +trace=$(BUILD_DIR)/state.trace

.PHONY: test-v2-components test-v2-local
test-v2-components: test-v2-pages test-v2-ring-faults test-v2-expert test-v2-reciprocal test-v2-state-candidates
test-v2-local: test-v2-components test-v2-tied test-v2-gqa test-v2-consumers test-v2-context test-v2-ring test-v2-local-global
test-rtl: test-v2-components

.PHONY: test-v2-slots
test-v2-slots: $(BUILD_DIR)/v2_hbm2_tb.out $(BUILD_DIR)/v2_hbm4_tb.out $(BUILD_DIR)/v2_hbm8_tb.out $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb $(BUILD_DIR)/hbm32/Vv2_axi_top_tb
	PYTHONPATH=. $(PYTHON) sim/state_slot_fixture.py $(BUILD_DIR)/slot
	$(CHECK_RTL) $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb +slot_faults
	@set -e; for t in v2_hbm2 v2_hbm4 v2_hbm8; do \
		$(VVP) $(BUILD_DIR)/$${t}_tb.out +decoder=$(BUILD_DIR)/slot +stall_mode=3; done
	$(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/slot +stall_mode=3
	$(BUILD_DIR)/hbm32/Vv2_axi_top_tb +decoder=$(BUILD_DIR)/slot +stall_mode=3

test-rtl: test-v2-slots

.PHONY: test-v2-prefetch
test-v2-prefetch: $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb $(BUILD_DIR)/hbm32/Vv2_axi_top_tb
	$(CHECK_RTL) $< +hint_faults
	PYTHONPATH=. $(PYTHON) sim/sequence_prefetch.py $< $(BUILD_DIR)
	PYTHONPATH=. $(PYTHON) sim/sequence_prefetch.py $(BUILD_DIR)/hbm32/Vv2_axi_top_tb $(BUILD_DIR)/hbm32
test-rtl: test-v2-prefetch

.PHONY: test-v2-reciprocal-pipe
test-v2-reciprocal-pipe: | $(BUILD_DIR)
	@set -e; for shape in '32 32 7' '48 32 17' '64 32 32' '76 43 33' '79 46 33'; do \
		set -- $$shape; $(IVERILOG) -g2012 -s reciprocal_pipe_tb \
		  -P reciprocal_pipe_tb.NW=$$1 -P reciprocal_pipe_tb.DW=$$2 -P reciprocal_pipe_tb.QB=$$3 \
		  -o $(BUILD_DIR)/reciprocal_pipe.out rtl/arith/reciprocal_pipe.sv sim/reciprocal_pipe_tb.sv; \
		$(CHECK_RTL) $(VVP) $(BUILD_DIR)/reciprocal_pipe.out; done
test-v2-arith: test-v2-reciprocal-pipe

.PHONY: test-v2-vector-outputs
test-v2-vector-outputs: $(foreach n,1 2 4 8,$(BUILD_DIR)/scaled_vl$(n)/Vv2_axi_top_tb)
	PYTHONPATH=. $(PYTHON) sim/arith_fixture.py $(BUILD_DIR)/vector_extreme --head-dim 8 --cases 600 --seed 1
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/vector_decoder --head-dim 8 --kv-heads 2 --stream-bytes 32 \
		--telemetry --seq-engine --decode-steps 8 --no-intermediates --prompt $(SEQ_LONG_PROMPT)
	@set -e; for n in 1 2 4 8; do \
		tb=$(BUILD_DIR)/scaled_vl$$n/Vv2_axi_top_tb; \
		echo "VECTOR_LANES=$$n"; \
		$(CHECK_RTL) $$tb +arith_faults; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/vector_extreme +stall_mode=3 >$(BUILD_DIR)/vector_extreme_$$n.log || { tail -10 $(BUILD_DIR)/vector_extreme_$$n.log; exit 1; }; \
		grep '^PASS' $(BUILD_DIR)/vector_extreme_$$n.log; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/vector_decoder +stall_mode=3 >$(BUILD_DIR)/vector_decoder_$$n.log || { tail -10 $(BUILD_DIR)/vector_decoder_$$n.log; exit 1; }; \
		grep '^PASS' $(BUILD_DIR)/vector_decoder_$$n.log; \
		awk '/^TOKEN / {split($$3,a,"="); cycles+=a[2]; n++} END {if(n!=18 || cycles<=0)exit 1;print "decoder cycles",cycles}' $(BUILD_DIR)/vector_decoder_$$n.log; \
	done

.PHONY: test-v2-paged-attention
# scaled_ultra covers the staged tail in UltraRAM.
test-v2-paged-attention: $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb $(BUILD_DIR)/hbm32/Vv2_axi_top_tb \
		$(BUILD_DIR)/scaled_ultra/Vv2_axi_top_tb
	$(PYTHON) -m sim.paged_attention $(BUILD_DIR)/paged
	$(PYTHON) -m sim.sequence_tail $(BUILD_DIR)/paged_tail
	@set -e; for tb in $^; do \
		$(CHECK_RTL) $$tb +tail_faults; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/paged_tail +stall_mode=3; \
		$(CHECK_RTL) $$tb +page_faults; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/paged +stall_mode=3; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/paged_fork +stall_mode=3; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/paged_reuse +stall_mode=3; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/paged_hints +stall_mode=3 +require_replay; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/paged_decoder +stall_mode=3; \
	done
test-rtl: test-v2-paged-attention

.PHONY: test-v2-migration
$(BUILD_DIR)/migration%/Vv2_axi_top_tb: $(HBM_TB_RTL) Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=262144 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=2000000000 -GLEGACY_OPS=0 \
		-GMAP_BITS=37 -GHBM_LANES=$* -GLANE_STRIPE=256 -GLANE_MAX_BURST=16 -GLANE_LOCAL_ADDRESSING=1 --Mdir $(BUILD_DIR)/migration$* $(HBM_TB_RTL)

test-v2-migration: $(BUILD_DIR)/migration1/Vv2_axi_top_tb $(BUILD_DIR)/migration32/Vv2_axi_top_tb
	$(PYTHON) -m sim.migration $(BUILD_DIR)/migration
	@set -e; for tb in $^; do \
		$(CHECK_RTL) $$tb +migration_faults; \
		$(CHECK_RTL) $$tb +decoder=$(BUILD_DIR)/migration +stall_mode=3; \
	done

test-rtl: test-v2-migration

.PHONY: test-v2-grouped-queries
test-v2-grouped-queries: $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb
	$(PYTHON) -m sim.grouped_queries $(BUILD_DIR)/group $<

test-rtl: test-v2-grouped-queries

$(BUILD_DIR)/ring8/Vv2_axi_top_tb: $(V2_AXI_RTL) rtl/controller/command_ring.sv sim/v2_axi_top_tb.sv sim/ring_driver.svh | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -DRING_TEST -Wno-fatal -j 3 --top-module v2_axi_top_tb -GHEAD_DIM=8 -GSCRATCH_WORDS=65536 \
		-GAXI_WORDS=262144 -GPROGRAM_WORDS=8192 -GCHECK_WORDS=131072 -GWATCHDOG_NS=200000000 -GLEGACY_OPS=0 \
		--Mdir $(BUILD_DIR)/ring8 $(filter %.sv,$^)

.PHONY: test-v2-transport
test-v2-transport: $(BUILD_DIR)/scaled_checkpoint/Vv2_axi_top_tb $(BUILD_DIR)/ring8/Vv2_axi_top_tb
	$(PYTHON) -m sim.check_transport $^

test-v2-local: test-v2-transport

.PHONY: formal-v2-reader-witness formal-v2-reader-safety
formal-v2-reader-witness formal-v2-reader-safety: | $(BUILD_DIR)
	YOSYS="$(YOSYS)" sh verification/check_reader_depth.sh $(@:formal-v2-reader-%=%) "$(BUILD_DIR)"

# ----- F2 shell (ADR-0017): host bridges, registers, ring and HBM ports -----
F2_BRIDGE_RTL := rtl/f2/f2_host_bridge.sv rtl/f2/f2_word_bridge.sv rtl/memory/axi_lane_adapter.sv
F2_CORE_RTL := $(V2_AXI_RTL) rtl/controller/command_ring.sv $(F2_BRIDGE_RTL) rtl/f2/f2_regs.sv rtl/f2/hbm_port_share.sv rtl/f2/f2_core.sv
F2_TB := rtl/f2/f2_address_map.svh sim/hbm_axi3_model.sv

.PHONY: test-f2-bridges test-f2-core test-f2-core-qwen
test-f2-bridges: $(BUILD_DIR)/f2_bridges/Vf2_bridges_tb
	@set -e; for s in 0 1 2; do $(CHECK_RTL) $< +stall=$$s; done

$(BUILD_DIR)/f2_bridges/Vf2_bridges_tb: $(F2_BRIDGE_RTL) $(F2_TB) sim/f2_bridges_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_bridges_tb \
		--Mdir $(BUILD_DIR)/f2_bridges $(filter %.sv,$^)

test-f2-core: $(BUILD_DIR)/f2_core8/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/f2_seq --head-dim 8 --kv-heads 2 \
		--stream-bytes 1024 --seq-engine --telemetry --decode-steps 3
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/f2_seq +stall=0
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/f2_seq +stall=1 +aborts=40
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/f2_seq +stall=2 +aborts=10
	@set -e; for p in 3 4 15 18; do \
		$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/f2_seq +stall=1 +hbm_fault_port=$$p +hbm_fault_after=30; done

$(BUILD_DIR)/f2_core8/Vf2_core_tb: $(F2_CORE_RTL) $(F2_TB) sim/f2_core_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_core_tb \
		--Mdir $(BUILD_DIR)/f2_core8 $(filter %.sv,$^)

# The product configuration: 128-wide heads, 1,024-slot ring.
test-f2-core-qwen: $(BUILD_DIR)/f2_core128/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/f2_qwen --corrected --stream-bytes 1024
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/f2_qwen +stall=0

$(BUILD_DIR)/f2_core128/Vf2_core_tb: $(F2_CORE_RTL) $(F2_TB) sim/f2_core_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_core_tb -GHEAD_DIM=128 -GRING_LG=10 \
		-GWORDS=8388608 -GCHECK_WORDS=2097152 --Mdir $(BUILD_DIR)/f2_core128 $(filter %.sv,$^)

# The byte key and value cache (ADR-0019): the unit alone, then whole decoders with
# 32-wide and 128-wide heads, one and two queries a head, stalls, resets and bus faults.
.PHONY: test-kv8-unit test-f2-kv8 test-f2-kv8-qwen
test-kv8-unit: $(BUILD_DIR)/kv8_unit_16/Vkv8_unit_tb $(BUILD_DIR)/kv8_unit_32/Vkv8_unit_tb $(BUILD_DIR)/kv8_unit_128/Vkv8_unit_tb
	@set -e; for h in 16 32 128; do \
		PYTHONPATH=. $(PYTHON) sim/kv8_vectors.py $(BUILD_DIR)/kv8_$$h --head-dim $$h --positions 300 --seed $$h; \
		for g in 0 40; do $(CHECK_RTL) $(BUILD_DIR)/kv8_unit_$$h/Vkv8_unit_tb +vectors=$(BUILD_DIR)/kv8_$$h +gaps=$$g; done; done

$(BUILD_DIR)/kv8_unit_%/Vkv8_unit_tb: rtl/attention/kv8_unit.sv sim/kv8_unit_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module kv8_unit_tb -GHEAD_DIM=$* \
		-GSCRATCH_LATENCY=$(if $(filter 32,$*),1,$(if $(filter 16,$*),2,3)) --Mdir $(BUILD_DIR)/kv8_unit_$* $^

test-f2-kv8: $(BUILD_DIR)/f2_kv8_32/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/kv8_pair --head-dim 32 --kv-heads 1 --qk-norm \
		--stream-bytes 1024 --seq-engine --telemetry --decode-steps 12 --byte-cache
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/kv8_single --head-dim 32 --kv-heads 2 \
		--stream-bytes 1024 --seq-engine --telemetry --decode-steps 3 --byte-cache
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/kv8_pair +stall=0
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/kv8_pair +stall=1 +aborts=40
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/kv8_single +stall=2 +aborts=10
	@set -e; for p in 0 1 2 4 5; do \
		$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/kv8_pair +stall=1 +hbm_fault_port=$$p +hbm_fault_after=30; done

test-f2-kv8-qwen: $(BUILD_DIR)/f2_kv8_128/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/kv8_qwen --corrected --stream-bytes 1024 --byte-cache
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/kv8_qwen +stall=0

$(BUILD_DIR)/f2_kv8_%/Vf2_core_tb: $(F2_CORE_RTL) $(F2_TB) sim/f2_core_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_core_tb -GHEAD_DIM=$* -GKV8=1 -GINPUTS=4 -GRING_LG=10 \
		-GWORDS=8388608 -GCHECK_WORDS=2097152 --Mdir $(BUILD_DIR)/f2_kv8_$* $(filter %.sv,$^)

# Two position lanes and the batched commands (ADR-0021, ADR-0022): the vector unit against
# the commands it replaces, then decoders with prompt pairs, right and wrong guesses and two
# requests at once, with stalls, resets and bus faults.
.PHONY: test-batched-ops test-f2-lanes test-f2-lanes-qwen
test-batched-ops: $(BUILD_DIR)/batched_128_16/Vbatched_ops_tb $(BUILD_DIR)/batched_32_4/Vbatched_ops_tb
	@set -e; for b in $^; do $(CHECK_RTL) $$b; done

$(BUILD_DIR)/batched_%/Vbatched_ops_tb: rtl/arith/reciprocal_pipe.sv rtl/arith/div_seq.sv rtl/controller/v2_scaled_ops.sv sim/batched_ops_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module batched_ops_tb -GHEAD_DIM=$(word 1,$(subst _, ,$*)) \
		-GVLANES=$(word 2,$(subst _, ,$*)) -GSCRATCH_LATENCY=$(if $(filter 32_4,$*),1,3) --Mdir $(BUILD_DIR)/batched_$* $^

F2_LANES := --head-dim 32 --qk-norm --stream-bytes 1024 --seq-engine --telemetry --byte-cache --pass-inputs 4 --sides 2
test-f2-lanes: $(BUILD_DIR)/f2_lanes_32/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/lanes_guess $(F2_LANES) --corrected --plain-weights \
		--batched --kv-heads 1 --decode-steps 9 --turns guesses
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/lanes_pair $(F2_LANES) --corrected --plain-weights \
		--batched --kv-heads 1 --decode-steps 12
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/lanes_requests $(F2_LANES) --corrected --plain-weights \
		--batched --kv-heads 2 --decode-steps 5 --turns requests
	PYTHONPATH=. $(PYTHON) sim/scaled_decoder_fixture.py $(BUILD_DIR)/lanes_plain $(F2_LANES) --corrected --kv-heads 2 --decode-steps 3
	@set -e; for f in guess pair requests plain; do $(CHECK_RTL) $< +decoder=$(BUILD_DIR)/lanes_$$f +stall=0; done
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/lanes_guess +stall=1 +aborts=20
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/lanes_requests +stall=2 +aborts=8
	@set -e; for p in 0 2 5; do \
		$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/lanes_guess +stall=1 +hbm_fault_port=$$p +hbm_fault_after=30; done

# Guesses made on the chip and steps chosen by the card driver while it runs (ADR-0023).
.PHONY: test-f2-live $(LIVE)
LIVE := $(foreach s,0 2,$(foreach c,0 1 2 6 7 16,live-$(s)-$(c)))
test-f2-live: $(LIVE)
$(LIVE): $(BUILD_DIR)/f2_lanes_32/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.live_guess_check $< $(word 3,$(subst -, ,$@)) +stall=$(word 2,$(subst -, ,$@))

# The same with one attend for all heads (ADR-0025).
SPANS_LIVE := $(foreach s,0 2,$(foreach c,32 33 36 38,spans-live-$(s)-$(c)))
.PHONY: $(SPANS_LIVE)
test-f2-spans: $(SPANS_LIVE)
$(SPANS_LIVE): $(BUILD_DIR)/f2_lanes_128/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.live_guess_check $< $(word 4,$(subst -, ,$@)) +stall=$(word 3,$(subst -, ,$@))

test-f2-lanes-qwen: $(BUILD_DIR)/f2_lanes_128/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/lanes_qwen --corrected --plain-weights --stream-bytes 1024 \
		--byte-cache --pass-inputs 4 --sides 2 --batched
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/lanes_qwen +stall=0

$(BUILD_DIR)/f2_lanes_%/Vf2_core_tb: $(F2_CORE_RTL) $(F2_TB) sim/f2_core_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_core_tb -GHEAD_DIM=$* -GKV8=1 -GINPUTS=4 -GSIDES=2 -GBATCHED=1 \
		-GRING_LG=10 -GWORDS=8388608 -GCHECK_WORDS=2097152 --Mdir $(BUILD_DIR)/f2_lanes_$* $(filter %.sv,$^)

# All heads of a layer in one attend (ADR-0025): entries must be whole beats, so heads are 128 wide.
.PHONY: test-f2-spans $(SPANS)
SPANS := $(foreach c,0:aborts=0 1:aborts=20 2:aborts=8 \
	$(foreach f,0-30 0-100 1-60 2-200 3-45 5-150,1:hbm_fault_port=$(word 1,$(subst -, ,$f)):hbm_fault_after=$(word 2,$(subst -, ,$f))) \
	$(foreach f,0-0 0-9 4-3 8-5 12-1,1:hbm_fault_writes=1:hbm_fault_port=$(word 1,$(subst -, ,$f)):hbm_fault_after=$(word 2,$(subst -, ,$f))),spans+stall=$(subst :,+,$c))
test-f2-spans: $(SPANS) spans-apart
$(BUILD_DIR)/spans.sizes: $(BUILD_DIR)/f2_lanes_128/Vf2_core_tb sim/spans_fixture.py compiler/scaled_decoder.py compiler/codegen.py
	PYTHONPATH=. $(PYTHON) sim/spans_fixture.py $(BUILD_DIR)/spans
$(SPANS): $(BUILD_DIR)/spans.sizes
	$(CHECK_RTL) $(BUILD_DIR)/f2_lanes_128/Vf2_core_tb +decoder=$(BUILD_DIR)/spans $(addprefix +,$(wordlist 2,9,$(subst +, ,$@)))
.PHONY: spans-apart
spans-apart: $(BUILD_DIR)/f2_lanes_128/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/spans_fixture.py $(BUILD_DIR)/spans_apart --apart
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/spans_apart +stall=0

# The same with the two-stage output head (ADR-0024); case 14 also copies guesses.
.PHONY: test-f2-pick $(PICKS)
PICKS := $(foreach r,0-9 0-11 2-10 2-14 0-25 2-30,pick-$(r))
test-f2-pick: $(PICKS)
$(PICKS): $(BUILD_DIR)/f2_pick/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.live_guess_check $< $(word 3,$(subst -, ,$@)) +stall=$(word 2,$(subst -, ,$@))
# The configuration of the card image: 128-wide heads, two-stage head, all heads in one attend (interface 6).
.PHONY: $(PICKS_WIDE)
PICKS_WIDE := $(foreach r,0-41 0-43 2-41 0-57,pick-wide-$(r))
test-f2-pick: $(PICKS_WIDE)
$(PICKS_WIDE): $(BUILD_DIR)/f2_pick_128/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.live_guess_check $< $(word 4,$(subst -, ,$@)) +stall=$(word 3,$(subst -, ,$@))
$(BUILD_DIR)/f2_pick_128/Vf2_core_tb: $(F2_CORE_RTL) $(F2_TB) sim/f2_core_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_core_tb -GHEAD_DIM=128 -GKV8=1 -GINPUTS=4 -GSIDES=2 -GBATCHED=1 \
		-GPICK=1 -GRING_LG=10 -GWORDS=8388608 -GCHECK_WORDS=2097152 --Mdir $(BUILD_DIR)/f2_pick_128 $(filter %.sv,$^)

.PHONY: test-top-two
test-top-two: $(BUILD_DIR)/top_two/Vtop_two_tb
	$(CHECK_RTL) $<
$(BUILD_DIR)/top_two/Vtop_two_tb: rtl/controller/vector_side.sv sim/top_two_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module top_two_tb --Mdir $(BUILD_DIR)/top_two $(filter %.sv,$^)

# Three position lanes and a second guesser (ADR-0027). The last cases have the configuration of the card image (interface 7).
.PHONY: test-f2-three $(THREES)
THREES := $(foreach r,0-64 0-65 2-66 0-67 0-68 30-69 0-70 0-71 0-80 0-83,three-32-$(r)) \
	$(foreach r,0-72 2-75 0-78 0-88 30-91 0-95,three-32p-$(r)) $(foreach r,0-105 2-107 0-111 0-120 30-121 0-123 0-127,three-128p-$(r))
test-f2-three: $(THREES)
# Every intermediate value of all lanes in a prompt of threes, at full width, then aborted runs and failing HBM ports.
.PHONY: three-qwen three-faults
test-f2-three: three-qwen three-faults
three-qwen: $(BUILD_DIR)/f2_three_128p/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/qwen_shape_fixture.py $(BUILD_DIR)/three_qwen --corrected --plain-weights --stream-bytes 1024 \
		--byte-cache --pass-inputs 6 --sides 3 --batched
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/three_qwen +stall=0
three-faults: $(BUILD_DIR)/f2_three_128p/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) sim/spans_fixture.py $(BUILD_DIR)/three_spans --sides 3
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/three_spans +stall=0 +aborts=20
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/three_spans +stall=2 +aborts=8
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/three_spans +stall=1 +hbm_fault_port=1 +hbm_fault_after=60
	$(CHECK_RTL) $< +decoder=$(BUILD_DIR)/three_spans +stall=1 +hbm_fault_writes=1 +hbm_fault_port=4 +hbm_fault_after=3
# One program that stays on the card and serves several requests (ADR-0028).
.PHONY: test-f2-resident
# Not .PHONY: make skips pattern rules for phony targets, and reports success.
RESIDENT := $(foreach r,0-64 2-69 0-200 2-201,resident-32-$(r)) $(foreach r,0-78 30-91,resident-32p-$(r)) $(foreach r,0-105 2-120 0-127,resident-128p-$(r))
test-f2-resident: $(RESIDENT)
resident-32-%: $(BUILD_DIR)/f2_three_32/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.resident_check $< $(word 2,$(subst -, ,$*)) +stall=$(word 1,$(subst -, ,$*))
resident-32p-%: $(BUILD_DIR)/f2_three_32p/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.resident_check $< $(word 2,$(subst -, ,$*)) +stall=$(word 1,$(subst -, ,$*))
resident-128p-%: $(BUILD_DIR)/f2_three_128p/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.resident_check $< $(word 2,$(subst -, ,$*)) +stall=$(word 1,$(subst -, ,$*))
three-32-%: $(BUILD_DIR)/f2_three_32/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.live_guess_check $< $(word 2,$(subst -, ,$*)) +stall=$(word 1,$(subst -, ,$*))
three-32p-%: $(BUILD_DIR)/f2_three_32p/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.live_guess_check $< $(word 2,$(subst -, ,$*)) +stall=$(word 1,$(subst -, ,$*))
three-128p-%: $(BUILD_DIR)/f2_three_128p/Vf2_core_tb
	PYTHONPATH=. $(PYTHON) -m sim.live_guess_check $< $(word 2,$(subst -, ,$*)) +stall=$(word 1,$(subst -, ,$*))
$(BUILD_DIR)/f2_three_%/Vf2_core_tb: $(F2_CORE_RTL) $(F2_TB) sim/f2_core_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_core_tb -GHEAD_DIM=$(patsubst %p,%,$*) -GKV8=1 -GINPUTS=6 -GSIDES=3 -GBATCHED=1 \
		-GPICK=$(if $(findstring p,$*),1,0) -GRING_LG=10 -GWORDS=8388608 -GCHECK_WORDS=2097152 --Mdir $(BUILD_DIR)/f2_three_$* $(filter %.sv,$^)
$(BUILD_DIR)/f2_pick/Vf2_core_tb: $(F2_CORE_RTL) $(F2_TB) sim/f2_core_tb.sv Makefile | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -Irtl/f2 -j 4 --top-module f2_core_tb -GHEAD_DIM=32 -GKV8=1 -GINPUTS=4 -GSIDES=2 -GBATCHED=1 \
		-GPICK=1 -GRING_LG=10 -GWORDS=8388608 -GCHECK_WORDS=2097152 --Mdir $(BUILD_DIR)/f2_pick $(filter %.sv,$^)

test-rtl: test-kv8-unit test-f2-kv8 test-batched-ops test-f2-lanes test-f2-spans test-f2-live test-f2-pick test-top-two test-f2-three test-f2-resident

# The weight engine alone, against exact arithmetic (ADR-0018): four words a cycle from a
# one-cycle scratch, and eight from the two-cycle scratch of the F2 build.
.PHONY: test-wide-gemv
test-wide-gemv: $(BUILD_DIR)/wide_gemv_4/Vwide_gemv_tb $(BUILD_DIR)/wide_gemv_8/Vwide_gemv_tb $(BUILD_DIR)/wide_gemv_pick/Vwide_gemv_tb $(BUILD_DIR)/wide_gemv_three/Vwide_gemv_tb
	@set -e; for x in $^; do $(CHECK_RTL) $$x; done

$(BUILD_DIR)/wide_gemv_pick/Vwide_gemv_tb: rtl/compute/wide_gemv.sv sim/wide_gemv_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module wide_gemv_tb -GREAD_WORDS=8 -GREAD_LATENCY=3 -GINPUTS=4 -GPICK=1 \
		--Mdir $(BUILD_DIR)/wide_gemv_pick $^
$(BUILD_DIR)/wide_gemv_three/Vwide_gemv_tb: rtl/compute/wide_gemv.sv sim/wide_gemv_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module wide_gemv_tb -GREAD_WORDS=8 -GREAD_LATENCY=3 -GINPUTS=6 -GPICK=1 \
		--Mdir $(BUILD_DIR)/wide_gemv_three $^
$(BUILD_DIR)/wide_gemv_%/Vwide_gemv_tb: rtl/compute/wide_gemv.sv sim/wide_gemv_tb.sv | $(BUILD_DIR)
	$(VERILATOR) --binary --timing -Wno-fatal -j 4 --top-module wide_gemv_tb -GREAD_WORDS=$* -GREAD_LATENCY=$(if $(filter 8,$*),2,1) \
		--Mdir $(BUILD_DIR)/wide_gemv_$* $^

# The card driver itself, operating the simulated design over a pipe.
.PHONY: test-f2-driver
test-f2-driver: $(BUILD_DIR)/f2_core8/Vf2_core_tb
	$(PYTHON) -m sim.f2_cosim $<

test-rtl: test-f2-bridges test-f2-core test-f2-driver test-wide-gemv

# Sources of the F2 build, for f2/cl/setup_cl.sh.
.PHONY: print-f2-rtl
print-f2-rtl:
	@echo $(F2_CORE_RTL)
