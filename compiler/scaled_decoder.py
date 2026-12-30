"""Lower the scaled Q16 decoder to AXI commands and signed INT8 GEMV."""

from array import array

import numpy as np

from .codegen import COUNTER_NAMES, LANE_MODES, SEQ_FIELDS, SEQ_MODES, emit_hardware_v1, seq_geometry
from .decoder import DecoderProgram, LiveSteps, ResidentSteps, TripleSteps, position_template
from .isa import Instr
from .scaled_integer import ScaledIntegerDecoder, cache_shifts, feed_forward_parts, layer_windows
from .two_stage_head import GROUP, QUICK, head_image

WIDE_STREAM_BYTES = 1024                           # one beat of all 32 HBM ports (ADR-0018)
BYTE_CACHE_BLOCK = 32768                           # caches of bytes fill whole blocks (ADR-0019)


def turn_lanes(words):
    """Memory order of a byte cache: 512-byte pieces rotate over the eight lanes."""
    return np.asarray(words).reshape(-1, 8, 8, 128).swapaxes(1, 2).reshape(-1)


def stream_tokens(stream_bytes):
    """Inputs one weight pass can serve (rtl STREAM_TOKENS)."""
    return 2 if stream_bytes == WIDE_STREAM_BYTES else 4


def spread_ports(image):
    """Reorder a weight image of wide beats for f2_address_map.svh.

    Bytes 32i to 32i+31 of every beat must lie in pseudo-channel i. In each 128 KB
    block, logical 4 KB chunk c lies in pseudo-channel 4 * (c % 8) + c // 8.
    """
    ports, chunk = 32, 4096
    beats = np.frombuffer(image, dtype=np.uint8).reshape(-1, chunk // 32, ports, 32)
    order = [4 * (c % 8) + c // 8 for c in range(ports)]
    return beats.transpose(0, 2, 1, 3)[:, order].tobytes()


def tied_corrections(embedding, rows, scales):
    """Lossless byte corrections to the existing row-scaled head."""
    n, d = rows.shape
    if d % 4 or embedding.shape != rows.shape or scales.shape != (n,):
        raise ValueError('invalid tied head dimensions')
    records = np.empty((n, d // 4 + 1), dtype='<u4')
    for start in range(0, n, 2048):
        span = slice(start, start + 2048)
        step = (scales[span].astype(np.int64) + 8192) >> 14
        delta = embedding[span].astype(np.int64) - rows[span] * step[:, None]
        if np.any(step < 0) or delta.min() < -128 or delta.max() > 127:
            raise ValueError('embedding correction exceeds signed byte')
        records[span, 0] = step
        records[span, 1:] = np.ascontiguousarray(delta, dtype=np.int8).view('<u4')
    return records


def compile_scaled_decoder(spec, weights, prompt, decode_steps, config, *,
                           lanes=16, matrix_columns=8, capture_intermediates=False,
                           step_configs=None, stream_bytes=None, telemetry=False,
                           fuse_scales=True, prefill_batch=4, seq_engine=False, capture_logits=True,
                           turns=None, pass_inputs=None, sides=1, batched=False, guesser=None, joined=False, spans=False,
                           resident=False):
    """Compile causal prefill and greedy feedback with external AXI KV storage.

    With ``stream_bytes=None`` per-row weights are DMA-staged through a reusable
    scratch window and multiplied by the column array (GEMV), and the whole
    embedding table is resident in scratch. With ``stream_bytes`` set, weight
    rows are padded to that beat width, streamed from the wide port into
    STREAM_GEMV, and each token's embedding row is fetched with DMA_GATHER, so
    neither weights nor the embedding table occupy scratch. Arithmetic is
    identical in both modes.

    A single KV head history is staged per attention group. The most recent
    key and value are stored before the history is fetched. ``telemetry``
    appends a COUNTER_SNAPSHOT and DMA_STORE after every token; the external
    addresses are returned in ``DecoderProgram.telemetry``.

    With streaming and ``fuse_scales`` (default), each matrix is stored as
    groups of ``stream_bytes // 4`` rows preceded by one beat of Q30 row
    scales, and STREAM_GEMV_Q16 writes restored Q16 outputs directly: no
    scale DMA, no INT32 accumulator buffer and no separate requantise pass.
    Accumulator observations are then unavailable by construction.

    Fused streaming also batches up to ``prefill_batch`` prompt positions
    layer-major: one STREAM_GEMV_Q16 weight pass serves the whole batch,
    keys and values of the batch are stored before one history load, and
    each token attends over its own causal prefix. Every prompt position
    still produces its logits and token, so observations are unchanged.
    One SYNC ends each batch; ``DecoderProgram.prefill_syncs`` counts them.

    With ``seq_engine`` the sequence state engine (ADR-0014) owns the KV cache:
    each layer gets SEQ_CFG descriptors for the same external layout, every
    token's keys and values are written by one SEQ_APPEND per layer, and each
    group of up to eight queries shares a SEQ_ATTEND stream of KV history
    from external memory into the attention unit. No history is staged in
    scratch. Arithmetic and every observation are unchanged.

    Wide streams (ADR-0018) load each layer's normalization gains with PREFETCH,
    in the background of the matrix pass before they are needed. Without
    ``capture_logits`` the output head's rows are not stored, only its tokens.

    ``turns`` interleaves several requests. ``prompt`` and ``decode_steps`` then hold
    one entry per request, and each turn is a list of (request, positions): those
    requests' next prompt positions, or next generated one, run as one batch that
    shares every weight pass and ends in a SYNC. Every request has its own KV cache;
    before a layer serves another request its cache addresses are rewritten. Observations are named ``r<request>.t<position>``.
    Results are those of each request alone.

    A turn of (request, positions, guess) runs the next generated position together with
    the one after it, whose token is taken to be ``guess``. Two positions keep both: the
    guess must equal the token the first position picks, which the caller checks. One
    position discards the second, whose cache entry the next turn overwrites.

    With ``sides=2`` (ADR-0021) the two positions of a batch have the same scratch addresses on
    two scratch memories, and each command serves both. ``batched`` uses the commands of ADR-0022.
    Observations are unchanged by either.

    ``joined`` runs matrices that read the same input as one pass (Q, K and V; gate and up), and rotates queries
    and keys with one command. It needs ``batched``, one position a side and rows in whole scale groups, else
    passes stay apart. Weights, results and the hardware are the same.

    ``spans`` gives all heads of a layer to one SEQ_ATTEND (ADR-0025), which needs the byte cache, at most two
    queries a key/value head, and a chip image that knows it. Results are the same.

    ``guesser`` (ADR-0023, a GuesserReference) compiles one step for every generated position but
    the last, which the caller chooses between while the program runs: ``DecoderProgram.live``.
    ``commands`` then end with the prompt, and only prompt tokens and caches are observed.

    With ``sides=3`` (ADR-0027, six inputs a pass) a guesser with a second network compiles steps of three positions,
    ``DecoderProgram.live`` being TripleSteps. Prompts run in threes, and their last positions alone.

    ``resident`` (ADR-0028) makes a program of three lanes that serves any number of requests without being loaded again:
    ``commands`` only prepare the core, and ``DecoderProgram.live`` is a ResidentSteps, whose parts run at any position of
    up to len(prompt) + decode_steps. The prompt given here is not used; the host writes each request's own.

    With ``head_basis`` in the spec (ADR-0024) one command picks each token from a short list of the
    head's rows, and prompt positions before the last pick none. The reference is ``model.token``.
    """
    streaming = stream_bytes is not None
    wide = stream_bytes == WIDE_STREAM_BYTES
    if wide and not (fuse_scales and seq_engine):
        raise ValueError('wide streams need fused scales and the sequence engine')
    # The image's INPUTS; the first wide images serve two.
    pass_tokens = pass_inputs or stream_tokens(stream_bytes)
    if pass_tokens not in (2, 4) and (pass_tokens, sides) != (6, 3):
        raise ValueError('a weight pass serves two or four inputs, or six on three sides')
    if sides == 3 and (pass_tokens != 6 or turns is not None or not batched or guesser is not None and not guesser.second):
        raise ValueError('three sides need six inputs a pass, batched commands, one request and a second guesser')
    if sides not in (1, 2, 3) or (sides > 1 and (not wide or spec.get('kv_shifts') is None)):
        raise ValueError('a second side needs wide streams and the byte cache')
    if batched and not (wide and pass_tokens >= 4):
        raise ValueError('batched commands need wide streams and at least four inputs a pass')
    if joined and not batched:
        raise ValueError('joined passes need batched commands')
    if spans and not (seq_engine and spec.get('kv_shifts') is not None and spec['n_heads'] <= 2 * spec['n_kv_heads'] and spec.get('pair_queries', True)):
        raise ValueError('one attend for all heads needs the byte cache and at most two queries a head')
    if guesser is not None and (sides == 1 or not batched or turns is not None or capture_logits or capture_intermediates
                                or decode_steps < 2 or not spec.get('compact_tied') or spec.get('weight_correction', True)
                                or max(guesser.words) >= spec['vocab'] or len(guesser.constants['first']) != spec['d_model']):
        raise ValueError('a guesser needs two sides, batched commands, one weight image and one request')
    if resident and (guesser is None or sides != 3 or telemetry or len(prompt) + decode_steps < 7):
        raise ValueError('a resident program needs three lanes, guessers, room for 7 positions and no counter snapshots')
    two_stage = spec.get('head_basis') is not None
    if two_stage and (not wide or not batched or not spec.get('compact_tied') or capture_logits or capture_intermediates
                      or spec['d_model'] != 1024 and sides == 1):
        raise ValueError('a two-stage head needs batched commands, tied weights, no logits, and rows of a beat or two sides')
    prefill_batch = min(prefill_batch, 3 if sides == 3 else stream_tokens(stream_bytes))
    sequence_bytes = min(stream_bytes or 32, 128)      # the lanes keep their beat
    if streaming and (type(stream_bytes) is not int or stream_bytes < 4
                      or stream_bytes & (stream_bytes - 1)):
        raise ValueError('stream width must be a power-of-two byte count')
    packed = ScaledIntegerDecoder(spec, weights)
    if guesser is not None:
        packed.matrices.update({f'guesser.{name}': pair for name, pair in guesser.matrices.items()})
    d, ff = spec['d_model'], spec['d_ff']
    heads, kv_heads, hd = spec['n_heads'], spec['n_kv_heads'], spec['head_dim']
    vocab, layers = spec['vocab'], spec['n_layers']
    requests = [(tuple(prompt), decode_steps)] if turns is None else [
        (tuple(p), n) for p, n in zip(prompt, decode_steps, strict=True)]
    if not requests or any(
            not p or any(type(token) is not int or not 0 <= token < vocab for token in p)
            or type(n) is not int or n < 0 for p, n in requests):
        raise ValueError('invalid prompt or decode length')
    steps = max(len(p) + n for p, n in requests)
    all_tokens = [token for p, _ in requests for token in p]
    if turns is not None and (not seq_engine or not stream_bytes or not fuse_scales or step_configs is not None
                              or spec.get('seq_block_order') is not None
                              or any(w is not None for w in layer_windows(spec))):
        raise ValueError('interleaved requests need fused streaming, the sequence engine and full caches')
    if steps > min(spec['seq'], spec.get('score_words', 4096) if seq_engine else 4096):
        raise ValueError('decode exceeds KV capacity')
    if step_configs is not None and len(step_configs) != steps:
        raise ValueError('step configurations must cover the entire sequence')

    attention_width = hd * heads
    kv_width = hd * kv_heads
    windows = layer_windows(spec)
    if any(w is not None for w in windows) and not seq_engine:
        raise ValueError('sliding-window layers need the sequence state engine')
    # A sliding layer keeps a power-of-two ring; a full layer one slot per step.
    # A batched prefill appends the whole batch before the first of its
    # positions attends, so the ring also holds the batch's newer positions.
    ring_batch = prefill_batch if streaming and fuse_scales and step_configs is None else 1
    slots = [steps if w is None else 1 << (w + ring_batch - 2).bit_length() for w in windows]
    # Packed entries take a quarter of the words.
    shifts = cache_shifts(spec)
    if shifts is not None and (not wide or hd > 128 or any(w is not None for w in windows)):
        raise ValueError('a byte cache needs wide streams and full layers')
    entry_words = kv_width if shifts is None else kv_width // 4
    # Explicit physical IDs use the product table geometry, 32 positions
    # per block and 128 distinct IDs. The pool is shared across layers.
    pages = spec.get('seq_block_order')
    sequence = 0
    storage_slots = slots
    if pages is not None:
        if not seq_engine:
            raise ValueError('paged schedules need the sequence engine')
        if (not isinstance(pages, (list, tuple)) or not pages
                or any(type(i) is not int or not 0 <= i < 128 for i in pages)
                or len(set(pages)) != len(pages) or 32 * len(pages) < max(slots)):
            raise ValueError('invalid or undersized sequence block order')
        sequence = 1
        storage_slots = [32 * (max(pages) + 1)] * layers
    shapes = {
        'self_attn.q_proj': (attention_width, d), 'self_attn.k_proj': (kv_width, d),
        'self_attn.v_proj': (kv_width, d), 'self_attn.o_proj': (d, attention_width),
        **{part + kind: (d, ff) if kind == 'down_proj' else (ff, d) for part in feed_forward_parts(spec) for kind in ('gate_proj', 'up_proj', 'down_proj')},
    }
    weight_capacity = max(r * ((c + 3) // 4) for r, c in [*shapes.values(), (vocab, d)])
    # Signed INT8 activation quantization uses [-127, 127]. Keeping matrix
    # columns within the descriptor also bounds worst-case accumulation to INT32.
    staged = () if streaming else (vocab * d, weight_capacity)
    if max(*staged, d, ff, 0 if streaming and fuse_scales else vocab, len(all_tokens)) > 65535:
        raise ValueError('model tensors exceed scaled command capacity')

    schedule = []
    # Avoid allocating a Python object for every external word.
    memory = array('I')
    observations = {}
    scratch_size = 0

    def scratch(words):
        nonlocal scratch_size
        base = scratch_size
        scratch_size += words
        if scratch_size > 65536:
            raise ValueError('scaled decoder scratchpad capacity exceeded')
        return base

    def external(words, align=4):
        while (len(memory) * 4) % align:
            memory.append(0)
        address = len(memory) * 4
        if isinstance(words, np.ndarray):
            memory.frombytes(np.asarray(words, dtype=np.uint32).tobytes())
        elif isinstance(words, array):
            memory.extend(words)
        else:
            memory.extend(int(value) & 0xffffffff for value in words)
        return address

    def emit(opcode, target, **meta):
        schedule.append(Instr(opcode, target, meta))

    def load(target, address, base, words):
        emit('DMA_LOAD', target, address=address, local=base, words=words)

    selected = 'both'
    twin, each = False, 0                          # the running batch: on two sides, positions a side

    def lane(i):
        lane_mode('abc'[i])

    def lane_mode(name):
        nonlocal selected
        if sides > 1 and selected != name:
            selected = name
            emit('LANE_MODE', name, mode=LANE_MODES[name])

    def store(target, address, base, words):
        emit('DMA_STORE', target, address=address, local=base, words=words)

    def observe(name, base, words, *, required=False, side=0):
        if (required and (capture_logits or not name.endswith('lm_head.weight'))) or capture_intermediates:
            address = external([0] * words)
            before = selected
            if side:
                lane(side)
            store(name, address, base, words)
            lane_mode(before)
            observations[name] = (address // 4, words)

    def observe_each(names, bases, words, **fields):
        """The same region of every position: bases of one side, positions of both."""
        for i, name in enumerate(names):
            observe(name, bases[i % each], words, side=i // each, **fields)

    def strided(base, words):
        return [base + b * words for b in range(each)]

    def vector(name, op, source, output, count, **fields):
        emit('VECTOR_OP', name, op=op, source=source, output=output, count=count, **fields)

    def constant(name):
        return external(packed.constants[name].reshape(-1))

    fused = streaming and fuse_scales

    corrected = bool(spec.get('residual_projection'))
    if corrected and not fused:
        raise ValueError('residual projection requires fused streaming')
    corrections = {}

    def matrix(name, rows, columns):
        byte_weights, row_scales = packed.matrices[name]
        row_bytes = (-(-columns // stream_bytes) * stream_bytes if streaming
                     else 4 * ((columns + 3) // 4))
        padded = np.zeros((rows, row_bytes), dtype=np.uint8)
        padded[:, :columns] = byte_weights
        row_words = padded.reshape(rows, -1, 4).copy().view('<u4').reshape(rows, -1)
        if fused:
            group = stream_bytes // 4
            words = array('I')
            for first in range(0, rows, group):
                scales = [int(x) for x in row_scales[first:first + group]]
                words.extend(scales + [0] * (group - len(scales)))
                words.frombytes(row_words[first:first + group].tobytes())
            address = external(words, align=stream_bytes)
            if name + '.low' in packed.matrices:
                corrections[address] = matrix(name + '.low', rows, columns)[0]
            return address, None, rows, columns, None
        address = external(row_words.reshape(-1), align=stream_bytes if streaming else 4)
        return address, external(row_scales), rows, columns, rows * row_bytes // 4

    # All weights come first, so a wide image can be reordered as one region.
    matrices = [{name: matrix(f'model.layers.{layer}.{name}.weight', *shape) for name, shape in shapes.items()}
                for layer in range(layers)]
    if two_stage:
        head_basis = matrix('head_basis', QUICK, d)
        groups_of_head = vocab // GROUP
        pick_address = external(head_image(packed.quick, *packed.matrices['lm_head.weight'], packed.order), align=2 * stream_bytes)
    else:
        vocabulary = matrix('lm_head.weight', vocab, d)
    if guesser is not None:
        guess_matrices = {name: matrix(f'guesser.{name}', *pair[0].shape) for name, pair in guesser.matrices.items()}
    if wide:
        external([], align=32 * 4096)
        memory = array('I', spread_ports(memory))
    def cache_words(slots):
        words = slots * entry_words
        return words if shifts is None else -(-words * 4 // BYTE_CACHE_BLOCK) * BYTE_CACHE_BLOCK // 4

    def region(slots):
        align = BYTE_CACHE_BLOCK if shifts is not None else 4096 if wide else 4
        return external([0] * cache_words(slots), align=align)

    norms = []
    cache = []
    shift_tables = []                              # key shifts of every head, then value shifts
    for layer in range(layers):
        prefix = f'model.layers.{layer}.'
        norms.append([constant(prefix + name + '.weight')
                      for name in ('input_layernorm', 'post_attention_layernorm')])
        if spec.get('qk_norm'):
            norms[-1].append(external([*packed.constants[prefix + 'self_attn.q_norm.weight'].flat,
                                       *packed.constants[prefix + 'self_attn.k_norm.weight'].flat]))
        if shifts is not None:
            shift_tables.append(external(shifts[layer].astype(np.uint8).reshape(-1).view('<u4')))
        cache.append([region(storage_slots[layer]) for _ in range(2)])
    caches = [cache] + [[[region(steps) for _ in range(2)] for _ in range(layers)] for _ in requests[1:]]
    gain_final = constant('model.norm.weight')

    # Prompt positions are processed in batches that share each weight pass
    # (fused streaming only; per-position reconfiguration keeps batch 1).
    batch = prefill_batch if fused and step_configs is None else 1
    if type(batch) is not int or not 1 <= batch <= 4:
        raise ValueError('prefill batch must be 1 to 4 tokens')

    if sides > 1 and batch != sides:
        raise ValueError('every side holds one position of a batch')
    held = batch // sides                          # positions with a scratch region of their own

    def per_token(words):
        return [scratch(words) for _ in range(held)]

    table = scratch(4097)
    gate_table = table if packed.activation == 'swiglu' else scratch(4097)
    embedding = None if streaming else scratch(vocab * d)
    tokens = scratch(3 if resident else len(all_tokens))
    first_token = [tokens + sum(len(p) for p, _ in requests[:r]) for r in range(len(requests))]
    next_tokens = [scratch(1) for _ in requests]
    guessed = (scratch(1) if guesser is not None or turns is not None and any(len(e) == 3 for turn in turns for e in turn)
               else None)                          # next to the next token: a live start loads both
    outcome = scratch(21 if sides == 3 else 4) if guesser is not None else None
    spare_names = scratch(2) if guesser is not None and sides == 3 else None        # what the host's own guesses are called
    outcome_words = 21 if sides == 3 else 4
    token_out = scratch(batch)
    weights_base = None if streaming else scratch(weight_capacity)
    counters = scratch(2 * len(COUNTER_NAMES)) if telemetry else None
    telemetry_addresses = []
    scales = None if fused else scratch(max(d, attention_width, ff, vocab))
    accumulators = None if fused else scratch(max(d, attention_width, ff, vocab))
    packed_input = scratch(held * ((max(d, attention_width, ff) + 3) // 4))
    if corrected:
        # Next to the high parts, so one weight pass can serve both.
        widest = max(d, attention_width, ff)
        low_input = scratch(held * ((widest + 3) // 4))
    step = scratch(batch)
    if corrected:
        low_step = scratch(batch)
    coefficients = per_token(hd)
    gains = scratch(max(d, hd))
    qk_norm = bool(spec.get('qk_norm'))
    if wide and qk_norm:
        head_gains = scratch(2 * hd)               # outside the workspace: loaded behind a matrix pass
    if shifts is not None:
        shift_table = scratch(2 * entry_words)
    epsilon = scratch(1)
    if two_stage:
        quick_input, picked = scratch(held * QUICK // 4), scratch(batch)
        # A pick reads whole beats of 1,024 bytes.
        exact_input = packed_input if d == 1024 else scratch(256)
    if guesser is not None and guesser.middles:
        if guesser.middles[-1] >= layers:
            raise ValueError('a guesser reads states between layers')
        unit_gains = scratch(d)
        middle = {layer: (scratch(d // 4), scratch(1)) for layer in guesser.middles}      # bytes, their step
    if guesser is not None and sides == 3:
        ahead_sum = scratch(d)
    hidden = [per_token(d), per_token(d)]
    norm = per_token(d)
    residual = per_token(d)
    # Commands retire in order. Attention, MLP and the output head can
    # reuse a single workspace, with residuals kept live across phases.
    workspace = scratch_size
    q, k, v = scratch(held * attention_width), scratch(held * kv_width), scratch(held * kv_width)
    if qk_norm:
        qn, kn = per_token(attention_width), per_token(kv_width)
        if not wide:
            head_gains = scratch(2 * hd)
        # All heads have been normalized before rotation starts.
        qr = [q + b * attention_width for b in range(held)]
        kr = [k + b * kv_width for b in range(held)]
        context = qn
    else:
        qr, kr = per_token(attention_width), per_token(kv_width)
        context = [q + b * attention_width for b in range(held)]
    if shifts is not None:
        # The normalized keys are dead once rotated.
        packed_keys = kn if qk_norm else per_token(2 * entry_words)
    if not seq_engine:
        history_keys, history_values = scratch(steps * hd), scratch(steps * hd)
    peak = scratch_size
    scratch_size = workspace
    projected = scratch(held * d)
    peak = max(peak, scratch_size)
    scratch_size = workspace
    gate, up = scratch(held * ff), scratch(held * ff)
    if corrected:
        # Shared with the normalized/rotary phase and the gated result.
        # During a projection only raw Q/K/V or gate/up are still live.
        scratch_size = workspace + held * max(d, attention_width + 2 * kv_width, 2 * ff)
        term = scratch(2 * widest if sides > 1 else (2 if 2 * batch <= pass_tokens else 1) * max(batch, 2) * widest)
        gated = [term + b * ff for b in range(held)]
    else:
        gated = per_token(ff)
    peak = max(peak, scratch_size)
    scratch_size = workspace
    # Tiles start at scale-group boundaries in the fused weight image.
    tile_rows = vocab
    if two_stage:
        peak = max(peak, workspace + held * QUICK)
    elif fused:
        group = stream_bytes // 4
        available = min(65535, (65536 - scratch_size) // held)
        if vocab > available:
            tile_rows = available // group * group
            if not tile_rows:
                raise ValueError('no scratch space for a vocabulary scale group')
    logits = scratch(0 if two_stage else held * tile_rows)
    if guesser is not None:
        if len(guesser.words) > tile_rows and tile_rows != vocab:
            raise ValueError('no scratch space for the scores of the word list')
        peak = max(peak, workspace + max(3 * d, len(guesser.words)))
        if peak > 65536:
            raise ValueError('scaled decoder scratchpad capacity exceeded')
    scratch_size = max(peak, scratch_size)

    def background(target, address, base, words):
        """Load behind the matrix pass that follows; anything else waits for it."""
        if wide:
            emit('PREFETCH', target, address=address, local=base, words=words)

    def normalize(names, sources, address, count, *, loaded=False):
        if not loaded:
            load(names[0] + '.gain', address, gains, d)
        for b in range(each):
            vector(names[b], 'scaled_rmsnorm', sources[b], norm[b], d, auxiliary=gains, extra=epsilon)
        observe_each(names, norm, d)

    def low_parts(count, stride):
        """Where the low parts of a batch live: directly after its high parts when
        both fit in one weight pass, else in their own region."""
        if 2 * count <= pass_tokens:
            return packed_input + each * stride, step + each
        return low_input, low_step

    def quantize(names, sources, count, width, *, correct=True):
        stride = (width + 3) // 4
        if corrected and correct:
            low_packed, low_scale = low_parts(count, stride)
        for b in range(each):
            if batched and corrected and correct:
                vector(names[b], 'scaled_highlow', sources[b], packed_input + b * stride, width, auxiliary=step + b,
                       extra=low_packed + b * stride, table=low_scale + b)
                continue
            vector(names[b], 'scaled_quantize', sources[b], packed_input + b * stride, width,
                   auxiliary=step + b)
            if corrected and correct:
                # Context in QN and gated values in term both free the
                # beginning of the workspace. Other sources leave term free.
                temp = workspace if sources[0] > workspace else term
                vector(names[b] + '.error', 'scaled_remainder', sources[b], temp, width)
                vector(names[b] + '.low', 'scaled_quantize', temp, low_packed + b * stride, width,
                       auxiliary=low_scale + b)

    def projection(names, descriptor, output, count, *, warm_layer=None):
        address, scale_address, rows, columns, weight_words = descriptor
        stride = (columns + 3) // 4
        observe_each([n + '.packed_input' for n in names], strided(packed_input, stride), stride)
        observe_each([n + '.activation_step' for n in names], strided(step, 1), 1)
        if fused:
            size = each * rows                     # results behind each other on a side
            if warm_layer is not None and turns is None:
                beats = min(8, (min(32, positions[0]) if sequence else positions[0]) * 4 * entry_words // kv_heads // sequence_bytes)
                if beats and cache[warm_layer][0] % sequence_bytes == 0:
                    emit('SEQ_PREFETCH', names[0] + '.prefetch', layer=warm_layer, beats=beats, sequence=sequence)
            if corrected and address not in corrections and not names[0].endswith('lm_head.weight'):
                # One weight image for the high and low input parts (ADR-0020).
                if batched and each == 1:
                    emit('STREAM_GEMV_Q16', names[0], address=address, activation=packed_input,
                         output=output, rows=rows, columns=columns, step=step, tokens=2 * count, merge=True)
                elif 2 * count <= pass_tokens:
                    emit('STREAM_GEMV_Q16', names[0], address=address, activation=packed_input,
                         output=term, rows=rows, columns=columns, step=step, tokens=2 * count)
                    vector(names[0] + '.corrected', 'scaled_residual', term, output, size, auxiliary=term + size)
                else:
                    emit('STREAM_GEMV_Q16', names[0], address=address, activation=packed_input,
                         output=output, rows=rows, columns=columns, step=step, tokens=count)
                    emit('STREAM_GEMV_Q16', names[0] + '.dx', address=address, activation=low_input,
                         output=term, rows=rows, columns=columns, step=low_step, tokens=count)
                    vector(names[0] + '.corrected', 'scaled_residual', output, output, size, auxiliary=term)
                observe_each(names, strided(output, rows), rows)
                return
            if address in corrections and 2 * count <= pass_tokens:
                # W0 is read once for both input parts. The sums keep the contract's
                # order: (W0 X0 + W1 X0) + W0 X1.
                emit('STREAM_GEMV_Q16', names[0] + '.dw', address=corrections[address],
                     activation=packed_input, output=output, rows=rows, columns=columns, step=step, tokens=count)
                emit('STREAM_GEMV_Q16', names[0], address=address, activation=packed_input,
                     output=term, rows=rows, columns=columns, step=step, tokens=2 * count)
                vector(names[0] + '.partial', 'scaled_residual', output, output, size, auxiliary=term)
                vector(names[0] + '.corrected', 'scaled_residual', output, output, size, auxiliary=term + size)
                observe_each(names, strided(output, rows), rows, required=names[0].endswith('lm_head.weight'))
                return
            emit('STREAM_GEMV_Q16', names[0], address=address, activation=packed_input,
                 output=output, rows=rows, columns=columns, step=step, tokens=count)
            if address in corrections:
                emit('STREAM_GEMV_Q16', names[0] + '.dw', address=corrections[address],
                     activation=packed_input, output=term, rows=rows, columns=columns, step=step, tokens=count)
                vector(names[0] + '.partial', 'scaled_residual', output, output, size, auxiliary=term)
                emit('STREAM_GEMV_Q16', names[0] + '.dx', address=address, activation=low_input,
                     output=term, rows=rows, columns=columns, step=low_step, tokens=count)
                vector(names[0] + '.corrected', 'scaled_residual', output, output, size, auxiliary=term)
            observe_each(names, strided(output, rows), rows, required=names[0].endswith('lm_head.weight'))
            return
        if count != 1:
            raise AssertionError('only fused streaming batches projections')
        name = names[0]
        load(name + '.scales', scale_address, scales, rows)
        if streaming:
            emit('STREAM_GEMV', name, address=address, activation=packed_input,
                 output=accumulators, rows=rows, columns=columns, tokens=1)
        else:
            load(name + '.weights', address, weights_base, weight_words)
            emit('GEMV', name, activation=packed_input, weight=weights_base,
                 output=accumulators, rows=rows, columns=columns)
        observe(name + '.accumulator', accumulators, rows)
        vector(name, 'scaled_requantize', accumulators, output, rows,
               auxiliary=scales, extra=step)
        observe(name, output, rows, required=name.endswith('lm_head.weight'))

    def joined_rows(descriptors):
        """The rows of matrices that can run as one: their images follow each other without a gap. Else 0."""
        group, end, total = stream_bytes // 4, descriptors[0][0], 0
        for address, _, rows, columns, _ in descriptors:
            if address != end or total % group or columns != descriptors[0][3] or address in corrections:
                return 0
            end += (rows * -(-columns // stream_bytes) + -(-rows // group)) * stream_bytes
            total += rows
        return total if total < 65536 else 0

    def project_all(kinds, owners, descriptors, outputs, count):
        """Matrices with the same input: one pass if ``joined`` allows, else one each. ``kinds`` name them."""
        rows = joined_rows(descriptors) if joined and each == 1 and corrected else 0
        if not rows or any(b != a + part[2] for a, b, part in zip(outputs, outputs[1:], descriptors)):
            return False
        names = [n + kinds[0] + '.weight' for n in owners]
        stride = (descriptors[0][3] + 3) // 4
        for kind in kinds:
            observe_each([f'{n}{kind}.weight.packed_input' for n in owners], strided(packed_input, stride), stride)
            observe_each([f'{n}{kind}.weight.activation_step' for n in owners], strided(step, 1), 1)
        emit('STREAM_GEMV_Q16', '+'.join([names[0], *kinds[1:]]), address=descriptors[0][0], activation=packed_input,
             output=outputs[0], rows=rows, columns=descriptors[0][3], step=step, tokens=2 * count, merge=True)
        for kind, part, output in zip(kinds, descriptors, outputs):
            observe_each([f'{n}{kind}.weight' for n in owners], strided(output, part[2]), part[2])
        return True

    if not 0 <= packed.epsilon < 2**32:
        raise ValueError('RMS epsilon exceeds command capacity')
    emit('CONFIG_UPDATE', 'decoder', config=config)
    compact = spec.get('compact_tied', False)
    if compact:
        if not fused or not spec.get('tie_word_embeddings') or d % (4 if wide else stream_bytes):
            raise ValueError('compact tied lookup needs aligned fused tied weights')
        records = tied_corrections(
            packed.constants['model.embed_tokens.weight'], *packed.matrices['lm_head.weight'])
        if wide:
            # The head's rows are spread over the ports, so each record holds its own.
            rows = np.ascontiguousarray(packed.matrices['lm_head.weight'][0]).view('<u4').reshape(vocab, -1)
            records = np.concatenate((rows, np.asarray(records, dtype='<u4').reshape(vocab, -1)), axis=1)
        embedding_address = external(records)
        if guesser is not None:
            # The host fills the last record to guess a token of its own choice.
            guess_records = external(np.concatenate((records[list(guesser.words)], np.zeros_like(records[:sides - 1]))))
            guess_gains = {name: external(gains_of) for name, gains_of in guesser.constants.items()}
            if guesser.middles:
                load('guesser.unit', guess_gains['unit'], unit_gains, d)
            outcome_address = external([0] * outcome_words, align=64)
            if sides == 3:
                load('spare_names', external([len(guesser.words), len(guesser.words) + 1]), spare_names, 2)
                load('no_outcome', outcome_address, outcome, outcome_words)
    else:
        embedding_address = constant('model.embed_tokens.weight')
    if not streaming:
        load('embedding_table', embedding_address, embedding, vocab * d)
    if resident:
        token_table = external([0] * (steps + 3))  # the host writes a request's tokens here
    else:
        load('tokens', external(all_tokens), tokens, len(all_tokens))
    load('exponential', external(packed.exponential), table, 4097)
    if gate_table != table:
        load('gelu_coefficients', external(packed.gate_table), gate_table, 4097)
    load('epsilon', external([packed.epsilon]), epsilon, 1)
    if two_stage:
        order_address = external(packed.order)
        if exact_input != packed_input:
            load('padding', external([0] * 256), exact_input, 256)
    if seq_engine:
        if layers > 256 or kv_heads > 255 or hd > 256:
            raise ValueError('model exceeds sequence descriptor fields')
        for layer, (key_address, value_address) in enumerate(cache):
            window = windows[layer]
            mode = SEQ_MODES['full'] if window is None else SEQ_MODES['window']
            log2_ring = 0 if window is None else slots[layer].bit_length() - 1
            for field, value in (('key_base', key_address), ('value_base', value_address),
                                 ('head_stride', 4 * storage_slots[layer] * entry_words // kv_heads),
                                 ('geometry', seq_geometry(kv_heads, entry_words // kv_heads, mode, log2_ring)),
                                 ('capacity', slots[layer] if window is None else window)):
                emit('SEQ_CFG', f'layer{layer}.{field}', layer=layer,
                     field=SEQ_FIELDS[field], value=value)
        if pages is not None:
            for block in pages:
                emit('SEQ_SEED', 'page pool', block=block)
            emit('SEQ_OPEN', 'prompt', sequence=sequence, blocks=len(pages))

    if turns is None:
        length = len(requests[0][0])
        groups = [[(0, position) for position in range(first, min(first + batch, length))]
                  for first in range(0, length, batch)]
        if sides == 3:                             # threes, then the last positions one by one
            threes = (length - 1) // 3 * 3
            groups = groups[:threes // 3] + [[(0, position)] for position in range(threes, length)]
        prompt_groups = len(groups)
        variants = [None] * prompt_groups          # of a step of three: 'chain' or 'fork', fill the slot before
        if guesser is not None and sides == 3:
            for position in range(length, steps - 2):
                for kind in ('chain', 'fork'):
                    for behind in (False, True)[:1 + (position >= length + 2)]:
                        groups.append([(0, position), (0, position + 1), (0, position + 1 + (kind == 'chain'))])
                        variants.append((kind, behind))
        else:
            groups += [[(0, position)] if guesser is None else [(0, position), (0, position + 1)]
                       for position in range(length, steps - (guesser is not None))]
        parts_of = []                              # what each group of a resident program is
        if resident:
            # Every part at three positions: the first two give how its commands change with the position, the last checks it.
            # sim/position_check.py asks for others: the same number for each part, by its name.
            names = ['three', 'one', 'last', 'plain'], [(kind, behind) for kind in ('chain', 'fork') for behind in (False, True)]
            samples = dict.fromkeys(sum(names, []), (2, 3, steps - 3)) if resident is True else resident
            parts_of = [(part, position) for part in names[0] for position in samples[part]]
            prompt_groups = len(parts_of)
            parts_of += [(part, position) for part in names[1] for position in samples[part]]
            groups, variants = [], []
            for part, position in parts_of:
                kind, behind = (None, None) if isinstance(part, str) else part
                ahead = {'one': (0,), 'last': (0,), 'plain': (0,), 'fork': (0, 1, 1)}.get(kind or part, (0, 1, 2))
                groups.append([(0, position + i) for i in ahead])
                variants.append(kind and (kind, behind))
        guesses = [None] * len(groups)
    else:
        groups, guesses, reached = [], [], [0] * len(requests)
        for turn in turns:
            group = []
            for request, count, *guess in turn:
                if not 0 <= request < len(requests) or type(count) is not int or count < 1:
                    raise ValueError('invalid turn')
                first, length = reached[request], len(requests[request][0])
                if guess:
                    if (len(turn) > 1 or len(guess) > 1 or count > 2 or first < length or first + 2 > length + requests[request][1]
                            or type(guess[0]) is not int or not 0 <= guess[0] < vocab):
                        raise ValueError('a guess needs its own turn and two generated positions')
                    group = [(request, first), (request, first + 1)]
                    reached[request] += count
                    continue
                if first + count > (length if first < length else first + 1):
                    raise ValueError('a request runs prompt positions or one generated position')
                group += [(request, position) for position in range(first, first + count)]
                reached[request] += count
            if not 1 <= len(group) <= batch or len({r for r, *_ in turn}) != len(turn):
                raise ValueError('a turn is one batch of distinct requests')
            groups.append(group)
            guesses.append((turn[0][2], turn[0][1] == 2) if len(turn[0]) == 3 else None)
        if reached != [len(p) + n for p, n in requests]:
            raise ValueError('turns must cover every request')
    pointed = [0] * layers                         # the request each layer's SEQ_CFG serves

    def serve(layer, request):
        if pointed[layer] == request:
            return
        pointed[layer] = request
        for field, value in zip(('key_base', 'value_base'), caches[request][layer]):
            emit('SEQ_CFG', f'layer{layer}.{field}', layer=layer, field=SEQ_FIELDS[field], value=value)

    def pick_tokens(prefixes, count):
        """The place in the head's order of every position's token (ADR-0024)."""
        name = prefixes[0] + 'head'
        emit('STREAM_GEMV_Q16', name + '.basis', address=head_basis[0], activation=packed_input, output=workspace,
             rows=QUICK, columns=d, step=step, tokens=count)
        for b in range(each):
            vector(name + '.quick_input', 'scaled_quantize', workspace + b * QUICK, quick_input + b * QUICK // 4, QUICK,
                   auxiliary=token_out)
            if exact_input != packed_input:
                vector(name + '.input', 'scaled_quantize', norm[b], exact_input, d, auxiliary=step + b)
        emit('STREAM_GEMV_Q16', name, address=pick_address, activation=exact_input, output=picked, rows=groups_of_head,
             columns=quick_input, step=step, tokens=count, pick=True)

    def guess_next(prefix, count):
        """The guesser of ADR-0023 on every side: from the quantized hidden state the head just used
        and the token picked from it."""
        def multiply(name, source, scale, output, columns=d):
            emit('STREAM_GEMV_Q16', f'{prefix}guesser.{name}', address=guess_matrices[name][0], activation=source,
                 output=output, rows=guess_matrices[name][2], columns=columns, step=scale, tokens=count)

        def step_of(name, source, output=packed_input, scale=step):
            vector(f'{prefix}guesser.{name}', 'scaled_quantize', source, output, d, auxiliary=scale)

        def normalized(name, source):
            vector(f'{prefix}guesser.{name}', 'scaled_rmsnorm', source, norm[0], d, auxiliary=gains, extra=epsilon)

        correction, state = workspace + d // 4, hidden[0][0]
        for b in range(count):
            if count > 1:
                lane_mode('b' if b else 'a')
            emit('DMA_GATHER', prefix + 'guesser.embedding', address=embedding_address,
                 local=workspace, words=d // 4 + d // 4 + 1, index=outcome + 2 * b, limit=vocab)
        lane_mode('twin' if count > 1 else 'both')
        vector(prefix + 'guesser.embedding', 'restore_embedding', workspace, state, d, auxiliary=correction + 1, extra=correction)
        step_of('token_input', state, low_input, low_step)
        background(prefix + 'guesser.first', guess_gains['first'], gains, d)
        multiply('hidden', packed_input, step, workspace)
        multiply('token', low_input, low_step, workspace + d)
        vector(prefix + 'guesser.sum', 'scaled_residual', workspace, state, d, auxiliary=workspace + d)
        for layer in guesser.middles:
            multiply(f'middle{layer}', *middle[layer], workspace)
            vector(f'{prefix}guesser.sum{layer}', 'scaled_residual', state, state, d, auxiliary=workspace)
        normalized('first', state)
        step_of('gate_input', norm[0])
        multiply('gate', packed_input, step, workspace)
        multiply('up', packed_input, step, workspace + d)
        vector(prefix + 'guesser.gated', 'scaled_swiglu', workspace, workspace + 2 * d, d, auxiliary=workspace + d, extra=gate_table)
        step_of('down_input', workspace + 2 * d)
        background(prefix + 'guesser.last', guess_gains['last'], gains, d)
        multiply('down', packed_input, step, workspace)
        vector(prefix + 'guesser.output', 'scaled_residual', norm[0], state, d, auxiliary=workspace)
        normalized('last', state)
        step_of('words_input', norm[0])
        multiply('words', packed_input, step, workspace)
        for b in range(count):
            if b:
                lane_mode('b')
            vector(prefix + 'guess', 'argmax', workspace, outcome + 2 * b + 1, len(guesser.words))
        lane_mode('both')
        store(prefix + 'outcome', outcome_address, outcome, 2 * count)

    def guess_two(prefix, count):
        """The two guessers of ADR-0027 on every side, one after the other. The first gives the best two words."""
        state = hidden[0][0]

        def multiply(name, source, scale, output):
            emit('STREAM_GEMV_Q16', f'{prefix}guesser.{name}', address=guess_matrices[name][0], activation=source,
                 output=output, rows=guess_matrices[name][2], columns=d, step=scale, tokens=count)

        def add(name, total):
            vector(f'{prefix}guesser.{name}.sum', 'scaled_residual', total, total, d, auxiliary=workspace)

        def embed(name, table, first, stride, limit):
            for b in range(count):
                if count > 1:
                    lane(b)
                emit('DMA_GATHER', f'{prefix}guesser.{name}.embedding', address=table,
                     local=workspace, words=d // 4 + d // 4 + 1, index=first + stride * b, limit=limit)
            lane_mode(steps_together)
            vector(f'{prefix}guesser.{name}.embedding', 'restore_embedding', workspace, state, d,
                   auxiliary=workspace + d // 4 + 1, extra=workspace + d // 4)
            vector(f'{prefix}guesser.{name}.input', 'scaled_quantize', state, low_input, d, auxiliary=low_step)

        def network(kind, total, output):
            """From the sum of the inputs to the best words. The last normalized vector stays in packed_input."""
            def step_of(name, source):
                vector(f'{prefix}guesser.{kind}{name}', 'scaled_quantize', source, packed_input, d, auxiliary=step)

            def normalized(name):
                vector(f'{prefix}guesser.{kind}{name}', 'scaled_rmsnorm', total, norm[0], d, auxiliary=gains, extra=epsilon)
            normalized('first')
            step_of('gate_input', norm[0])
            multiply(kind + 'gate', packed_input, step, workspace)
            multiply(kind + 'up', packed_input, step, workspace + d)
            vector(f'{prefix}guesser.{kind}gated', 'scaled_swiglu', workspace, workspace + 2 * d, d, auxiliary=workspace + d, extra=gate_table)
            step_of('down_input', workspace + 2 * d)
            background(f'{prefix}guesser.{kind}last', guess_gains[kind + 'last'], gains, d)
            multiply(kind + 'down', packed_input, step, workspace)
            vector(f'{prefix}guesser.{kind}output', 'scaled_residual', norm[0], total, d, auxiliary=workspace)
            normalized('last')
            step_of('words_input', norm[0])
            multiply(kind + 'words', packed_input, step, workspace)
            vector(f'{prefix}{kind}guess', 'argmax', workspace, output, len(guesser.words), two=True)

        steps_together = 'chain' if count > 1 else 'both'
        embed('token', embedding_address, outcome, 1, vocab)
        background(prefix + 'guesser.first', guess_gains['first'], gains, d)
        multiply('ahead.hidden', packed_input, step, ahead_sum)
        multiply('token', low_input, low_step, workspace)
        multiply('hidden', packed_input, step, state)
        add('token', state)
        for layer in guesser.middles:
            multiply(f'middle{layer}', *middle[layer], workspace)
            add(f'middle{layer}', state)
            multiply(f'ahead.middle{layer}', *middle[layer], workspace)
            add(f'ahead.middle{layer}', ahead_sum)
        network('', state, outcome + 3)
        multiply('ahead.note', packed_input, step, workspace)
        add('ahead.note', ahead_sum)
        embed('ahead.token', guess_records, outcome + 3, 3, len(guesser.words) + 2)
        background(prefix + 'guesser.ahead.first', guess_gains['ahead.first'], gains, d)
        multiply('ahead.token', low_input, low_step, workspace)
        add('ahead.token', ahead_sum)
        network('ahead.', ahead_sum, outcome + 12)
        lane_mode('both')
        store(prefix + 'outcome', outcome_address, outcome, outcome_words)

    marks = []                                     # where each part of a live program starts
    start_names, rope_addresses = [], {}
    previous_config = config
    prefill_syncs = 0
    discarded = 'discarded.'
    if resident:
        emit('SYNC', 'ready')
        rope_tables = {}
    for turn, (group, guess) in enumerate(zip(groups, guesses, strict=True)):
        count = len(group)
        live = guesser is not None and turn >= prompt_groups
        ends = resident and parts_of[turn][0] == 'last' or not resident and guesser is not None and turn == prompt_groups - 1
        if live and sides == 3:
            if turn == prompt_groups:
                for come_from in range(3):         # the lane whose token the text goes on from
                    found = outcome + 3 + 3 * come_from
                    places = dict(guess=found, other=found + 1, ahead=found + 9, copy=spare_names, copy2=spare_names + 1)
                    for second, third in (('guess', 'ahead'), ('guess', 'other'), ('copy', 'copy2'), ('copy', 'guess'), ('guess', 'copy')):
                        selected = None            # any part may have run before
                        marks.append(len(schedule))
                        start_names.append((come_from, second, third))
                        for i, index in enumerate((outcome + come_from, places[second], places[third])):
                            lane(i)
                            emit('DMA_GATHER', 'start', address=guess_records if i else embedding_address, local=workspace,
                                 words=d // 4 + d // 4 + 1, index=index, limit=len(guesser.words) + 2 if i else vocab)
            selected = None
            marks.append(len(schedule))
        elif resident:
            selected = None
            marks.append(len(schedule))
            lane_mode('both')
            if parts_of[turn][0] != 'plain':       # which goes on from the token just picked
                load('tokens', token_table + 4 * group[0][1], tokens, count)
        elif live:
            lane_mode('both')
            if turn == prompt_groups:
                for start in range(2):             # after a wrong guess, after a right one
                    marks.append(len(schedule))
                    load('start', outcome_address + 8 * start, next_tokens[0], 2)
            marks.append(len(schedule))
        owners, positions = [r for r, _ in group], [position for _, position in group]
        entries = positions                        # their places in the cache
        if live and sides == 3:
            kind, behind = variants[turn]
            # A rejected guess before the last kept one left a free place, which the next token takes.
            entries = [positions[0] - behind, positions[0] + 1, positions[0] + 2]
        shared = len(set(owners)) > 1
        twin = sides > 1 and count == sides        # a position a side
        each = count // sides if twin else count   # positions one side holds
        together = 'both' if not twin else 'twin' if sides == 2 else kind if live else 'chain'
        lane_mode(together)
        prefixes = [('' if turns is None else f'r{r}.') + f't{position}.' for r, position in group]
        if guess is not None:
            load(prefixes[1] + 'guess', external([guess[0]]), guessed, 1)
            if not guess[1]:
                prefixes[1] = discarded + prefixes[1]
        if step_configs is not None and step_configs[positions[0]] != previous_config:
            previous_config = step_configs[positions[0]]
            emit('CONFIG_UPDATE', prefixes[0], config=previous_config)
        for b, position in enumerate(positions):
            generated = position >= len(requests[owners[b]][0])
            token = next_tokens[owners[b]] if generated else first_token[owners[b]] + position
            if resident:
                token = outcome if parts_of[turn][0] == 'plain' else tokens + b
            if b and (guess is not None or live):
                token = guessed
            started = live and sides == 3          # the start has fetched the records
            if twin and not started:
                lane(b)
            home = hidden[0][b % each]
            if compact:
                # The projection workspace is dead until all tokens are embedded.
                packed_row = workspace
                correction = workspace + d // 4
                if started:
                    pass
                elif wide:
                    listed = live and b            # a guess names an entry of the word list
                    emit('DMA_GATHER', prefixes[b] + 'embedding_row', address=guess_records if listed else embedding_address,
                         local=packed_row, words=d // 4 + d // 4 + 1, index=token, limit=len(guesser.words) + 1 if listed else vocab)
                else:
                    emit('HEAD_GATHER', prefixes[b] + 'head_row', address=vocabulary[0],
                         local=packed_row, words=d // 4, index=token, limit=vocab)
                    emit('DMA_GATHER', prefixes[b] + 'correction', address=embedding_address,
                         local=correction, words=d // 4 + 1, index=token, limit=vocab)
                if not twin or b == count - 1:
                    lane_mode(together)
                    vector(prefixes[b] + 'embedding', 'restore_embedding', packed_row, home, d,
                           auxiliary=correction + 1, extra=correction)
            elif streaming:
                emit('DMA_GATHER', prefixes[b] + 'embedding', address=embedding_address,
                     local=home, words=d, index=token, limit=vocab)
            else:
                vector(prefixes[b] + 'embedding', 'embed', embedding, hidden[0][b], d,
                       auxiliary=token, extra=vocab)
            if not twin:
                observe(prefixes[b] + 'embedding', hidden[0][b], d)
        lane_mode(together)
        if twin:
            observe_each([p + 'embedding' for p in prefixes], hidden[0], d)
        for layer in range(layers):
            if layer == 0 or packed.rotary[layer] is not packed.rotary[layer - 1]:
                cosine, sine = packed.rotary[layer]
                for b, position in enumerate(positions):
                    if resident:
                        if id(cosine) not in rope_tables:
                            rope_tables[id(cosine)] = external(np.concatenate(
                                (np.array(cosine[:steps]), np.array(sine[:steps])), axis=1).astype(np.int64).astype(np.uint32).reshape(-1))
                        rope_address = rope_tables[id(cosine)] + 4 * hd * position
                    elif live and sides == 3:      # many steps share a position
                        place = id(cosine), position
                        if place not in rope_addresses:
                            rope_addresses[place] = external([*cosine[position], *sine[position]])
                        rope_address = rope_addresses[place]
                    else:
                        rope_address = external([*cosine[position], *sine[position]])
                    if twin:
                        lane(b)
                    load(prefixes[b] + 'rope_coefficients', rope_address, coefficients[b % each], hd)
                lane_mode(together)
            names = [prefix + f'model.layers.{layer}.' for prefix in prefixes]
            descriptors = matrices[layer]
            inputs, outputs = hidden[layer % 2], hidden[(layer + 1) % 2]
            normalize([n + 'input_layernorm.weight' for n in names], inputs, norms[layer][0], count,
                      loaded=wide and layer > 0)
            quantize([n + 'qkv_input' for n in names], norm, count, d)
            qkv = [f'self_attn.{axis}_proj' for axis in 'qkv']
            behind = joined and qk_norm and shifts is not None     # both tables, which lie behind each other, in one load
            if behind and (shift_tables[layer], shift_table) != (norms[layer][2] + 8 * hd, head_gains + 2 * hd):
                raise AssertionError('the tables of a joined pass are apart')
            if qk_norm:
                background(names[0] + 'qk_norm.gains', norms[layer][2], head_gains, 2 * hd + (2 * entry_words if behind else 0))
            apart = not behind or not project_all(qkv, names, [descriptors[kind] for kind in qkv], [q, k, v], count)
            for axis, output in [('q', q), ('k', k), ('v', v)] if apart else ():
                kind = f'self_attn.{axis}_proj'
                if axis == 'k' and shifts is not None and not behind:
                    background(names[0] + 'cache_shifts', shift_tables[layer], shift_table, 2 * entry_words)
                projection([n + kind + '.weight' for n in names], descriptors[kind], output, count)
            q_in, k_in = strided(q, attention_width), strided(k, kv_width)
            if qk_norm:
                # One scaled RMSNorm per head, with the layer's shared q / k gain.
                if not wide:
                    load(names[0] + 'qk_norm.gains', norms[layer][2], head_gains, 2 * hd)
                for b in range(each if batched else 0):
                    vector(names[b] + 'query_norm', 'scaled_head_rmsnorm', q_in[b], qn[b], attention_width,
                           auxiliary=head_gains, extra=epsilon)
                    vector(names[b] + 'key_norm', 'scaled_head_rmsnorm', k_in[b], kn[b], kv_width,
                           auxiliary=head_gains + hd, extra=epsilon)
                for b in range(0 if batched else each):
                    for h in range(heads):
                        vector(names[b] + f'query_norm.{h}', 'scaled_rmsnorm', q_in[b] + h * hd,
                               qn[b] + h * hd, hd, auxiliary=head_gains, extra=epsilon)
                    for h in range(kv_heads):
                        vector(names[b] + f'key_norm.{h}', 'scaled_rmsnorm', k_in[b] + h * hd,
                               kn[b] + h * hd, hd, auxiliary=head_gains + hd, extra=epsilon)
                observe_each([n + 'query_norm' for n in names], qn, attention_width)
                observe_each([n + 'key_norm' for n in names], kn, kv_width)
                q_in, k_in = qn, kn
            turned = joined and each == 1 and k_in[0] == q_in[0] + attention_width and kr[0] == qr[0] + attention_width
            if turned:
                vector(names[0] + 'rotary', 'scaled_rope', q_in[0], qr[0], attention_width + kv_width, auxiliary=coefficients[0])
            for b in range(0 if turned else each):
                vector(names[b] + 'query_rotary', 'scaled_rope', q_in[b], qr[b], attention_width,
                       auxiliary=coefficients[b])
                vector(names[b] + 'key_rotary', 'scaled_rope', k_in[b], kr[b], kv_width,
                       auxiliary=coefficients[b])
            observe_each([n + 'query_rotary' for n in names], qr, attention_width)
            observe_each([n + 'key_rotary' for n in names], kr, kv_width)

            key_address, value_address = cache[layer]
            queries = heads // kv_heads
            for b in range(each if shifts is not None else 0):
                for source, name in ((kr[b], 'packed_keys'), (v + b * kv_width, 'packed_values')):
                    offset = entry_words * (name == 'packed_values')
                    vector(names[b] + name, 'kv_pack', source, packed_keys[b] + offset, kv_width,
                           auxiliary=shift_table + offset)
            if seq_engine:
                def append(i, position):
                    serve(layer, owners[i])
                    b = i % each
                    emit('SEQ_APPEND', names[i] + 'kv', layer=layer, sequence=sequence, position=position,
                         words=entry_words, key=kr[b] if shifts is None else packed_keys[b],
                         value=v + b * kv_width if shifts is None else packed_keys[b] + entry_words)

                for i, position in enumerate(entries if not shared else ()):
                    if i >= each:
                        lane(i // each)
                    append(i, position)
                lane_mode(together)
                for i, position in enumerate(entries):
                    if twin and not shared and i < count - 1:
                        continue                   # attends with the last, over fewer positions
                    if shared:                     # one request at a time
                        if twin:
                            lane(i)
                        append(i, position)
                    b = i % each
                    if spans:
                        emit('SEQ_ATTEND', names[i] + 'attention_context', layer=layer, sequence=sequence, head=0, heads=kv_heads,
                             query=qr[b], queries=queries, output=context[b], positions=position + 1, table=shift_table, packed=entry_words)
                    for kv_head in range(0 if spans else kv_heads):
                        stride = 1 if not spec.get('pair_queries', True) else 8 if shifts is None else 2
                        stop = (kv_head + 1) * queries
                        for head in range(kv_head * queries, stop, stride):
                            emit('SEQ_ATTEND', names[i] + 'attention_context', layer=layer, sequence=sequence,
                                 head=kv_head, query=qr[b] + head * hd, queries=min(stride, stop - head),
                                 output=context[b] + head * hd, positions=position + 1,
                                 **(dict(table=table) if shifts is None else
                                    dict(table=shift_table + kv_head * hd // 4, packed=entry_words)))
            for kv_head in range(kv_heads if not seq_engine else 0):
                key_head = key_address + 4 * kv_head * steps * hd
                value_head = value_address + 4 * kv_head * steps * hd
                for b, position in enumerate(positions):
                    store(names[b] + 'key', key_head + 4 * position * hd, kr[b] + kv_head * hd, hd)
                    store(names[b] + 'value', value_head + 4 * position * hd,
                          v + b * kv_width + kv_head * hd, hd)
                # One history load serves every token of the batch (causal prefixes).
                past = (positions[-1] + 1) * hd
                load(names[-1] + 'key_history', key_head, history_keys, past)
                load(names[-1] + 'value_history', value_head, history_values, past)
                for b, position in enumerate(positions):
                    for head in range(kv_head * queries, (kv_head + 1) * queries):
                        emit('ATTENTION', names[b] + 'attention_context', op='scaled_attention',
                             source=qr[b] + head * hd, output=context[b] + head * hd,
                             count=position + 1, auxiliary=history_keys, extra=history_values,
                             table=table)
            lane_mode(together)
            observe_each([n + 'attention_context' for n in names], context, attention_width)
            quantize([n + 'attention_input' for n in names], context, count, attention_width)
            background(names[0] + 'post_attention_layernorm.gain', norms[layer][1], gains, d)
            projection([n + 'self_attn.o_proj.weight' for n in names],
                       descriptors['self_attn.o_proj'], projected, count)
            for b in range(each):
                vector(names[b] + 'attention_residual', 'scaled_residual', inputs[b], residual[b], d,
                       auxiliary=projected + b * d)
            observe_each([n + 'attention_residual' for n in names], residual, d)
            normalize([n + 'post_attention_layernorm.weight' for n in names], residual,
                      norms[layer][1], count, loaded=wide)
            blocks = feed_forward_parts(spec)
            for part, block in enumerate(blocks):
                last, name = part == len(blocks) - 1, [n + block for n in names]
                # The layer's input is dead by now: sums of the parts alternate between it and the residual.
                source = residual if part % 2 == 0 else inputs
                target = outputs if last else inputs if part % 2 == 0 else residual
                quantize([n + (block[4:] + 'gate_up_input') for n in names], norm, count, d)
                pair, warm = [block + 'gate_proj', block + 'up_proj'], spec.get('seq_prefetch') and seq_engine and layer + 1 < layers and windows[layer + 1] is None
                if warm or not project_all(pair, names, [descriptors[kind] for kind in pair], [gate, up], count):
                    projection([n + 'gate_proj.weight' for n in name], descriptors[pair[0]],
                               gate, count, warm_layer=layer + 1 if warm else None)
                    projection([n + 'up_proj.weight' for n in name], descriptors[pair[1]],
                               up, count)
                acted = [n + block[4:] + packed.activation for n in names]
                for b in range(each):
                    vector(acted[b], 'scaled_swiglu', gate + b * ff, gated[b], ff,
                           auxiliary=up + b * ff, extra=gate_table)
                observe_each(acted, gated, ff)
                quantize([n + block[4:] + 'down_input' for n in names], gated, count, ff)
                if last:
                    background(names[0] + 'next.gain', norms[layer + 1][0] if layer + 1 < layers else gain_final, gains, d)
                projection([n + 'down_proj.weight' for n in name], descriptors[block + 'down_proj'],
                           projected, count)
                for b in range(each):
                    vector(names[b] + 'output' + ('' if last else str(part)), 'scaled_residual', source[b], target[b], d,
                           auxiliary=projected + b * d)
            observe_each([n + 'output' for n in names], outputs, d)
            if (live or ends) and layer + 1 in guesser.middles:
                source, scale = middle[layer + 1]      # one position a side
                vector(names[-1] + 'guesser.unit', 'scaled_rmsnorm', outputs[0], norm[0], d, auxiliary=unit_gains, extra=epsilon)
                vector(names[-1] + 'guesser.middle', 'scaled_quantize', norm[0], source, d, auxiliary=scale)

        normalize([p + 'model.norm.weight' for p in prefixes], hidden[layers % 2], gain_final, count,
                  loaded=wide)
        quantize([p + 'logits_input' for p in prefixes], norm, count, d, correct=False)
        names = [p + 'lm_head.weight' for p in prefixes]
        if two_stage:
            # A prompt position before the last one picks no token.
            wanted = [position + 1 >= len(requests[owners[b]][0]) for b, position in enumerate(positions)]
            if resident:
                wanted = [live or parts_of[turn][0] in ('last', 'plain')] * count
            if any(wanted):
                pick_tokens(prefixes, count)
                if guesser is not None:            # which starts from every token of the batch
                    wanted = [True] * count
            for b in range(count):
                last = b == 0 if guess is not None and not guess[1] else b == count - 1 or owners[b + 1] != owners[b]
                destination = outcome + (4 - sides if sides > 1 else 2) * b if guesser is not None else next_tokens[owners[b]] if last else token_out + b
                if wanted[b]:
                    lane_mode('both')
                    emit('DMA_GATHER', prefixes[b] + 'token', address=order_address, local=destination, words=1,
                         index=picked + b, limit=vocab)
                    if not live and not resident:
                        observe(prefixes[b] + 'token', destination, 1, required=True)
            lane_mode(together)
        elif tile_rows == vocab:
            projection(names, vocabulary, logits, count)
        else:
            # Preserve the untiled observation ABI even for a short last tile.
            bases = []
            stride = (d + 3) // 4
            observe_each([n + '.packed_input' for n in names], strided(packed_input, stride), stride)
            observe_each([n + '.activation_step' for n in names], strided(step, 1), 1)
            for name in names:
                if capture_logits:
                    bases.append(external([0] * vocab))
                    observations[name] = (bases[-1] // 4, vocab)
        for first in range(0, 0 if two_stage else vocab, tile_rows):
            rows = min(tile_rows, vocab - first)
            if tile_rows != vocab:
                beats = first // (stream_bytes // 4) + first * ((d + stream_bytes - 1) // stream_bytes)
                emit('STREAM_GEMV_Q16', names[0], address=vocabulary[0] + beats * stream_bytes,
                     activation=packed_input, output=logits, rows=rows, columns=d, step=step, tokens=count)
            for b in range(count):
                source = logits + b % each * rows
                if twin:
                    lane_mode('abc'[b] if b else together)
                if tile_rows != vocab and capture_logits:
                    store(names[b], bases[b] + first * 4, source, rows)
                last = b == count - 1 or owners[b + 1] != owners[b]
                if guess is not None and not guess[1]:
                    last = b == 0                      # the guess was wrong, so its token is not used
                destination = next_tokens[owners[b]] if last else token_out + b
                if guesser is not None:
                    destination = outcome + (4 - sides) * b
                vector(prefixes[b] + 'token', 'argmax', source, destination, rows,
                       offset=first, slot=b if tile_rows != vocab else 0)
                if first + rows == vocab and not live and not resident:
                    observe(prefixes[b] + 'token', destination, 1, required=True)
            lane_mode(together)
        if live or ends:
            (guess_two if sides == 3 else guess_next)(prefixes[-1], count)
        if resident and parts_of[turn][0] == 'plain':       # its token becomes the next position's
            store('token', token_table + 4 * (group[0][1] + 1), outcome, 1)
        if telemetry:
            emit('COUNTER_SNAPSHOT', prefixes[-1] + 'counters', local=counters)
            address = external([0] * (2 * len(COUNTER_NAMES)))
            store(prefixes[-1] + 'counters', address, counters, 2 * len(COUNTER_NAMES))
            telemetry_addresses.append(address // 4)
        if all(position < len(requests[r][0]) for r, position in group):
            prefill_syncs += 1
        if pages is not None and positions[-1] == steps - 1:
            emit('SEQ_CLOSE', 'prompt', sequence=sequence)
        emit('SYNC', prefixes[-1])

    for r, layer_caches in enumerate(caches):
        prefix = '' if turns is None else f'r{r}.'
        for layer, (keys, values) in enumerate(layer_caches):
            observations[f'{prefix}cache{layer}.keys'] = (keys // 4, cache_words(storage_slots[layer]))
            observations[f'{prefix}cache{layer}.values'] = (values // 4, cache_words(storage_slots[layer]))
    observations = {n: v for n, v in observations.items() if not n.startswith(discarded)}
    commands = emit_hardware_v1(schedule, lanes=lanes, matrix_columns=matrix_columns,
                                local_words=scratch_size, head_dim=hd,
                                stream_bytes=stream_bytes or 32, stream_tokens=pass_tokens)
    image = tuple(memory) if len(memory) < 1 << 23 else memoryview(memory).toreadonly()
    live = None
    if resident:
        parts = [commands[a:b] for a, b in zip(marks, [*marks[1:], None])]
        head = prompt_groups + len(start_names)    # prompt parts, the starts, then the steps
        made = [*parts[:prompt_groups], *parts[head:]]
        each = len(samples['three'])
        templates = {parts_of[i][0]: position_template(samples[parts_of[i][0]], made[i:i + each]) for i in range(0, len(made), each)}
        live = ResidentSteps(dict(zip(start_names, parts[prompt_groups:head])), templates, outcome_address // 4, tuple(guesser.words),
                             guesser.lead, embedding_address // 4, records.shape[1], guess_records // 4 + len(guesser.words) * records.shape[1],
                             (guess_matrices['words'][0], guess_matrices['ahead.words'][0]), token_table // 4, steps, vocab)
        return DecoderProgram(commands[:marks[0]], image, observations, scratch_size, live=live)
    if guesser is not None and sides == 3:
        parts = [commands[a:b] for a, b in zip(marks, [*marks[1:], None])]
        live = TripleSteps(dict(zip(start_names, parts)),
                           {(group[0][1], *variant): part for group, variant, part in
                            zip(groups[prompt_groups:], variants[prompt_groups:], parts[len(start_names):], strict=True)},
                           outcome_address // 4, tuple(guesser.words), guesser.lead, embedding_address // 4, records.shape[1],
                           guess_records // 4 + len(guesser.words) * records.shape[1],
                           (guess_matrices['words'][0], guess_matrices['ahead.words'][0]) if wide else ())
        commands = commands[:marks[0]]
    elif guesser is not None:
        parts = [commands[a:b] for a, b in zip(marks, [*marks[1:], None])]
        live = LiveSteps(tuple(parts[:2]), {group[0][1]: part for group, part in zip(groups[prompt_groups:], parts[2:], strict=True)},
                         outcome_address // 4, tuple(guesser.words), len(groups[prompt_groups - 1]) == 2,
                         embedding_address // 4, records.shape[1], guess_records // 4 + len(guesser.words) * records.shape[1])
        commands = commands[:marks[0]]
    return DecoderProgram(commands, image, observations, scratch_size,
                          tuple(telemetry_addresses[:len(groups) if live is None else prompt_groups]), prefill_syncs, live)
