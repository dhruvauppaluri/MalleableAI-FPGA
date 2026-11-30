"""Safe local generation; every prompt token uses the explicitly selected backend."""
from dataclasses import asdict
import platform
from pathlib import Path
import time
from . import upstream
from .models import inspect, local_file
from .records import PERSONALITIES
from .candidates import variant_id,derived_record
from ..records import identity
from ..store import Store


def prompt_tokens(tokenizer, workload):
    """Transformers 5 multimodal templates may return a BatchEncoding."""
    if workload.input_tokens is not None: return list(workload.input_tokens)
    if workload.messages is not None and not tokenizer.chat_template: raise ValueError('conversation requires a validated local chat template')
    if workload.prompt_format=='chat' and tokenizer.chat_template:
        tokens=tokenizer.apply_chat_template(workload.messages or [{'role':'user','content':workload.prompt}],
            tokenize=True,add_generation_prompt=True,enable_thinking=False)
        if hasattr(tokens,'keys'): tokens=tokens['input_ids']
    else: tokens=tokenizer.encode(workload.prompt)
    if not isinstance(tokens,(list,tuple)) or any(type(t) is not int for t in tokens):
        raise ValueError('tokenizer must return one integer token sequence')
    return list(tokens)


def scaled_engine(spec, weights, wformat):
    """Return the ADR-0012 scaled integer decoder or refuse with the reason.

    V2 executes only the scaled INT8 contract that passed the fresh quality
    gate. The legacy per-tensor `fabric_execute.FabricEngine` failed pretrained
    quality (0/244) and is kept only as a regression reference.
    """
    from compiler.scaled_integer import ScaledIntegerDecoder
    if wformat != 'int8':
        raise ValueError(f'{wformat} has no accepted V2 execution contract; use int8')
    try:
        return ScaledIntegerDecoder(spec, weights)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'model is outside the scaled INT8 contract (ADR-0012): {exc}') from exc


def generate(model, workload, root, emit=lambda *_: None):
    import numpy as np
    import transformers
    from transformers import AutoTokenizer
    from .models import transformer_spec_from_config, load
    from .backend import FabricBackend
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    emit('phase',{'phase':'inspection'})
    info=inspect(model,workload.context)
    if not info['supported']: raise ValueError('; '.join(info['errors']) or 'no legal personality')
    spec=transformer_spec_from_config(info['config'], workload.context, 'prefill')
    decode_spec=dict(spec, phase='decode')
    cfg=PERSONALITIES[workload.personality].config(spec,workload.context,workload.wformat)
    derived=None
    if workload.candidate_case is not None:
        from .candidates import read_derived_candidate
        derived=read_derived_candidate(workload.candidate_case,info)
    estimate=info['fp32_tensor_bytes']+cfg.DRAM_BYTES+(derived['bytes'] if derived else 0)
    if estimate > workload.max_host_gib*1024**3: raise ValueError('estimated host memory exceeds configured budget')
    for name in info['tokenizer_files']: local_file(Path(model).resolve(),name)
    tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
    tokens=prompt_tokens(tok,workload)
    if not tokens or len(tokens)+(workload.max_new if workload.input_tokens is None else 0) > workload.context:
        raise ValueError('prompt plus generation exceeds context')
    emit('model',info); emit('phase',{'phase':'compiling','prompt_tokens':len(tokens)})
    start=time.monotonic()
    backend=FabricBackend(spec, workload, root/'traces', emit)
    FabricBackend(decode_spec, workload, root/'traces'/'decode', emit)
    compile_s=time.monotonic()-start
    emit('phase',{'phase':'loading'})
    start=time.monotonic()
    weights=load(model)
    if derived:
        from .candidates import apply_derived_candidate
        weights=apply_derived_candidate(weights,derived)
    loading=time.monotonic()-start
    generated=[]; counters=[backend.stats_row()]
    engine=scaled_engine(decode_spec, weights, workload.wformat)
    emit('phase',{'phase':'prefill','backend':'v2-scaled-int8-host'})
    start=time.monotonic()
    logits=None
    for index,token in enumerate(tokens):
        logits,_=engine.step(token)
        emit('prefill',{'completed':index+1,'total':len(tokens)})
        counters.append({'validation':'v2-scaled-int8-step','pos':index})
    prefill=time.monotonic()-start; start=time.monotonic()
    emit('phase',{'phase':'decode','backend':'v2-scaled-int8-host'})
    eos_config=info['config'].get('text_config',info['config']).get('eos_token_id',tok.eos_token_id)
    eos=set(eos_config if isinstance(eos_config,list) else [eos_config])
    if tok.eos_token_id is not None: eos.add(tok.eos_token_id)
    n_new=workload.max_new if workload.input_tokens is None else 0
    for index in range(n_new):
        token=int(np.argmax(logits)); generated.append(token)
        emit('token',{'index':index,'token_id':token,'text':tok.decode(generated,skip_special_tokens=True),
                      'state':'committed'})
        if token in eos or index+1==n_new: break
        logits,_=engine.step(token)
        counters.append({'validation':'v2-scaled-int8-step','pos':len(tokens)+index})
    decode=time.monotonic()-start
    mode='v2-scaled-int8-greedy'
    quality={'status':'not-evaluated','selectable':False,
             'note':'host execution of the ADR-0012 scaled INT8 contract; RTL equivalence is '
                    'shown by the compiled decoder fixtures, not by this run'}
    workload_record={k:v for k,v in asdict(workload).items() if k!='candidate_case' or v is not None}
    result=dict(schema_version=1,base_model_id=info['base_model_id'],tokenizer_id=info['tokenizer_id'],
        variant_id=variant_id(info['base_model_id'],workload.wformat,derived),
        workload_id=workload.workload_id,workload=workload_record,config=cfg.__dict__,previous_config=None,
        configuration_id=identity({'config':cfg.__dict__,'uarch':PERSONALITIES[workload.personality].uarch}),
        microarchitecture={'schema_version':1,'parameters':PERSONALITIES[workload.personality].uarch,
            'provenance':'v2-unified-fabric'},
        input_token_hash=identity(tokens),status='completed',
        generation_mode=mode,
        workload_identity_v2=identity({'input':tokens,'seed':workload.seed,'context':workload.context,
            'max_new':workload.max_new if workload.input_tokens is None else 0,'mode':mode,
            'memory':{'latency':workload.latency,'stalls':workload.stall_percent,'bandwidth':workload.bandwidth_percent}}),
        personality=workload.personality,backend=workload.backend,seed=workload.seed,
        tokens=generated,text=tok.decode(generated,skip_special_tokens=True) if generated else '',
        prompt_tokens=len(tokens),
        counters=counters,valid=True,
        quality=quality,
        metrics={'host_loading_seconds':{'value':loading,'provenance':'measured-host'},
                 'host_build_lookup_seconds':{'value':compile_s,'provenance':'measured-host'},
                 'host_prefill_seconds':{'value':prefill,'provenance':'measured-host'},
                 'host_decode_seconds':{'value':decode,'provenance':'measured-host'},
                 'analytical_cycles':{'value':backend.cost['exposed_cycles'],'provenance':'analytical-v2-uncalibrated'},
                 'physical_timing':{'value':None,'provenance':'unavailable'},
                 'power':{'value':None,'provenance':'unavailable'}},
        toolchain={'python':platform.python_version(),'transformers':transformers.__version__,
                   'upstream':upstream.REVISION,'build_id':backend.build_id})
    if derived: result['derived_candidate']=derived_record(derived)
    store=Store(root/'research')
    try:
        result['model_record']=store.save('llm-model',info)
        key=store.save('llm-generation',result)
    finally: store.close()
    emit('result',dict(result,record_id=key)); return result
