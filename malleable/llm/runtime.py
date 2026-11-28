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


def generate(model, workload, root, emit=lambda *_: None):
    import transformers
    from transformers import AutoTokenizer
    from .models import transformer_spec_from_config
    from .backend import FabricBackend
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    emit('phase',{'phase':'inspection'})
    info=inspect(model,workload.context)
    if not info['supported']: raise ValueError('; '.join(info['errors']) or 'no legal personality')
    spec=transformer_spec_from_config(info['config'], workload.context, 'prefill')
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
    loading=time.monotonic()-start
    counters=[backend.stats_row()]
    workload_record={k:v for k,v in asdict(workload).items() if k!='candidate_case' or v is not None}
    result=dict(schema_version=1,base_model_id=info['base_model_id'],tokenizer_id=info['tokenizer_id'],
        variant_id=variant_id(info['base_model_id'],workload.wformat,derived),
        workload_id=workload.workload_id,workload=workload_record,config=cfg.__dict__,previous_config=None,
        configuration_id=identity({'config':cfg.__dict__,'uarch':PERSONALITIES[workload.personality].uarch}),
        microarchitecture={'schema_version':1,'parameters':PERSONALITIES[workload.personality].uarch,
            'provenance':'v2-unified-fabric'},
        input_token_hash=identity(tokens),status='completed',
        generation_mode='v2-fabric-compile',
        workload_identity_v2=identity({'input':tokens,'seed':workload.seed,'context':workload.context,
            'max_new':workload.max_new if workload.input_tokens is None else 0,'mode':'v2-fabric-compile',
            'memory':{'latency':workload.latency,'stalls':workload.stall_percent,'bandwidth':workload.bandwidth_percent}}),
        personality=workload.personality,backend=workload.backend,seed=workload.seed,
        tokens=[],text='',prompt_tokens=len(tokens),
        counters=counters,valid=True,
        quality={'status':'compile-only','selectable':False,
                 'note':'OpenTPU greedy decode retired; schedule is V2 fabric ISA'},
        metrics={'host_loading_seconds':{'value':loading,'provenance':'measured-host'},
                 'host_build_lookup_seconds':{'value':backend.compilation_seconds,'provenance':'measured-host'},
                 'rtl_cycles':{'value':backend.cost['exposed_cycles'],'provenance':'analytical-v2'},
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
