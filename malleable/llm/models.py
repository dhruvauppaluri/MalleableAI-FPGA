"""Read-only local checkpoint inspection and strict shard validation."""
import hashlib
import json
from pathlib import Path
from . import upstream
from .records import PERSONALITIES, CONTRACT
from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from ..records import identity

SUPPORTED = {'qwen3':'qwen3','qwen3_5':'qwen35','qwen3_5_text':'qwen35','lfm2':'lfm2'}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def local_file(root,name):
    if not isinstance(name,str) or Path(name).is_absolute(): raise ValueError('invalid checkpoint file')
    p=(root/name).resolve()
    if not p.is_relative_to(root) or not p.is_file(): raise ValueError('checkpoint path escapes root or missing: '+name)
    return p

def checkpoint(root):
    from safetensors import safe_open
    root=Path(root).resolve()
    c=json.loads(local_file(root,'config.json').read_text())
    if not isinstance(c,dict): raise ValueError('configuration must be an object')
    index=root/'model.safetensors.index.json'
    weight_map=None
    if index.exists():
        index=local_file(root,index.name)
        weight_map=json.loads(index.read_text()).get('weight_map')
        if not isinstance(weight_map,dict) or not weight_map: raise ValueError('invalid shard index')
        if any(not isinstance(k,str) or not isinstance(v,str) for k,v in weight_map.items()):
            raise ValueError('invalid shard index entry')
        files=[local_file(root,n) for n in sorted(set(weight_map.values()))]
    else:
        files=[local_file(root,n.name) for n in sorted(root.glob('*.safetensors'))]
    if not files: raise ValueError('local Safetensors checkpoint required; downloads are disabled')
    tensors={}; owners={}; bytes32=0
    for file in files:
        if file.suffix!='.safetensors': raise ValueError('only Safetensors weights are accepted')
        with safe_open(str(file),framework='pt',device='cpu') as f:
            for name in f.keys():
                if name in tensors: raise ValueError('duplicate tensor: '+name)
                if weight_map is not None and weight_map.get(name)!=file.name:
                    raise ValueError('shard index/tensor ownership mismatch')
                shape=f.get_slice(name).get_shape(); dtype=f.get_slice(name).get_dtype()
                if dtype not in ('F32','F16','BF16'): raise ValueError('unsupported checkpoint tensor dtype')
                count=1
                for d in shape: count*=d
                tensors[name]={'shape':shape,'dtype':dtype}; owners[name]=file.name
                if not name.startswith(('model.visual.','mtp.')): bytes32+=count*4
    if weight_map is not None and set(weight_map)!=set(tensors): raise ValueError('missing indexed tensors')
    weights={f.name:digest(f) for f in files}
    tok={}
    for name in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json',
                 'generation_config.json','chat_template.jinja','vocab.json','vocab.txt','merges.txt',
                 'added_tokens.json','tokenizer.model'):
        if (root/name).exists(): tok[name]=digest(local_file(root,name))
    if not (root/'tokenizer.json').exists(): raise ValueError('local tokenizer.json required')
    for file in (root/'chat_templates').glob('*.jinja'):
        name=str(file.relative_to(root)); tok[name]=digest(local_file(root,name))
    return root,c,files,tensors,bytes32,weights,tok

def transformer_spec_from_config(c, context=2048, phase='prefill'):
    """HF config.json -> V2 compiler spec. Not an OpenTPU Spec object."""
    text = c.get('text_config') if isinstance(c.get('text_config'), dict) else c
    model_type = c.get('model_type')
    family = {'qwen3': 'qwen', 'qwen3_5': 'qwen', 'qwen3_5_text': 'qwen',
              'lfm2': 'lfm'}.get(model_type)
    if family is None:
        raise ValueError('unsupported architecture; add an operator/compiler adapter')
    heads = int(text.get('num_attention_heads') or text.get('n_heads') or 1)
    kv = int(text.get('num_key_value_heads') or text.get('num_kv_heads') or heads)
    hidden = int(text.get('hidden_size') or text.get('d_model') or 1)
    head_dim = int(text.get('head_dim') or max(1, hidden // max(1, heads)))
    rope = text.get('rope_parameters') if isinstance(text.get('rope_parameters'), dict) else {}
    theta = text.get('rope_theta', rope.get('rope_theta', 1000000.0))
    partial = rope.get('partial_rotary_factor', 1.0)
    spec = dict(
        family=family,
        n_layers=int(text.get('num_hidden_layers') or text.get('n_layers') or 1),
        d_model=hidden,
        n_heads=heads,
        n_kv_heads=kv,
        head_dim=head_dim,
        d_ff=int(text.get('intermediate_size') or text.get('d_ff') or hidden * 4),
        vocab=int(text.get('vocab_size') or 1),
        seq=int(context),
        batch=1,
        phase=phase,
    )
    spec['rope_theta'] = float(theta) if theta is not None else 1000000.0
    spec['partial_rotary_factor'] = float(partial) if partial is not None else 1.0
    return spec


def inspect(root,context=2048):
    if type(context) is not int or not 2<=context<=2048 or context%128:
        raise ValueError('context allocation must be a multiple of 128, up to 2048')
    root,c,files,tensors,bytes32,weights,tok=checkpoint(root)
    family=SUPPORTED.get(c.get('model_type')); errors=[]; configs={}
    if c.get('auto_map'): errors.append('remote model code is disabled')
    if family is None: errors.append('unsupported architecture; add an operator/compiler adapter')
    if family=='qwen3' and (c.get('attention_bias',False) or c.get('use_sliding_window',False)
                          or c.get('rope_scaling') not in (None,{})):
        errors.append('Qwen3 bias/window/scaled-RoPE setting not implemented')
    if family and not errors:
        try:
            spec=transformer_spec_from_config(c, context)
            graph=from_transformer_spec(spec)
            for name,p in PERSONALITIES.items():
                try:
                    cfg=p.fabric_profile()
                    schedule=compile_model(graph, cfg)
                    device=p.config(spec, context)
                    configs[name]={'legal':True,'config':device.__dict__,
                                   'schedule_ops':len(schedule),
                                   'simulated_memory_bytes':device.DRAM_BYTES,
                                   'estimated_peak_host_bytes':bytes32+device.DRAM_BYTES}
                except (ValueError,AssertionError,KeyError) as error:
                    configs[name]={'legal':False,'reason':str(error)}
        except (ValueError,KeyError,AssertionError) as error: errors.append(str(error))
    return {'schema_version':1,'path':str(root),'family':family,'model_type':c.get('model_type'),
            'base_model_id':identity({'config':c,'weight_files':weights}),
            'tokenizer_id':identity(tok),'weight_files':weights,'tokenizer_files':tok,
            'tensor_count':len(tensors),'fp32_tensor_bytes':bytes32,'config':c,
            'personalities':configs,'supported':bool(configs) and any(v['legal'] for v in configs.values()) and not errors,
            'errors':errors,'numeric_contract':CONTRACT,'upstream_revision':upstream.REVISION,
            'physical_fit':'unavailable','context_limit':context,
            'operations':{'qwen3':['matrix','rmsnorm','rope','softmax','swiglu','kv-cache'],
                          'qwen35':['matrix','rmsnorm','rope','softmax','swiglu','gated-deltanet','convolution','kv-cache'],
                          'lfm2':['matrix','rmsnorm','rope','softmax','swiglu','short-convolution','kv-cache']}.get(family,[]),
            'unsupported_features':['multimodal inputs','arbitrary remote architectures','GGUF','sampling','training']}

def load(root):
    import numpy as np
    import torch
    from safetensors import safe_open
    root,c,files,tensors,_,_,_=checkpoint(root); out={}
    for file in files:
        with safe_open(str(file),framework='pt',device='cpu') as f:
            for name in f.keys():
                if name.startswith(('model.visual.','mtp.')): continue
                key=name.replace('model.language_model.','model.',1)
                if key in out: raise ValueError('ambiguous normalized tensor name')
                value=f.get_tensor(name).to(torch.float32).numpy()
                if not np.isfinite(value).all(): raise ValueError('nonfinite tensor: '+name)
                out[key]=value
    return out
