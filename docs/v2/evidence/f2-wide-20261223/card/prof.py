# Time every command of the last decode step on the card, by putting a SYNC after each one.
import types,sys,collections
from dataclasses import replace
from compiler import f2_card as f2
from tools.f2 import run_card as rc
OPS={4:"DMA_STORE",1:"CONFIG",2:"DMA_LOAD",7:"VECTOR",12:"STREAM_GEMV",13:"GATHER",14:"SNAP",15:"GEMV_Q16",16:"SEQ_CFG",17:"SEQ_ATTEND",18:"SEQ_APPEND",19:"HEAD_GATHER"}
SUB={0:"",3:"requant",8:"argmax",11:"quantize",12:"rmsnorm",13:"rope",14:"residual",15:"swiglu",17:"remainder",18:"restore"}
P=int(sys.argv[1])
a=types.SimpleNamespace(checkpoint=None,shape="qwen",prompt_tokens=P,decode_steps=1,layers=1,stream_bytes=1024,tokens_only=True)
w=rc.prepare(a); p=w["program"]; c=list(p.commands)
syncs=[i for i,x in enumerate(c) if x&255==5]
print("other opcodes",collections.Counter(x&255 for x in c if x&255 not in OPS))
last=syncs[-2]; step=c[last+1:syncs[-1]]; sync=c[syncs[-1]]
out=c[:last]
for x in step: out+= [x,sync]
out=[(x & ~(255<<8)) | (i&255)<<8 for i,x in enumerate(out)]
q=replace(p,commands=tuple(out),memory=memoryview(p.memory).cast("I"),telemetry=())
W=f2.PciWindows("0000:34:00.0")
with f2.Card(W) as card:
    r=rc.run_once(card,q,20)
t=list(r.cycles)[-len(step):]; tot=collections.Counter(); n=collections.Counter()
for x,cy in zip(step,t):
    k=OPS.get(x&255,f"op{x&255}")+(" "+SUB.get(x>>16&255,str(x>>16&255)) if x&255==7 else ""); tot[k]+=cy; n[k]+=1
bad=[k for k,v in r.observations.items() if v!=w["expected"][k]]
print("positions",P+1,"commands",len(step),"cycles",sum(t),"mismatches",len(bad))
for k,v in tot.most_common(): print("%-20s n %3d cycles %8d"%(k,n[k],v))
W.close()
