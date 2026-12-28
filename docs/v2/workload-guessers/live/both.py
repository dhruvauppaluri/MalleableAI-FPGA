"""Safe learning while serving, one request in memory at a time. Train and dev only.
same: learns from all train requests, then goes on through dev. new: learned from half of the patterns, scored without
learning on dev requests of the other half. gate: at each position use whichever guesser was right more often lately."""
import json, os, sys, time
import numpy as np, torch
from types import SimpleNamespace as NS
from optimizer.serving import adapt as base, adapt_online as ao
R=os.environ['BUILD']+'/'                      # the main checkout's build directory
CK=os.environ['CHECKPOINT']
out,limit,names=sys.argv[1],int(sys.argv[2]),sys.argv[3:]
ctx=ao._context(NS(checkpoint=CK,first=R+'guesser-data/s3.pt',second=R+'guesser-data/t3.pt',data=R+'workload-guessers/data'))
words=ctx.ranked[:base.WORDS]; wordarr=np.asarray(words); proto=ao.Learner(ctx.first,ctx.second,words,ctx.embedding,ctx.deviation); proto.W=None
VAR={'3e-4':(3e-4,0.)}
import copy
def new(v):
    l=copy.copy(proto); l.out=proto.out.clone(); l.rule='soft'; l.eta,l.pull=VAR[v]; return l
@torch.no_grad()
def learn(l,St):
    for a in range(0,St.n,16):
        l.learn(St,a,min(a+16,St.n))
        if l.pull: l.out-=l.pull*(l.out-proto.out)
def look(l,St): return l.run(St,[(0,St.n)],learn=False)
def gate(f,g,text):
    nxt=np.array(text.output[1:]+[-1]); rf,rg=wordarr[f[0]]==nxt,wordarr[g[0]]==nxt; use=np.zeros(len(nxt),bool); ef=eg=.5
    for i in range(len(nxt)):
        use[i]=eg>ef; ef=.95*ef+.05*rf[i]; eg=.95*eg+.05*rg[i]
    return tuple(np.where(use,y,x) for x,y in zip(f,g))
def score(text,f,mem=None):
    r=base.walk([text],f,words,mem)[0]; return r['tokens'],r['steps']
from compiler.copied_guess import CopiedGuess
TAU=(.5,.7)
class Proven:
    """The request's own copies; the kept memory joins only while its guesses, judged at every token, have been right."""
    def __init__(s,text,memory,tau):
        s.own=CopiedGuess(text); s.all=CopiedGuess(text,memory=memory,longest=base.MEMORY_LONGEST); s.tau,s.trust=tau,0.
    def add(s,token):
        g=s.all.find()
        if g is not None: s.trust=.9*s.trust+.1*(g==token)
        s.own.add(token); s.all.add(token)
    def find(s,*then): return (s.all if s.trust>s.tau else s.own).find(*then)
    def score(s,a,b): s.own.score(a,b)
    better=property(lambda s:s.own.better)
def proven(text,f,mem,tau):
    keep=base.CopiedGuess; base.CopiedGuess=lambda prompt: Proven(prompt,mem,tau)
    try: return score(text,f)
    finally: base.CopiedGuess=keep
rec={}
for name in names:
    t0=time.time(); W=base.Workload(ctx.root/name); rows=[x for x in json.load(open(R+f'workload-guessers/data/{name}.json'))]
    tr=[(x,r['pattern']) for x,r in zip(W.texts,rows) if x.part=='train'][:limit]; dv=[(x,r['pattern']) for x,r in zip(W.texts,rows) if x.part=='dev'][:limit]
    kinds=sorted({p for _,p in tr+dv}); fold={p:i%2 for i,p in enumerate(kinds)}
    full={v:new(v) for v in VAR}; half={(v,k):new(v) for v in VAR for k in (0,1)}
    for x,p in tr:
        St=ao.stream_of(W,[x],ctx.first,ctx.embedding,ctx.deviation)
        for v in VAR: learn(full[v],St); learn(half[v,fold[p]],St)
    mems={'all':{},0:{},1:{}}; base.remember(mems['all'],[x for x,_ in tr])
    for k in (0,1): base.remember(mems[k],[x for x,p in tr if fold[p]==k])
    got={}
    def put(key,s): a=got.setdefault(key,dict(tokens=[],steps=[])); a['tokens'].append(s[0]); a['steps'].append(s[1])
    for x,p in dv:
        St=ao.stream_of(W,[x],ctx.first,ctx.embedding,ctx.deviation); f=look(proto,St); o=1-fold[p]
        put('A',score(x,f)); put('new kept',score(x,f,dict(mems[o]))); ms=dict(mems['all']); put('same kept',score(x,f,dict(ms)))
        for q in TAU: put(f'same proven{q}',proven(x,f,dict(ms),q)); put(f'new proven{q}',proven(x,f,dict(mems[o]),q))
        for v in VAR:
            g=look(full[v],St); h=look(half[v,o],St); gg,gh=gate(f,g,x),gate(f,h,x)
            put(f'same {v}',score(x,g)); put(f'new {v}',score(x,h)); put(f'same {v} gate',score(x,gg)); put(f'new {v} gate',score(x,gh))
            put(f'same {v} gate kept',score(x,gg,dict(ms))); put(f'new {v} gate kept',score(x,gh,dict(mems[o])))
            for q in TAU: put(f'same both{q}',proven(x,gg,dict(ms),q)); put(f'new both{q}',proven(x,gh,dict(mems[o]),q))
            learn(full[v],St)
        base.remember(mems['all'],[x])
    rec[name]={k:dict(v,**base.compare(v,got['A'])) for k,v in got.items()}
    json.dump(rec,open(out,'w'))
    print(f'{name} {time.time()-t0:.0f}s',' | '.join(f"{k} {100*(v['ratio']-1):+.1f}" for k,v in rec[name].items() if k!='A'),flush=True)
