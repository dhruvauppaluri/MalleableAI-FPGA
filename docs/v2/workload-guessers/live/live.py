"""Learning while serving, on train and dev only (test is used up). Rate 1e-3 was chosen on python's dev."""
import json, os, sys, time
import numpy as np, torch
from types import SimpleNamespace as NS
from optimizer.serving import adapt as base, adapt_online as ao
R=os.environ['BUILD']+'/'                      # the main checkout's build directory
CK=os.environ['CHECKPOINT']
mode, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
ctx=ao._context(NS(checkpoint=CK,first=R+'guesser-data/s3.pt',second=R+'guesser-data/t3.pt',data=R+'workload-guessers/data'))
words=ctx.ranked[:base.WORDS]; rec={}
def learner(rule=None,eta=0.): return ao.Learner(ctx.first,ctx.second,words,ctx.embedding,ctx.deviation,rule,eta)
def score(texts,found,memory=None):
    r=base.walk(texts,found,words,memory); return dict(tokens=[x['tokens'] for x in r],steps=[x['steps'] for x in r])
def primed(texts):
    m={}; base.remember(m,texts); return m
def show(name,key,a,b):
    c=base.compare(a,b); rec.setdefault(name,{})[key]=dict(a=a,b=b,**c); return f"{key} {100*(c['ratio']-1):+.1f} [{100*(c['low']-1):+.1f},{100*(c['high']-1):+.1f}]"
def patterns(name,part):
    with open(R+f'workload-guessers/data/{name}.json') as f: return [x['pattern'] for x in json.load(f) if x['part']==part]
if mode=='each':
    for name in names:
        t=time.time(); W=base.Workload(ctx.root/name); train,dev=W.part('train'),W.part('dev'); texts=train+dev
        St=ao.stream_of(W,texts,ctx.first,ctx.embedding,ctx.deviation); starts,total=ao.offsets(texts); at=starts[len(train)]
        blocks=ao.blocks_of(St,'request'); cut=lambda f: ao.slice_found(f,at,total)
        frozen=cut(learner().run(St,[(0,St.n)],learn=False)); A=score(dev,frozen); B=score(dev,frozen,primed(train))
        line=[name,show(name,'kept',B,A)]
        for eta in (3e-4,1e-3,3e-3):
            f=cut(learner('soft',eta).run(St,blocks)); line.append(show(name,f'learn{eta:g}',score(dev,f),A))
            if eta==1e-3:
                L=score(dev,f,primed(train)); line.append(show(name,'learn+kept',L,A)); show(name,'learn+kept/kept',L,B)
        f=cut(learner('soft',1e-3).run(St,ao.blocks_of(St,'16'))); line.append(show(name,'every16',score(dev,f),A))
        # new patterns: learn from half the patterns, frozen on dev requests of the other half
        pt,pd=patterns(name,'train'),patterns(name,'dev'); kinds=sorted(set(pt)|set(pd)); got={k:[[],[]] for k in 'AL'}
        for fold in (0,1):
            mine=set(kinds[fold::2]); lr=learner('soft',1e-3)
            for i,p in enumerate(pt):
                if p in mine: lr.learn(St,*blocks[i])
            pick=[i for i,p in enumerate(pd) if p not in mine]
            for i in pick:
                a,b=blocks[len(train)+i]; g=lr.run(St,[(a,b)],learn=False); z=ao.slice_found(frozen,a-at,b-at)
                for k,fd in (('A',z),('L',g)):

                    s=score([dev[i]],fd); got[k][0]+=s['tokens']; got[k][1]+=s['steps']
        mk=lambda k: dict(tokens=got[k][0],steps=got[k][1]); line.append(show(name,'newpattern',mk('L'),mk('A')))
        print(' | '.join(line),f'| {time.time()-t:.0f}s',flush=True)
else:   # one learner serves all workloads, interleaved
    Ws={n:base.Workload(ctx.root/n) for n in names}; order=[]
    for part in ('train','dev'):
        ps={n:Ws[n].part(part) for n in names}
        for i in range(max(map(len,ps.values()))): order+=[(part,n,ps[n][i]) for n in names if i<len(ps[n])]
    lr,fr=learner('soft',1e-3),learner(); res={n:([[],[]],[[],[]]) for n in names}; learn=[]
    for part,n,text in order:
        St=ao.stream_of(Ws[n],[text],ctx.first,ctx.embedding,ctx.deviation); sp=[(0,St.n)]
        if part=='dev':
            for lrn,slot in zip((lr,fr),res[n]):
                s=score([text],lrn.run(St,sp,learn=False)); slot[0].extend(s['tokens']); slot[1].extend(s['steps'])
        t=time.time(); lr.learn(St,0,St.n)
        if base.DEVICE=='mps': torch.mps.synchronize()
        learn.append(time.time()-t)
    print('mixed, one guesser:',' | '.join(n+' '+show(n,'mixed',dict(tokens=res[n][0][0],steps=res[n][0][1]),dict(tokens=res[n][1][0],steps=res[n][1][1])) for n in names))
    print(f'learning per request on {base.DEVICE}: median {1000*np.median(learn):.0f} ms')
json.dump(rec,open(out,'w'))
