"""Words, guesses and stage times of a live program (ADR-0023) on the card.

  python -m tools.f2.step_trace PROGRAM.run OUT.json CARD CHECKPOINT

Runs the text twice: as it is, and with two more SYNCs a step, before the head and after its pick. The stages of the
second run are: the layers with the host's work between steps, the pick, the guesser. Fails if a token differs.
"""
import sys,json,pickle,gc,statistics
from dataclasses import replace
from compiler.copied_guess import CopiedGuess
from compiler.f2_card import CLOCK_HZ,Card,PciWindows
from compiler import f2_card
from compiler.command_ring import SLOT_BYTES
import struct
run,out,pci,ck=sys.argv[1:5]
w=pickle.load(open(run,'rb')); p=replace(w['program'],memory=memoryview(w['program'].memory).cast('I')); live=p.live; n=len(w['text'])-1
op=lambda c:c&255
s0=next(iter(live.steps.values())); assert op(s0[-1])==5,'no SYNC at the end'
def cuts(step):
    g=[i for i,c in enumerate(step) if op(c)==15]; assert len(g)>20
    return g[-9],g[-8]+1          # the head starts, the head has picked
class Traced(Card):
    log=None; split=False
    def _extend(self,parts):      # note what the step was given, and add SYNCs between its stages
        if self.split:
            step=parts[1]; k=len(step)//SLOT_BYTES; a,b=self.cuts; y=step[-SLOT_BYTES:]
            parts=(parts[0],step[:a*SLOT_BYTES]+y+step[a*SLOT_BYTES:b*SLOT_BYTES]+y+step[b*SLOT_BYTES:]); self._syncs+=2
        super()._extend(parts)
win=PciWindows(pci)
res={}
try:
    with Traced(win,timeout=10) as card:
        gc.collect(); gc.freeze(); gc.disable()
        # every step's outcome as the host reads it: token, next guess, and the same after a right guess
        rows=[]; read=win.memory_read
        def noted(address,size):
            d=read(address,size)
            if size==16 and address==4*live.outcome: rows.append(struct.unpack('<4I',d))
            return d
        win.memory_read=noted
        for name in ('plain','split'):
            card.split=name=='split'; card.cuts=cuts(s0); rows.clear(); copied=CopiedGuess(w['prompt']); used=[]
            find=copied.find
            def finder():
                x=find(); used.append((x,copied.better)); return x
            copied.find=finder
            text,kinds,cycles=card.generate(p,n,copied=copied)
            assert text[:n+1]==w['text'],'the text differs from the reference'
            steps=cycles[p.prefill_syncs:]
            row,right,guess=rows[0],live.paired,None
            seq=[]; g=(row[3] if right else row[1])
            for i,(pos,ok,copy) in enumerate(kinds):
                net=live.words[g] if g<len(live.words) else None; c,b=used[i]
                given=c if (c is not None and b) else net
                row=rows[i+1]; assert (given==row[0])==ok,(i,given,row)
                seq.append([given,row[0]]+([row[2]] if ok else [])+[int(copy)]); g=row[3] if ok else row[1]
            res[name]=dict(cycles=list(steps),steps=seq,prompt_cycles=sum(cycles[:p.prefill_syncs]))
finally: win.close()
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained(ck)
res.update(first=w['text'][0],prompt=t.decode(w['prompt']),clock=CLOCK_HZ,commands=len(s0),words={i:t.decode([i]) for s in res['plain']['steps'] for i in s[:-1]+[w['text'][0]]},pieces=[t.decode(w['text'][:i+1]) for i in range(len(w['text']))])
a,b=res['plain'],res['split']; k=[b['cycles'][i::3] for i in range(3)]
print(w['source'],'tok/s',round((len(a['steps'])+sum(len(s)==4 for s in a['steps']))/sum(a['cycles'])*CLOCK_HZ,1),'step',statistics.median(a['cycles']),'stages',[statistics.median(x) for x in k],'same guesses',a['steps']==b['steps'],flush=True)
json.dump(res,open(out,'w'))
