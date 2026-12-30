"""Tokens/s of people_run and ratios, with 95% bootstrap intervals over people. Counted: min(made, answer - 1).

  python -m tools.f2.people_ratios OUT.json...        runs of one model; the files count as separate runs
"""
import json, random, sys
def load(*f): 
    out=[]
    for i,x in enumerate(f):
        d=json.load(open(x)); T=d['texts']
        for r in d['runs']:
            a,b=T[f"{r['person']}-{r['chat']}"]['spans'][r['turn']]
            out.append(dict(r,run=(i,r['repeat']),got=min(r['made'],b-a-1)))
    return out
for name,files in (('runs',sys.argv[1:]),):
    R=load(*files); arms=list(dict.fromkeys(r['arm'] for r in R)); P=sorted({r['person'] for r in R},key=str); S={}
    for r in R:
        s=S.setdefault((r['arm'],r['person']),[0,0,0,0]); s[0]+=r['got']; s[1]+=r['cycles']; s[2]+=r['steps']; s[3]+=r['made']
    def sp(a,pp): return 250e6*sum(S[a,p][0] for p in pp)/sum(S[a,p][1] for p in pp)
    g=random.Random(1); B=[[g.choice(P) for _ in P] for _ in range(5000)]
    ci=lambda f:'%.3f [%.3f, %.3f]'%((f(P),)+tuple(sorted(f(b) for b in B)[k] for k in (125,4874)))
    print('==',name,len(P),'people',len({r['run'] for r in R}),'runs')
    for a in arms:
        per={}
        for r in R:
            if r['arm']==a: q=per.setdefault(r['run'],[0,0]); q[0]+=r['got']; q[1]+=r['cycles']
        fm=sorted(r['first_ms'] for r in R if r['arm']==a and 'first_ms' in r)
        print(f"{a:12} {ci(lambda pp:sp(a,pp))} tok/s; x plain {ci(lambda pp:sp(a,pp)/sp('plain',pp))}; made/step {sum(S[a,p][3] for p in P)/sum(S[a,p][2] for p in P):.3f}; ms/step {sum(S[a,p][1] for p in P)/sum(S[a,p][2] for p in P)/250e3:.3f}; runs {['%.2f'%(250e6*q[0]/q[1]) for q in per.values()]}", f"first ms median {fm[len(fm)//2]:.1f}" if fm else '')
    for a,b in (('full','network'),('full','copies'),('full','only-copies'),('copies','network'),('network','only-copies')):
        if a in arms and b in arms: print(a,'/',b,ci(lambda pp:sp(a,pp)/sp(b,pp)))
