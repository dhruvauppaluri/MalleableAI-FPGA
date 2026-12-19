import re,sys,collections
def base(pin):
    p=pin.rsplit('/',1)[0]
    p=re.sub(r'\[\d+\]','[*]',p); p=re.sub(r'(_rep(__\d+)?)+','',p)
    p=re.sub(r'_reg(_r\d+)?(_\d+)*(_\d+_\d+)?(/RAM\w+)?$','_reg',p)
    p=re.sub(r'_reg_(bram|uram)_\d+','_reg',p); p=re.sub(r'memory_reg_\d+','memory_reg',p)
    p=re.sub(r'memory_reg_bram_\d+','memory_reg',p)
    return p
def chain(cells):
    out=[]
    for c in cells.split():
        name,ref=c.rsplit(':',1)
        n=re.sub(r'\[\d+\]','[*]',name)
        n=re.sub(r'(_i_\d+(__\d+)?|_reg_i_\d+|/DSP_\w+_INST|_rep(__\d+)?|_\d+$)','',n)
        n=re.sub(r'_i$','',n)
        k=n if not ref.startswith('DSP') else n+'(DSP)'
        if not out or out[-1]!=k: out.append(k)
    return out
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])][1:]
fam=collections.OrderedDict()
for s,lv,dp,a,b,cells in rows:
    k=(base(a),base(b))
    if k not in fam: fam[k]=dict(slack=float(s),levels=int(lv),dp=float(dp),n=0,chain=chain(cells))
    fam[k]['n']+=1
N=int(sys.argv[2]) if len(sys.argv)>2 else 12
for i,((a,b),d) in enumerate(list(fam.items())[:N]):
    print(f"#{i+1} slack {d['slack']:.3f} ns  levels {d['levels']}  datapath {d['dp']:.2f} ns  endpoints {d['n']}")
    print(f"   {a}  ->  {b}")
    print("   via: "+"  >  ".join(d['chain'])[:900])
print("families in worst 3000:",len(fam), " slack of path 3000:", rows[-1][0])
