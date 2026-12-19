import re,sys,collections
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])][1:]
def grp(p):
    p=re.sub(r'\[\d+\]','[*]',p); p=re.sub(r'_rep(__\d+)?|_reg_\d+|_reg\[.*','_reg',p); p=re.sub(r'_\d+$','',p)
    parts=p.split('/'); return '/'.join(parts[:-1])[:80]
g=collections.OrderedDict()
for s,l,a,b in rows:
    k=(grp(a),grp(b))
    if k not in g: g[k]=[float(s),int(l),0]
    g[k][2]+=1
for (a,b),(s,l,c) in list(g.items())[:int(sys.argv[2]) if len(sys.argv)>2 else 25]: print(f"{s:8.3f} {l:3d} {c:4d}  {a}  ->  {b}")
