"""blend.py FIRST.pt SECOND.pt NEW.pt SHARE OUT.pt: the deployed guessers and a trained pair of the same shapes, averaged; SHARE is that of the trained pair."""
import sys, torch
base1, base2, new, share, out = sys.argv[1:]; share=float(share)
new=torch.load(new,weights_only=True); a=torch.load(base1,weights_only=True); b=torch.load(base2,weights_only=True)
sb=b['state'] if 'state' in b else b
assert new['scale']==a['scale'] or abs(float(new['scale'])-float(a['scale']))<1e-6
for name,old in (('state',a['state']),('second',sb)):
    assert set(new[name])==set(old),(set(new[name])^set(old)); 
    new[name]={k:(old[k].double()*(1-share)+v.double()*share).to(v.dtype) if v.is_floating_point() else v for k,v in new[name].items()}
torch.save(new,out); print(out.split('/')[-1],'ok')
