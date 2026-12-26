"""Exploratory cross-block sensitivity test (not NLL or latency).
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 block_canary.py LIMINAL-MiniGPT-04-Context256.zip
Uses existing checkpoints 1000–1004 without retraining. Requires NumPy and SciPy.
"""
import collections, io, json, pickle, sys, zipfile
import numpy as np
from scipy.special import erf

def checkpoint(blob):
    # The only deserialization globals are explicit value constructors below.
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        root = next(n.split('/',1)[0] for n in archive.namelist() if n.endswith('/data.pkl'))
        assert archive.read(root+'/byteorder')==b'little'
        def tensor(storage, offset, shape, strides, requires_grad, metadata):
            assert len(shape)==len(strides) and all(t>=0 for t in (offset,*shape,*strides))
            return np.ndarray(shape=shape,dtype='<f4',buffer=storage,offset=offset*4,
                              strides=tuple(i*4 for i in strides)).copy()
        class StateReader(pickle.Unpickler):
            def find_class(self, module, name):
                return {('collections','OrderedDict'):collections.OrderedDict,
                        ('torch','FloatStorage'):'f32',
                        ('torch._utils','_rebuild_tensor_v2'):tensor}[module,name]
            def persistent_load(self, item):
                tag,dtype,key,device,size=item
                assert tag=='storage' and dtype=='f32' and device=='cpu' and key.isdigit()
                b=archive.read(root+'/data/'+key)
                assert len(b)==4*size
                return b
        return StateReader(io.BytesIO(archive.read(root+'/data.pkl'))).load()

def predict(s,toks,mode):
    B,T=toks.shape;H,D=4,64
    x=s['token.weight'][toks]+s['pos.weight'][:T]
    def lin(x,p):
        return x@s[p+'.weight'].T+s[p+'.bias']
    def norm(x,p):
        y=x-x.mean(-1,keepdims=True)
        return y/np.sqrt((y*y).mean(-1,keepdims=True)+1e-5)*s[p+'.weight']+s[p+'.bias']
    qid=np.arange(T)[:,None];kid=np.arange(T)[None,:]
    mask=qid>=kid
    if mode=='fixed':
        mask &= qid//64==kid//64
    if mode=='bridge':
        mask &= qid//64-kid//64<=1
    for layer in range(2):
        p=f'blocks.{layer}'
        q,k,v=[a.reshape(B,T,H,D//H).transpose(0,2,1,3)
               for a in np.split(lin(norm(x,p+'.ln1'),p+'.attn.qkv'),3,-1)]
        score=np.where(mask,q@k.swapaxes(-1,-2)/4.,-np.inf)
        w=np.exp(score-score.max(-1,keepdims=True));w/=w.sum(-1,keepdims=True)
        x=x+lin((w@v).transpose(0,2,1,3).reshape(B,T,D),p+'.attn.out')
        m=lin(norm(x,p+'.ln2'),p+'.mlp.0')
        x=x+lin(.5*m*(1.+erf(m/np.sqrt(np.float32(2)))),p+'.mlp.2')
    return norm(x,'norm')@s['head.weight'].T

def main(filename):
    rng=np.random.default_rng(20261226)
    rows=[]
    with zipfile.ZipFile(filename) as archive:
        for seed in range(1000,1005):
            ch=checkpoint(archive.read(f'context256_{seed}.pt'))
            assert ch['context']==256 and ch['seed']==seed
            s=ch['state']
            assert np.array_equal(s['head.weight'],s['token.weight'])
            x=rng.integers(0,65,size=(24,256)); y=x.copy()
            y[:,64:128]=(y[:,64:128]+17)%65
            assert np.array_equal(x[:,:64],y[:,:64]) and np.array_equal(x[:,128:],y[:,128:])
            for mode in ('dense','fixed','bridge'):
                a=predict(s,x,mode); b=predict(s,y,mode)
                assert np.array_equal(a[:,:64],b[:,:64]), 'future affected past'
                a,b=a[:,128:192],b[:,128:192]
                d=np.abs(a-b).max(axis=-1)
                found=int((d>1e-5).sum())
                assert found==0 if mode=='fixed' else found==d.size
                rows.append(dict(seed=seed,mode=mode,positions=d.size,changed_logits=found,
                                 changed_argmax=int((a.argmax(-1)!=b.argmax(-1)).sum()),
                                 mean_max_logit_delta=float(d.mean()),max_delta=float(d.max())))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':
    main(sys.argv[1])

