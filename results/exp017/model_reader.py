from __future__ import annotations

# LIMINAL Continuity Pilot on the actual frozen MiniGPT-01 checkpoints.
# A priori criteria (fixed before result inspection):
# Primary: M1F1 - M0F1 first 128 after recurring A <= -0.05 nats, improving
# at least 4/5 nonoverlapping text streams on average over the five bases.
# Guardrails: B_early, B_late, A_return_late each <= +0.025 nats.
# Negative controls: C with stale A identifier, and no explicit domain key.
# Report all tests and interaction. No tuning on this holdout; not EXP-016.
from collections import OrderedDict, defaultdict
from io import BytesIO
import csv, hashlib, json, os, pickletools, platform, sys, time, zipfile
import numpy as np

CHECKPOINTS=range(900,905)
L=1536
EARLY=128
BASELINE_CHECK_WINDOWS=512
RATE=.20
BLEND=.60
PRIOR=8.
STRIDE=16
KEYS=('M0F0','M0F1','M1F0','M1F1')
D,H,C,N=64,4,64,2

def parse_torch_weights(archive, seed):
    # Minimal non-executing reader for this known torch.save tensor archive.
    # No pickle.load/unpickle, function imports, object construction or raw execution.
    prefix=f'baseline_{seed}/'
    with zipfile.ZipFile(BytesIO(archive.read(f'baseline_{seed}.pt'))) as z:
        def storage(arg):
            kind,typ,index,device,size=arg
            assert kind=='storage' and typ=='torch FloatStorage' and device=='cpu'
            assert index.isdecimal() and 0 <= size <= 1000000
            raw=z.read(prefix+'data/'+index)
            assert len(raw)==4*size
            return np.frombuffer(raw,dtype='<f4')
        def tensor(args):
            arr,off,shape,strides,reqgrad,hooks=args
            assert not reqgrad and not hooks and off==0
            assert len(shape) in (1,2) and np.prod(shape)==arr.size
            expected=(1,) if len(shape)==1 else (shape[1],1)
            assert strides==expected
            return arr.reshape(shape)
        assert z.read(prefix+'byteorder')==b'little'
        stack,memo,mark=[],{},object()
        def pop_mark():
            i=len(stack)-1
            while stack[i] is not mark: i-=1
            result=stack[i+1:]; del stack[i:]
            return result
        for op, arg, pos in pickletools.genops(z.read(prefix+'data.pkl')):
            name=op.name
            if name=='PROTO': assert arg==2
            elif name=='EMPTY_DICT': stack.append({})
            elif name=='EMPTY_TUPLE': stack.append(())
            elif name=='MARK': stack.append(mark)
            elif name in ('BINPUT','LONG_BINPUT'): memo[arg]=stack[-1]
            elif name in ('BINGET','LONG_BINGET'): stack.append(memo[arg])
            elif name in ('BINUNICODE','BININT','BININT1','BININT2'): stack.append(arg)
            elif name=='NEWFALSE': stack.append(False)
            elif name=='NEWWTRUE' or name=='NEWTRUE': stack.append(True)
            elif name=='GLOBAL':
                assert arg in ('collections OrderedDict','torch._utils _rebuild_tensor_v2','torch FloatStorage')
                stack.append(arg)
            elif name=='TUPLE': stack.append(tuple(pop_mark()))
            elif name in ('TUPLE1','TUPLE2','TUPLE3'):
                n=int(name[-1]); st=tuple(stack[-n:]); del stack[-n:]; stack.append(st)
            elif name=='BINPERSID': stack.append(storage(stack.pop()))
            elif name=='REDUCE':
                args,fn=stack.pop(),stack.pop()
                if fn=='torch._utils _rebuild_tensor_v2': stack.append(tensor(args))
                elif fn=='collections OrderedDict':
                    assert args==()
                    stack.append(OrderedDict())
                else: raise ValueError(f'Unrecognized reduce: {fn!r}')
            elif name=='SETITEM':
                val,key=stack.pop(),stack.pop(); stack[-1][key]=val
            elif name=='SETITEMS':
                pairs=pop_mark(); assert len(pairs)%2==0
                stack[-1].update(zip(pairs[::2],pairs[1::2]))
            elif name=='BUILD':
                arg=stack.pop()
                assert type(stack[-1]) is OrderedDict and set(arg)=={'_metadata'}
            elif name=='STOP':
                assert len(stack)==1
                ck=stack.pop()
                assert ck['seed']==seed and ck['vocab']==66 and ck['config']==dict(width=D,heads=H,context=C,layers=N)
                assert np.array_equal(ck['state']['head.weight'],ck['state']['token.weight'])
                return ck
            else: raise ValueError(f'Unsupported pickle opcode at {pos}: {name}')
        raise ValueError('missing STOP')

def softmax(z):
    p=np.exp(z-z.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)

# Exact GELU approximation in float32 by a stable erf approximation.
# Max abs error of Abramowitz-Stegun 7.1.26 ~= 1.5e-7.
def gelu(x):
    a=x*.7071067811865475
    t=1/(1+.3275911*np.abs(a))
    erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*np.exp(-a*a)
    return .5*x*(1+np.sign(a)*erf)

def gpt(w,x):
    def norm(a,key):
        h=a-a.mean(-1,keepdims=True)
        return w[key+'weight']*h/np.sqrt((h*h).mean(-1,keepdims=True)+1e-5)+w[key+'bias']
    def lin(a,key):
        return a@w[key+'weight'].T+w[key+'bias']
    B,T=x.shape
    a=w['token.weight'][x]+w['pos.weight'][:T]
    mask=np.tri(T,dtype=bool)
    for i in range(N):
        p=f'blocks.{i}.'
        q,k,v=np.split(lin(norm(a,p+'ln1.'),p+'attn.qkv.'),3,axis=-1)
        def heads(v): return v.reshape(B,T,H,D//H).transpose(0,2,1,3)
        q,k,v=map(heads,(q,k,v))
        attn=softmax(np.where(mask,(q@k.swapaxes(-1,-2))*.25,-np.inf))
        a=a+lin((attn@v).transpose(0,2,1,3).reshape(B,T,D),p+'attn.out.')
        a=a+lin(gelu(lin(norm(a,p+'ln2.'),p+'mlp.0.')),p+'mlp.2.')
    return norm(a,'norm.')@w['head.weight'].T

def logits_for_segment(w, chars, prefix):
    n=len(chars)
    seq=np.r_[prefix,chars]
    batches=defaultdict(list)
    for i in range(0,n,STRIDE):
        count=min(STRIDE,n-i)
        x=seq[max(0,i-(C-STRIDE)):i+count]
        assert len(x)<=C and x[-1]==seq[i+count-1]
        batches[len(x)].append((i,count,x))
    out=np.empty((n,len(w['head.weight'])),dtype=np.float32)
    for items in batches.values():
        for start in range(0,len(items),16):
            rows=items[start:start+16]
            logits=gpt(w,np.asarray([x for _,_,x in rows]))
            for row,(i,count,_) in enumerate(rows):
                out[i:i+count]=logits[row,-count:]
    return out, seq[:-1], np.r_[prefix,seq[:-2]]

def benchmark(fs, vocab, configs, flags):
    # Dense arrays bounded by a fixed V^3 table per namespace; reused across all conditions.
    # Each arm computes the same cache and update, but gates continued state or feedback.
    count=np.zeros((2,vocab,vocab,vocab),dtype=np.int32)
    adaptation=np.zeros((vocab,vocab),dtype=np.float64)
    results={}
    memory,feedback=flags
    for seg,(key,domain,logits,cur,prev,targets) in enumerate(fs):
        if seg: count *= memory
        if configs=='no_key_recurrence': domain=0
        out=[]
        for l,c,p,y in zip(logits,cur,prev,targets):
            state=count[domain,p,c]
            total=state.sum()
            alp=BLEND*total/(total+PRIOR)
            base=softmax(l+feedback*adaptation[c])
            cache=(state + 1./vocab)/(total+1.)
            probs=(1-alp)*base + alp*cache
            out.append(-np.log(probs[y]))
            # Neither cache nor feedback sees y until after this prediction is scored.
            state[y]+=1
            g=base.copy(); g[y]-=1
            adaptation[c]-=RATE*((1-alp)*base[y]/probs[y])*g
        o=np.asarray(out)
        results[key+'_early']=float(o[:EARLY].mean())
        results[key+'_late']=float(o[-EARLY:].mean())
        results[key+'_all']=float(o.mean())
    results['overall']=float(np.mean([results['A_all'],results['B_all'],results['A_return_all']]))
    return results

def run(archive_path, corpus_bytes):
    t0=time.perf_counter()
    a=zipfile.ZipFile(archive_path)
    info=json.loads(a.read('dataset.json'))
    sha=hashlib.sha256(corpus_bytes).hexdigest()
    assert sha==info['sha256']
    text=corpus_bytes.decode('utf-8')
    chars=info['chars']
    stoi={c:i for i,c in enumerate(chars)}
    enc=lambda s: np.fromiter((stoi.get(c,len(chars)) for c in s),dtype=np.int64,count=len(s))
    prefix=stoi['\n']
    raw_test=text[sum(info['splits'][:2]):]
    assert len(raw_test)==info['splits'][2]
    base_expected={int(row['seed']):float(row['test_nll']) for row in csv.DictReader(a.read('baseline_metrics.csv').decode().splitlines())}
    check_starts=np.random.RandomState(8100).randint(0,2**32,size=BASELINE_CHECK_WINDOWS,dtype=np.uint32).astype(np.int64)%(len(raw_test)-C-1)
    rng=np.random.default_rng(34911)
    tests={}
    # Five source streams from nonoverlapping contiguous regions; transformation
    # B reverses the order of chronological characters solely to induce a shift.
    for i, block in enumerate(np.array_split(np.arange(len(raw_test)),5)):
        start=int(rng.integers(int(block[0]),int(block[-1])-3*L))
        A1,B,A2=[raw_test[start+j*L:start+(j+1)*L] for j in range(3)]
        assert all(len(s)==L for s in [A1,B,A2])
        tests[i]=(start,enc(A1),enc(B[::-1]),enc(A2),enc(A2.swapcase()))
    base_checks={}
    testenc=enc(raw_test)
    rows=[]
    for seed in CHECKPOINTS:
        ck=parse_torch_weights(a,seed)
        assert ck['data_sha256']==sha
        w=ck['state']
        base_logits=gpt(w,testenc[check_starts[:8,None]+np.arange(C)])
        altered=testenc[check_starts[:8,None]+np.arange(C)]; altered[:,C//2:]=(altered[:,C//2:]+1)%info['vocab']
        assert np.allclose(base_logits[:,:C//2],gpt(w,altered)[:,:C//2],rtol=1e-6,atol=1e-6)
        total_nll=0.
        for st in np.array_split(check_starts,64):
            sample=testenc[st[:,None]+np.arange(C+1)]
            probs=softmax(gpt(w,sample[:,:-1]))
            total_nll+=float((-np.log(np.take_along_axis(probs,sample[:,1:,None],axis=-1))).sum())
        nll=total_nll/(len(check_starts)*C)
        base_checks[str(seed)]={'numpy_NLL':nll,'archived_torch_NLL':base_expected[seed],'difference':nll-base_expected[seed]}
        for i,(start,A1,B,A2,C2) in tests.items():
            shared=[(key,dom,*logits_for_segment(w,seg,prefix),seg) for key,dom,seg in [('A',0,A1),('B',1,B)]]
            a_return=('A_return',0,*logits_for_segment(w,A2,prefix),A2)
            c_return=('A_return',0,*logits_for_segment(w,C2,prefix),C2)
            for cond,fs in [('keyed_recurrence',shared+[a_return]),
                            ('keyed_stale_label',shared+[c_return]),
                            ('no_key_recurrence',shared+[a_return])]:
                raw={}
                for m,f in [(0,0),(0,1),(1,0),(1,1)]:
                    raw[f'M{m}F{f}']=benchmark(fs,info['vocab'],cond,(m,f))
                assert raw['M0F0']['A_all']==raw['M1F0']['A_all']
                assert raw['M0F1']['A_all']==raw['M1F1']['A_all']
                rows.append(dict(seed=seed,stream=i,test_offset=start,condition=cond,result=raw))
    summary={}
    for cond in ['keyed_recurrence','keyed_stale_label','no_key_recurrence']:
        subset=[r for r in rows if cond==r['condition']]
        summ={}
        for m in subset[0]['result'][KEYS[0]]:
            nll=np.array([[r['result'][k][m] for k in KEYS] for r in subset])
            delta=nll[:,3]-nll[:,1]
            ds=np.array([delta[[r['stream']==i for r in subset]].mean() for i in range(5)])
            summ[m]={'mean_NLL':dict(zip(KEYS,nll.mean(axis=0).tolist())),
                     'carry_given_feedback_nats':float(delta.mean()),
                     'carry_given_feedback_by_stream':ds.tolist(),
                     'feedback_given_carry_nats':float((nll[:,3]-nll[:,2]).mean()),
                     'interaction_nats':float((nll[:,3]-nll[:,2]-nll[:,1]+nll[:,0]).mean())}
        summary[cond]=summ
    rr=summary['keyed_recurrence']; primary=rr['A_return_early']
    verdict={'primary_pass':primary['carry_given_feedback_nats']<=-.05 and sum(n<0 for n in primary['carry_given_feedback_by_stream'])>=4,
             'guardrails_pass':all(rr[x]['carry_given_feedback_nats']<=.025 for x in ('B_early','B_late','A_return_late'))}
    print(json.dumps({'base_weights':'LIMINAL-MiniGPT-01-Baselines.zip','data_sha256':sha,
                      'parameters_frozen_base':108416,'base_checks':base_checks,
                      'windows_and_no_future':'stride 16, up to 64 previous characters, resets at each boundary; asserts causal invariance',
                      'position_scores':len(rows)*len(KEYS)*3*L,
                      'NLL_unit':'nats per character','rows':rows,'summary':summary,
                      'verdict':verdict,'wall_seconds':time.perf_counter()-t0,
                      'numpy_version':np.__version__,'python_version':platform.python_version()},indent=2))

if __name__=='__main__':
    run(sys.argv[1],sys.stdin.buffer.read())
