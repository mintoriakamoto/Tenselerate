"""CPU references for Tenselerate phases 2-4. NumPy only. No runtime hooks."""
import numpy as np
from math import erf
gelu=lambda x: x*(1+np.vectorize(erf)(x/np.sqrt(2)))/2

def tiled_ffn(x,up,down,tile=17):
    out=np.zeros((*x.shape[:-1],down.shape[1]))
    for i in range(0,up.shape[1],tile):
        j=i+tile
        out+=gelu(x@up[:,i:j])@down[i:j]
    return out

def softmax(z):
    x=np.exp(z-z.max(axis=-1,keepdims=True))
    return x/x.sum(axis=-1,keepdims=True)

def sparse(q,k,v,window=256,stride=64):
    # Absolute key indices divisible by stride plus causal trailing window.
    y=[]
    for t,query in enumerate(q):
        start=max(0,t-window+1)
        keys=np.r_[np.arange(0,start,stride),np.arange(start,t+1)]
        y.append(softmax(query@k[keys].T/np.sqrt(k.shape[1]))@v[keys])
    return np.asarray(y)

def greedy_verify(draft,target):
    """target logits come from teacher forcing on prefix + proposed tokens."""
    if len(target)!=len(draft)+1: raise ValueError("need one extra target position")
    result=[]
    for i,want in enumerate(np.argmax(target,axis=-1)):
        result.append(int(want))
        if i==len(draft) or draft[i]!=want: break
    return result

def quantize(weights,calibration):
    if not np.isfinite(weights).all() or not np.isfinite(calibration).all():
        raise ValueError("non-finite layer")
    best=np.inf
    baseline=calibration@weights
    for scale in np.linspace(.25,2,32)*np.mean(abs(weights)):
        signed=np.where(abs(weights)>scale/2,np.sign(weights),0).astype(np.int8)
        err=np.mean((baseline-calibration@(signed*scale))**2)
        if err<best: best,alpha,codes=err,scale,(signed+1).astype(np.uint8).ravel()
    padded=np.pad(codes,(0,(-codes.size)%4))
    return np.bitwise_or.reduce(padded.reshape(-1,4)<<np.array([0,2,4,6],dtype=np.uint8),axis=1),alpha,weights.shape

def unpack(buf,alpha,shape):
    code=((buf[:,None]>>np.array([0,2,4,6]))&3).ravel()[:np.prod(shape)]
    if len(code)!=np.prod(shape) or np.any(code==3): raise ValueError("bad ternary payload")
    return (code.astype(float)-1).reshape(shape)*alpha

def correction(weights,restored,rank):
    u,s,v=np.linalg.svd(weights-restored,full_matrices=False)
    return u[:,:rank]*s[:rank],v[:rank]

def test():
    rng=np.random.default_rng(27)
    rand=rng.standard_normal
    print("NumPy",np.__version__)
    for d in (4,17,32):
        x,a,b=rand((7,d)),rand((d,4*d)),rand((4*d,d))
        np.testing.assert_allclose(tiled_ffn(x,a,b),gelu(x@a)@b,atol=1e-11)
    for n in (1,64,255,256,257,321,515):
        q,k,v=rand((3,n,8))
        i,j=np.indices((n,n))
        mask=(j<=i)&((i-j<256)|(j%64==0))
        ref=softmax(np.where(mask,q@k.T/np.sqrt(8),-np.inf))@v
        np.testing.assert_allclose(sparse(q,k,v),ref,atol=1e-12)
    print("PASS phase 2, 3 FFN shapes and 7 masked attention shapes")
    for length in range(9):
        for fail in range(length+1):
            logits=rand((length+1,10))
            correct=np.argmax(logits,axis=-1)
            draft=correct[:-1].copy()
            if fail<length: draft[fail]=(draft[fail]+1)%10
            assert greedy_verify(draft,logits)==correct[:fail+1].tolist()
    print("PASS phase 3, 45 greedy prefix, rejection and bonus cases")
    for w in (np.zeros((5,3)),rand((7,5)),rand((32,32))):
        x=rand((20,w.shape[0]))
        result=quantize(w,x)
        assert len(result[0])==(w.size+3)//4
        restored=unpack(*result)
        assert np.unique(restored).size<=3
        assert np.isfinite(restored).all()
        l,r=correction(w,restored,2)
        assert np.linalg.norm(w-restored-l@r)<=np.linalg.norm(w-restored)+1e-12
    assert np.array_equal(unpack(np.array([36],dtype=np.uint8),1,(3,)),[-1,0,1])
    try: unpack(np.array([3],dtype=np.uint8),1,(1,))
    except ValueError: pass
    else: raise AssertionError("forbidden code accepted")
    print("PASS phase 4, 3 calibrated shapes, tail padding, signed mapping and corrupt code rejection")
if __name__=="__main__":test()
