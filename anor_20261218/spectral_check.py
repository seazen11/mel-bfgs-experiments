"""Check the region, sharp coefficient and joint error bound in an eigenbasis."""
from model import np
from math import sqrt

def coefficient(m,L,alpha):
    t = np.clip(1/alpha + 2*m*L/(m+L),m,L)
    return alpha*sqrt((m+L)*t-m*L)/(1+alpha*t)

def sharp_test():
    cases=0
    for L in [.05,.5,1.,10.,200.]:
        for k in [1.,2.,16.,1000.]:
            for a in [.001,.1,.5,1.,1.2,2.,4.,10.,100.]:
                m=L/k
                alpha=a/L
                lam=np.clip(1/alpha+2*m*L/(m+L),m,L)
                weight=(lam-m)/(L-m) if L>m else 1.
                q=np.sqrt([1-weight,weight])
                p=(1+alpha*lam)*q
                D=np.array([m,L])
                ell=p-(1+alpha*D)*q
                assert abs(ell@q)<1e-11
                observed=alpha*np.linalg.norm(D*q)/np.linalg.norm(p)
                target=coefficient(m,L,alpha)
                assert np.isclose(observed,target,atol=1e-12,rtol=1e-12)
                if a<=1:
                    assert np.isclose(target,a/(1+a),atol=1e-12,rtol=1e-12)
                cases+=1
    print("Sharp cases",cases,"large-parameter example",coefficient(1/16,1.,4.))

def random_test():
    rng=np.random.default_rng(767)
    n=8
    total=0
    over=0
    worst=0.
    for _ in range(100):
        K=1000
        L=10**rng.uniform(-3,3,size=(K,1))
        m=L/10**rng.uniform(0,5,size=(K,1))
        H=m*(L/m)**rng.random((K,n))
        H[:,[0,-1]]=np.column_stack((m,L))
        a=rng.uniform(.001,.5,size=(K,1))
        alpha=a/L
        theta=a/(1+a)
        q=rng.normal(size=(K,n))
        l=rng.normal(size=(K,n))
        # Put l on or inside the halfspace l^T q >= 0.
        l-=q*np.sum(q*l,axis=1,keepdims=True)/np.sum(q*q,axis=1,keepdims=True)
        l[K//2:]+=q[K//2:]*rng.random((K//2,1))
        l*=10**rng.uniform(-2,3,size=(K,1))
        p=l+(1+alpha*H)*q
        norm=lambda v: np.linalg.norm(v,axis=1,keepdims=True)
        for sigma in [0.,1.]: # affine in sigma
            ratio=(alpha*norm(H*q)+sigma*norm(l))/((theta+sigma)*norm(p))
            assert np.max(ratio)<=1+1e-12
            worst=max(worst,float(ratio.max()))
        over+=int(np.count_nonzero(norm(l)>norm(p)))
        total+=K
    print("Joint checks",total,"maximum normalized LHS",worst,"step alone exceeds E",over)

if __name__=="__main__":
    sharp_test()
    random_test()
