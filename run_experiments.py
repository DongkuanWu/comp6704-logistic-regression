"""Reproducible full-batch L2 logistic regression benchmark (NumPy only)."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
import csv, json, time, platform, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data' if (ROOT/'data').is_dir() else ROOT

def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))

def fg(A, y, w, lam):
    z = A @ w
    f = np.mean(np.logaddexp(0., z) - y*z) + lam*(w@w)/2
    g = A.T @ (sigmoid(z)-y)/len(y) + lam*w
    return float(f), g

def solve(A, y, lam, method, L, tol=1e-6, cap=20000):
    w = np.zeros(A.shape[1]); v = w.copy(); t = 1.
    trace = []; start = time.perf_counter(); backtracks = 0
    for k in range(cap+1):
        f,g = fg(A,y,w,lam); gn = float(np.linalg.norm(g))
        trace.append([k, time.perf_counter()-start, f, gn])
        if gn <= tol or k == cap: break
        if method == 'GD': new = w-g/L
        elif method == 'NAG':
            _,gv = fg(A,y,v,lam); new = v-gv/L
            tn = (1+np.sqrt(1+4*t*t))/2
            v = new+(t-1)/tn*(new-w); t=tn
        else:
            p = sigmoid(A@w)
            H = A.T @ ((p*(1-p))[:,None]*A)/len(y)+lam*np.eye(len(w))
            direction = np.linalg.solve(H,-g); step=1.
            while fg(A,y,w+step*direction,lam)[0] > f+1e-4*step*(g@direction):
                step *= .5; backtracks += 1
                if step < 1e-12: raise RuntimeError('Armijo failed')
            new = w+step*direction
        w=new
    return w,trace,backtracks

def split_scale(X,y,seed):
    rng=np.random.default_rng(seed); train=[]; test=[]
    for c in [0,1]:
        ids=rng.permutation(np.flatnonzero(y==c)); cut=int(.8*len(ids))
        train.extend(ids[:cut]); test.extend(ids[cut:])
    train=np.array(train); test=np.array(test)
    mean=X[train].mean(0); std=X[train].std(0); std[std==0]=1
    A=np.column_stack(((X[train]-mean)/std,np.ones(len(train))))
    B=np.column_stack(((X[test]-mean)/std,np.ones(len(test))))
    return A,y[train],B,y[test]

def synthetic(seed,rho,n=1000,d=30):
    rng=np.random.default_rng(seed); X=rng.normal(size=(n,d))
    for j in range(1,d): X[:,j]=rho*X[:,j-1]+np.sqrt(1-rho*rho)*X[:,j]
    beta=rng.normal(size=d)/np.sqrt(d)
    y=(rng.random(n)<sigmoid(X@beta)).astype(float)
    return X,y

def checks():
    rng=np.random.default_rng(9); A=rng.normal(size=(20,5)); y=(rng.random(20)>.5)*1.
    w=rng.normal(size=5); f,g=fg(A,y,w,.01); eps=1e-5
    num=np.array([(fg(A,y,w+eps*e,.01)[0]-fg(A,y,w-eps*e,.01)[0])/(2*eps) for e in np.eye(5)])
    assert np.max(np.abs(num-g))<1e-8
    p=sigmoid(A@w); H=A.T@((p*(1-p))[:,None]*A)/20+.01*np.eye(5)
    hn=np.column_stack([(fg(A,y,w+eps*e,.01)[1]-fg(A,y,w-eps*e,.01)[1])/(2*eps) for e in np.eye(5)])
    assert np.max(np.abs(hn-H))<1e-8
    assert np.isfinite(sigmoid(np.array([-1000.,1000.]))).all()
    return 'Finite-difference gradient/Hessian and extreme-logit checks passed.'

def main():
    check=checks(); raw=np.loadtxt(DATA/'wdbc.data',delimiter=',',dtype=str)
    Xreal=raw[:,2:].astype(float); yreal=(raw[:,1]=='M').astype(float)
    rows=[]; histories={}
    for dataset in ['Synthetic-r0','Synthetic-r095','WDBC']:
      for seed in [0,1,2]:
        X,y=(Xreal,yreal) if dataset=='WDBC' else synthetic(seed,0 if dataset=='Synthetic-r0' else .95)
        A,yt,B,ytest=split_scale(X,y,seed)
        for lam in [.0001,.01]:
          start=time.perf_counter(); L=np.linalg.eigvalsh(A.T@A/len(yt))[-1]/4+lam
          setup=time.perf_counter()-start
          solutions=[]
          for method in ['GD','NAG','Newton']:
            w,h,bt=solve(A,yt,lam,method,L); solutions.append(w)
            z=B@w
            row=dict(dataset=dataset,seed=seed,lam=lam,method=method,n_train=len(yt),n_test=len(ytest),d=A.shape[1],L=float(L),setup_seconds=setup,iterations=h[-1][0],seconds=h[-1][1],objective=h[-1][2],gradient_norm=h[-1][3],converged=h[-1][3]<=1e-6,accuracy=float(np.mean((z>=0)==ytest)),test_logloss=float(np.mean(np.logaddexp(0,z)-ytest*z)),backtracks=bt)
            rows.append(row); histories[f'{dataset}|{seed}|{lam}|{method}']=h
            if method in ['GD','Newton']: assert np.max(np.diff(np.array(h)[:,2]))<1e-12
          if all(r['converged'] for r in rows[-3:]):
            assert np.ptp([r['objective'] for r in rows[-3:]])<1e-7
          print(dataset,seed,lam,[(r['method'],r['iterations'],round(r['seconds'],3)) for r in rows[-3:]],flush=True)
    with open(ROOT/'results.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (ROOT/'traces.json').write_text(json.dumps(histories))
    (ROOT/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),machine=platform.machine(),checks=check,data_sha256=hashlib.sha256((DATA/'wdbc.data').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__': main()
