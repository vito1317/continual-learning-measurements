import torch, time
torch.manual_seed(0)

def half_logdet(M, jit):
    M = 0.5*(M+M.T)
    M = M + jit*torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
    return torch.linalg.cholesky(M).diagonal().log().sum()

def rec_loss(u, v, s2=1e-2, r=64, gen=None, eps=1e-8):
    """u=frozen ref feats [B,d], v=current feats [B,d]. r = sketch dim (<= B/2)."""
    B, d = u.shape
    u = (u - u.mean(0,keepdim=True)).double()
    v = (v - v.mean(0,keepdim=True)).double()
    if r < d:                                              # random sketch, resampled each step
        P = torch.randn(d, r, generator=gen, dtype=torch.float64)/ (d**0.5)
        u = u@P; v = v@P
    u = u / (u.pow(2).sum(1).mean()/u.shape[1] + eps).sqrt()   # power-normalise -> scale invariant
    v = v / (v.pow(2).sum(1).mean()/v.shape[1] + eps).sqrt()
    k  = u.shape[1]; Id = torch.eye(k, dtype=torch.float64)
    Suu, Svv, Suv = u.T@u/B, v.T@v/B, u.T@v/B
    A  = torch.linalg.solve(Svv + s2*Id, Suv.T)            # decoder v -> u
    S  = Suu - Suv@A
    ret = half_logdet(S, s2*1e-4)                          # 0.5 logdet resid(u|v)  -> MINIMISE
    Bm = torch.linalg.solve(Suu + s2*Id, Suv)
    nov = half_logdet(Svv - Suv.T@Bm + s2*Id, 0.0) - 0.5*k*torch.log(torch.tensor(s2,dtype=torch.float64))
    return ret, nov, A

print("=== stability / speed (CPU float64, sketch r=64) ===")
for d,B in [(64,128),(128,128),(512,128),(512,64),(2048,128)]:
    u=torch.randn(B,d); v=(u@(torch.randn(d,d)/d**.5)).requires_grad_(True)
    t0=time.time()
    for _ in range(20):
        r_,n_,A=rec_loss(u,v,r=min(64,d,B//2)); (r_-0.1*n_).backward(retain_graph=True)
    dt=(time.time()-t0)/20
    print(f"d={d:5d} B={B:4d} ret={r_.item():8.3f} nov={n_.item():7.3f} "
          f"finite={torch.isfinite(v.grad).all().item()} {1000*dt:6.2f} ms/step")

print("\n=== invariances (must be ~0) and sensitivity ===")
d,B=32,2048; u=torch.randn(B,d); g=torch.Generator().manual_seed(7)
base,_,_=rec_loss(u,u,r=32,gen=torch.Generator().manual_seed(7))
for name,V in [("rotation",u@torch.linalg.qr(torch.randn(d,d))[0]),("scale x7",7*u),("scale /50",u/50)]:
    x,_,_=rec_loss(u,V,r=32,gen=torch.Generator().manual_seed(7))
    print(f"  {name:10s} dnats = {(base-x).item():+.5f}")
M=torch.eye(d); M[0,0]=0.0
x,_,_=rec_loss(u,u@M,r=32,gen=torch.Generator().manual_seed(7))
print(f"  {'kill 1 dir':10s} dnats = {(base-x).item():+.5f}  <- real information loss")

print("\n=== does the gradient REPAIR a collapsing direction? ===")
d,B=32,1024; u=torch.randn(B,d); M=torch.eye(d); M[0,0]=0.02
z=(u@M).clone().requires_grad_(True); opt=torch.optim.Adam([z],lr=0.02)
r0,_,_=rec_loss(u,z,r=32); 
for _ in range(400):
    opt.zero_grad(); rr,_,_=rec_loss(u,z,r=32); rr.backward(); opt.step()
r1,_,_=rec_loss(u,z,r=32)
print(f"  0.5*logdet resid: {r0.item():.3f} -> {r1.item():.3f}  (lower = more retained)")
