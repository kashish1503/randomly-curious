import torch

u = torch.randn(512, 4)
v = torch.randn(4, 512)

M = u @ v

M += 0.01 * torch.randn(512, 512) 

R = torch.randn(512, 512)

U1, S1, Vh1 = torch.linalg.svd(M, full_matrices=False)

U2, S2, Vh2 = torch.linalg.svd(R, full_matrices=False)

print("S1: ", U1.shape, " ", S1.shape, " ", Vh1.shape)
print("S2: ", U2.shape, " ", S2.shape, " ", Vh2.shape)

def low_rank_approx(M, r):
    SM = M[:r, :r]
    u, s, vh = torch.linalg.svd(SM, full_matrices=False)
    print("u: ", u.shape, " s: ", s.shape, " vh: ", vh.shape)
    s = torch.diag(s)
    return u, s, vh

