import torch
import torch.nn as nn
import torch.nn.functional as F

class DisLoss(nn.Module):
    """ Compute dispersion loss. Modified from TSDar code.

    Parameters
    ----------
    feat_dim : int
        The dimension of the euclidean space where the latent hypersphere is embedded.
        The dimension of latent hypersphere is (feat_dim-1).

    n_states : int
        Number of metastable states to be specified. 

    device : torch.device
        The device on which the torch modules are executed.

    proto_update_factor : float, default = 0.5
        The state center update factor.

    scaling_temperature : float, default = 0.1
        The scaling hyperparameter to compute dispersion loss. 
    """

    def __init__(self, feat_dim, n_states, device, beta, proto_update_factor=0.5, scaling_temperature=0.1):
        super(DisLoss, self).__init__()

        self._score = None
        self._score_list = []

        self.register_buffer("prototypes", torch.zeros(n_states, feat_dim))
        self.n_states = n_states
        self.device = device
        self.beta = beta
        self.proto_update_factor = proto_update_factor
        self.scaling_temperature = scaling_temperature

    def forward(self, features, labels):
        """
        Compute the dispersion loss, with a vectorized prototype update.
        """
        labels = labels.view(-1)
        batch_size = labels.size(0)
        one_hot = torch.zeros(batch_size, self.n_states, device=self.device)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        prototypes_sum = one_hot.t() @ features
        counts = one_hot.sum(dim=0)
        count_mask = counts > 0
        counts_for_div = torch.where(count_mask, counts, torch.ones_like(counts))
        mean_feats = prototypes_sum / counts_for_div.unsqueeze(1)
        if self.training:
            prototypes = self.prototypes.to(device=self.device)
            updated = torch.where(
                count_mask.unsqueeze(1),
                self.proto_update_factor * prototypes + (1 - self.proto_update_factor) * mean_feats,
                prototypes
            )
            prototypes[count_mask] = F.normalize(updated[count_mask], dim=1)
            self.prototypes = prototypes.detach()
        else:
            prototypes = F.normalize(mean_feats,dim=1)
        
        logits = torch.div(torch.matmul(prototypes, prototypes.T), self.scaling_temperature)
        proxy_labels = torch.arange(0, self.n_states).to(device=self.device).view(-1, 1)
        mask = (1 - torch.eq(proxy_labels, proxy_labels.T).float()).to(self.device)
        mean_prob_neg = torch.log((mask * torch.exp(logits)).sum(1) / mask.sum(1))
        mean_prob_neg = mean_prob_neg[~torch.isnan(mean_prob_neg)]
        loss = mean_prob_neg.mean()
        #self._score = loss*self.beta

        return {
            'score':self.beta*loss if not torch.isnan(loss) else 0,
            'prototype':prototypes
        }
    
    def save(self):
        """ Save the dispsersion loss to the list."""

        with torch.no_grad():
            self._score_list.append(self._score)
        return self

    def clear(self):
        """ Clear the list of recorded dispersion losses."""

        self._score_list = []
        return self

    def output_mean_score(self):
        """ Output the average of recorded dispersion losses within the list.

        Returns
        -------
        mean_score : torch.Tensor
            The averaged dispersion loss
        """

        mean_score = torch.mean(torch.stack(self._score_list))
        return mean_score



from torch.linalg import eigh
class VAMPloss(nn.Module):
    """
    VAMP loss for time-lagged covariance matrix.
    """
    def __init__(self, eps=1e-6, remove_mean=True):
        super(VAMPloss, self).__init__()
        self.eps = eps
        self.remove_mean = remove_mean
        self.device = None

    def cov_matrix(self, d0, d1):
        if self.remove_mean:
            d0 = d0-d0.mean(0)
            d1 = d1-d1.mean(0)
        c01 = torch.matmul(d0.T,d1)/len(d0)
        c10 = torch.matmul(d1.T,d0)/len(d0)
        c00 = torch.matmul(d0.T,d0)/len(d0)
        c11 = torch.matmul(d1.T,d1)/len(d0)

        return c00,c01,c11

    def half_inv(self, c):
        c += torch.eye(c.shape[-1],device=self.device)*self.eps
        c = c.double()
        L,Q = eigh(c)
        L = 1/torch.sqrt(L)
        c_prime = torch.matmul(Q,torch.diag(L)@torch.inverse(Q))
        return c_prime.float()

    def forward(self, d0, d1):
        self.device = (torch.device('cuda')
                  if d0.is_cuda
                  else torch.device('cpu'))
        c00,c01,c11 = self.cov_matrix(d0,d1)
        c00_inv_half = self.half_inv(c00)
        c11_inv_half = self.half_inv(c11)
        C_tilt = torch.matmul(c00_inv_half,c01@c11_inv_half)
        score = -torch.sum(C_tilt*C_tilt)-1
  
        return {
            'score':score,
            'mu_0':d0.mean(0),
            'mu_1':d1.mean(0),
            'C00':c00,
            'C01':c01,
            'C11':c11,
            'n':len(d0)
        }
    
def half_inv(c, device, eps=1e-6):
    c += torch.eye(c.shape[-1],device=device)*eps
    c = c.double()
    L,Q = eigh(c)
    L = 1/torch.sqrt(L)
    c_prime = torch.matmul(Q,torch.diag(L)@torch.inverse(Q))
    return c_prime.float()

def global_vamp(stats, biased=True, dtype=torch.float64, device=None):
    assert len(stats) > 0
    dev = device or stats[0]['mu_0'].device
    Dx = stats[0]['mu_0'].numel()
    Dy = stats[0]['mu_1'].numel()

    # Global mean
    N = sum(int(s['n']) for s in stats)
    mu_0 = sum(int(s['n']) * s['mu_0'].to(dev, dtype) for s in stats) / N
    mu_1 = sum(int(s['n']) * s['mu_1'].to(dev, dtype) for s in stats) / N

    # Reconstruct centered sums from normalized covs
    S_00 = torch.zeros((Dx, Dx), dtype=dtype, device=dev)
    S_11 = torch.zeros((Dy, Dy), dtype=dtype, device=dev)
    S_01 = torch.zeros((Dx, Dy), dtype=dtype, device=dev)

    for s in stats:
        n  = int(s['n'])
        m0 = s['mu_0'].to(dev, dtype); m1 = s['mu_1'].to(dev, dtype)
        C00 = s['C00'].to(dev, dtype); C11 = s['C11'].to(dev, dtype); C01 = s['C01'].to(dev, dtype)

        # de-normalize to centered sums
        w = n if biased else (n - 1)
        S_00_b = w * C00
        S_11_b = w * C11
        S_01_b = w * C01

        # between-batch correction
        d0 = (m0 - mu_0).unsqueeze(1)   # [Dx,1]
        d1 = (m1 - mu_1).unsqueeze(1)   # [Dy,1]
        S_00 += S_00_b + n * (d0 @ d0.T)
        S_11 += S_11_b + n * (d1 @ d1.T)
        S_01 += S_01_b + n * (d0 @ d1.T)

    denom = N if biased else (N - 1)
    C00 = S_00 / denom
    C11 = S_11 / denom
    C01 = S_01 / denom

    C00_inv_half = half_inv(C00,device=dev) #float
    C11_inv_half = half_inv(C11,device=dev) #float
    C_tilt = torch.matmul(C00_inv_half,C01.float()@C11_inv_half)
    score = -torch.sum(C_tilt*C_tilt)-1
    return score