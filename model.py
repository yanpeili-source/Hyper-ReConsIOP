"""
Hyper-ReConsIOP network (inference definition).

Rrs (log10, 400-700 nm, 1 nm) -> VAE encoder -> latent vector z -> top-k gating over 4 experts.
Each expert has six decoder heads: a_phy, a_NAP, a_CDOM, b_bp (spectra), Chl-a and TSS (scalars).
The four IOPs are passed to the Gordon model to reconstruct Rrs. All outputs are in log10 units.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SPECTRAL = ["aphy", "anap", "acdom", "bbp"]
DROPOUT = 0.2
SMOOTH_KERNEL, SMOOTH_SIGMA = 11, 1.5


class SparseDispatcher(object):
    """Send each sample to its selected experts and combine the weighted expert outputs."""

    def __init__(self, num_experts, gates):
        self._gates = gates
        self._num_experts = num_experts
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        _, self._expert_index = sorted_experts.split(1, dim=1)
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        self._part_sizes = (gates > 0).sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out):
        stitched = torch.cat(expert_out, 0).mul(self._nonzero_gates)
        zeros = torch.zeros(self._gates.size(0), expert_out[-1].size(1), device=stitched.device)
        return zeros.index_add(0, self._batch_index, stitched.float())


class GordonReconstruction(nn.Module):
    """Rrs = g0 * u + g1 * u^2, u = bb / (a + bb), with learnable spectral g0 and g1."""

    def __init__(self, output_size):
        super().__init__()
        self.g0 = nn.Parameter(torch.ones(output_size) * 0.0949)
        self.g1 = nn.Parameter(torch.ones(output_size) * 0.0794)

    def forward(self, aphy_log, anap_log, acdom_log, bbp_log, awater, bbwater):
        aphy, anap, acdom, bbp = (10 ** x.clamp(-7, 4) for x in (aphy_log, anap_log, acdom_log, bbp_log))
        a_total = aphy + anap + acdom + awater
        bb_total = bbp + bbwater
        u = bb_total / (a_total + bb_total).clamp(min=1e-8)
        rrs = self.g0.unsqueeze(0) * u + self.g1.unsqueeze(0) * u ** 2
        return torch.log10(rrs.clamp(min=1e-10))


def _spectral_head(latent_dim, out_dim):
    return nn.Sequential(
        nn.Linear(latent_dim, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2), nn.Dropout(DROPOUT),
        nn.Linear(512, 1024), nn.LayerNorm(1024), nn.LeakyReLU(0.2), nn.Dropout(DROPOUT),
        nn.Linear(1024, out_dim))


def _scalar_head(latent_dim):
    return nn.Sequential(
        nn.Linear(latent_dim, 256), nn.LayerNorm(256), nn.LeakyReLU(0.2), nn.Dropout(DROPOUT),
        nn.Linear(256, 128), nn.LayerNorm(128), nn.LeakyReLU(0.2), nn.Dropout(DROPOUT),
        nn.Linear(128, 1))


class ExpertDecoder(nn.Module):
    """One expert: four spectral decoder heads and two scalar decoder heads."""

    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.decoders = nn.ModuleDict({k: _spectral_head(latent_dim, output_dim) for k in SPECTRAL})
        self.decoder_chl = _scalar_head(latent_dim)
        self.decoder_tss = _scalar_head(latent_dim)

    def forward(self, z):
        spectra = tuple(self.decoders[k](z) for k in SPECTRAL)
        return spectra + (self.decoder_chl(z), self.decoder_tss(z))


class HyperReConsIOP(nn.Module):

    def __init__(self, wavelengths, num_experts=4, k=2, latent_dim=512):
        super().__init__()
        n_wl = len(wavelengths)
        self.num_experts = num_experts
        self.k = k

        self.register_buffer("wavelengths", torch.as_tensor(wavelengths, dtype=torch.float32))
        self.register_buffer("rrs_median", torch.zeros(n_wl))   # input normalization, stored in the checkpoint
        self.register_buffer("rrs_iqr", torch.ones(n_wl))

        self.encoder = nn.Sequential(
            nn.Linear(n_wl, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2), nn.Dropout(0.1),
            nn.Linear(512, 1024), nn.LayerNorm(1024), nn.LeakyReLU(0.2), nn.Dropout(0.1))
        self.fc_mu = nn.Linear(1024, latent_dim)
        self.fc_logvar = nn.Linear(1024, latent_dim)

        self.experts = nn.ModuleList([ExpertDecoder(latent_dim, n_wl) for _ in range(num_experts)])
        self.gordon_reconstruction = GordonReconstruction(n_wl)
        self.w_gate = nn.Parameter(torch.zeros(latent_dim, num_experts))
        self.w_noise = nn.Parameter(torch.zeros(latent_dim, num_experts))   # used in training only

        x = torch.arange(SMOOTH_KERNEL) - SMOOTH_KERNEL // 2
        kernel = torch.exp(-x.float() ** 2 / (2 * SMOOTH_SIGMA ** 2))
        self.register_buffer("post_smooth_kernel", (kernel / kernel.sum()).view(1, 1, -1))

    def _smooth(self, x):
        pad = SMOOTH_KERNEL // 2
        x = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        return F.conv1d(x, self.post_smooth_kernel).squeeze(1)

    def _gates(self, z):
        logits = z @ self.w_gate
        top_logits, top_indices = logits.topk(self.k, dim=1)
        return torch.zeros_like(logits).scatter(1, top_indices, torch.softmax(top_logits, dim=1))

    def forward(self, rrs_log, awater, bbwater):
        h = self.encoder((rrs_log - self.rrs_median) / self.rrs_iqr)
        mu, log_var = self.fc_mu(h), self.fc_logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)   # z is also sampled at inference

        dispatcher = SparseDispatcher(self.num_experts, self._gates(z))
        expert_out = [expert(z_e) for expert, z_e in zip(self.experts, dispatcher.dispatch(z))]
        combined = [dispatcher.combine([o[j] for o in expert_out]) for j in range(6)]

        aphy, anap, acdom, bbp = (self._smooth(c) for c in combined[:4])
        chl, tss = (c.squeeze(1) for c in combined[4:])
        rrs_recon = self.gordon_reconstruction(aphy, anap, acdom, bbp, awater, bbwater)
        return {"aphy": aphy, "anap": anap, "acdom": acdom, "bbp": bbp,
                "chl": chl, "tss": tss, "rrs": rrs_recon}
