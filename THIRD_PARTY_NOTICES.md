# Third-Party Notices

## Diffusion-MH Baseline

Files:

- `src/diffusion.py`
- `src/algorithms/diffusion_mh_sampler.py`

These files contain an adapted implementation of the diffusion-model proposal
baseline used for comparison with VAE-MH. The implementation was adapted from:

- Upstream repository: https://github.com/NickHunt-Smith/MCMC-diffusion
- Paper: Hunt-Smith, N. T., Melnitchouk, W., Ringer, F., Sato, N.,
  Thomas, A. W., and White, M. J. (2024). "Accelerating Markov Chain Monte
  Carlo sampling with diffusion models." Computer Physics Communications,
  296, 109059. https://doi.org/10.1016/j.cpc.2023.109059
- arXiv: https://arxiv.org/abs/2309.01454

The upstream GitHub repository did not show an explicit code license file when
this notice was prepared. Keep this notice with any redistribution of the
adapted baseline. If a fully licensed public release is required, confirm the
upstream redistribution terms, obtain permission, or replace these files with a
clean-room implementation from the paper.

The Diffusion-MH baseline is not the proposed method in this repository. It is
included to reproduce the numerical comparisons reported in the paper.
