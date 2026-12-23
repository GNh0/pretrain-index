---
id: qk-clip-muonclip
name: QK-Clip / MuonClip (Post-Step Attention Logit Weight Rescaling)
category: optimizers
modalities:
  - text
  - multimodal
era: 2025
summary: "Monitors the per-head maximum attention logit S_max during training and rescales that head's Q and K weight matrices post-optimizer-step whenever S_max exceeds a threshold tau, solving Muon's trillion-scale attention logit explosion with zero inference overhead."
optimizes:
  - stability
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - MuonClip
  - QK-Clip
  - Kimi K2 MuonClip
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - logit-explosion
  - loss-spike
edges:
  requires:
    - muon-optimizer
  synergizes_with:
    - multi-head-latent-attention
    - grouped-query-attention
  conflicts_with: []
  evolved_from:
    - muon-optimizer
observations:
  - source_label: "Kimi K2: Open Agentic Intelligence (Moonshot AI)"
    date: "2025-07"
    scale:
      params_total: "1T MoE (32B active)"
      tokens: "15.5T"
      precision: "bf16"
    outcome: positive
    metric: "loss_spikes_and_max_logit"
    delta: "Zero training loss spikes across 15.5T tokens with tau=100; clamped ~12.7% of heads early and self-deactivated naturally past ~70k steps"
    notes: "Small-scale ablation (3B total / 0.5B active MoE) at aggressive tau=30 confirmed negligible impact on convergence or downstream benchmarks."
    source_url: "https://arxiv.org/abs/2507.20534"
    locator: "Section 2.1, Figure 2-3, Appendix D"
sources:
  - title: "Kimi K2: Open Agentic Intelligence"
    url: "https://arxiv.org/abs/2507.20534"
    kind: report
---

## Mechanism

Scaling `muon-optimizer` to `1T` parameters revealed a severe failure mode: dense orthogonalized updates rapidly drive max pre-softmax attention logits `S_max = max_{i,j} (q_i · k_j / sqrt(d))` above `1,000`, causing catastrophic divergence. Unlike `qk-norm` (which modifies the forward architecture and inference graph) or `logit-softcapping` (which alters FlashAttention kernels), **QK-Clip** is a pure **optimizer-time weight-rescaling intervention**:

1. During forward/attention, track the per-head maximum attention score `S_max^h` across the micro-batch (reduced via `all_reduce(MAX)` across DP ranks).
2. After the Muon update step, for every head `h` where `S_max^h > tau`, compute `eta_h = tau / S_max^h < 1` and directly rescale that head's query/key projection rows:
   - Standard MHA/GQA: `W_q^h <- eta_h^alpha * W_q^h`, `W_k^h <- eta_h^(1 - alpha) * W_k^h` (typically `alpha = 0.5`).
   - **MLA special case (critical detail from Kimi K2!):** Because MLA shares a single decoupled RoPE key `k_R` across all heads, rescaling `W_KR` would perturb *every* head. Therefore, for MLA's shared RoPE path, apply the full factor `eta_h` (`alpha = 1.0`) to `W_qR^h` only and leave shared `W_KR` untouched, while splitting `sqrt(eta_h)` evenly between `W_qC^h` and `W_uK^h`!

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def apply_qk_clip_gqa(
    w_q_heads: torch.Tensor,
    w_k_heads: torch.Tensor,
    s_max_per_head: torch.Tensor,
    tau: float = 100.0,
    alpha: float = 1.0,
):
    # w_q_heads: [n_q, head_dim, d_model], w_k_heads: [n_kv, head_dim, d_model]
    # s_max_per_head: [n_q] (already all-reduced MAX across DP/CP ranks)
    gamma = (tau / s_max_per_head.clamp(min=tau)).clamp(max=1.0)  # 1.0 when s_max <= tau
    mask = gamma < 1.0
    if not mask.any():
        return
    if alpha >= 1.0:
        # Default for shared/MLA keys: apply full gamma to Q heads only, leaving K untouched
        w_q_heads[mask] = w_q_heads[mask] * gamma[mask].view(-1, 1, 1)
    else:
        # Split rescaling between Q and grouped K heads (e.g. alpha=0.5 in MHA / per-group GQA)
        n_q, n_kv = w_q_heads.size(0), w_k_heads.size(0)
        group_size = n_q // n_kv
        gamma_k = gamma.view(n_kv, group_size).min(dim=1).values
        gamma_k_expanded = gamma_k.repeat_interleave(group_size)
        k_scale = gamma_k_expanded.pow(1.0 - alpha)
        q_scale = (gamma / k_scale).clamp(max=1.0)
        w_q_heads[mask] = w_q_heads[mask] * q_scale[mask].view(-1, 1, 1)
        k_mask = gamma_k < 1.0
        w_k_heads[k_mask] = w_k_heads[k_mask] * gamma_k[k_mask].pow(1.0 - alpha).view(-1, 1, 1)
```

## Hyperparameter Knobs & Safe Defaults

- **`tau`**: `100.0` for `100B–1T` production runs (Kimi K2 default); `30.0–50.0` is safe in small-scale ablations without measurable quality loss.
- **Self-deactivation:** Expect QK-Clip to fire heavily during the first `5–15%` of training (early logit overshoot) and naturally drop to `0%` clipped heads later as weight decay settles the representation norms.

## 100-Step Smoke Test

- Log `max(S_max)` and `fraction_heads_clipped` per step. Confirm `max(S_max)` stays bounded near or below `~1.2 * tau`, and verify that `S_max` is reduced across **all DP/CP ranks** before rescaling so model weights never diverge across data-parallel replicas!

## Tradeoffs, Failure Modes & Scale Behavior

- Requires exposing per-head `max(Q K^T / sqrt(d))` out of the FlashAttention kernel (small epilogue/auxiliary stat, zero change to inference weights or serving engines).
- If you are already using `qk-norm` on every attention head, QK-Clip is usually unnecessary; QK-Clip shines specifically when preserving an **un-normalized MLA or GQA inference graph** (e.g., matching existing DeepSeek-V3/MLA serving kernels without adding QK-Norm layers).
