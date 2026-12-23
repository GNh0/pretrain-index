---
id: intellect-4
lab: prime-intellect
kind: model
title: INTELLECT-4 — Post-Training DeepSeek-V4-Flash-Base for Long Agent Sessions
year: 2026
last_verified: "2026-12-23"
summary: Prime Intellect adapted a 284B MoE through supervised fine-tuning and asynchronous RL. Its trainer replays expert routes and sampling probabilities from long tool-using sessions, and its native harness keeps Python state across context changes.
techniques:
  - compressed-hybrid-attention-csa-hca
  - hybrid-sparse-context-parallelism
  - flop-balanced-microbatch-packing
  - fused-distributed-load-balancing-moe-kernel
  - on-grid-fp8-stochastic-rounding
  - mxfp8-microscaling-pretraining
  - muon-optimizer
sources:
  - title: INTELLECT-4 Technical Report
    url: https://www.primeintellect.ai/papers/intellect-4.pdf
    kind: report
---

## Architecture & Training Run

Prime Intellect started with **DeepSeek-V4-Flash-Base**, a text MoE with **284B total parameters, 13B active per token and a 1M-token context window**. The two post-training stages used shorter packed sequences (Section 1, Figure 2 and Section 5).

| Stage | Work completed | Hardware and packing | Report location |
| --- | --- | --- | --- |
| Supervised fine-tuning (SFT) | 136B tokens over 3,600 steps | Blackwell GPUs, 72 packed sequences of 512k tokens per global batch | Sections 1 and 3.3, Table 5 |
| Asynchronous RL | More than 5M rollouts, 0.6T tokens, 1,130 steps in about 9.5 days | 456 B200s, 256k-token trainer packs | Sections 2.1.1–2.1.3 and 3.4 |

Appendix N, Table 12 classifies the attention as sparse MLA with DSA/CSA for inference cost estimation. Appendix D, Figure 15 details the actual reads. All layers have a 128-token window. The first two use that window alone. The remaining 41 alternate between compressed sparse attention (CSA), which selects up to 512 compressed entries, and heavily compressed attention (HCA), which reads all earlier entries in the document.

## Supervised Data & Precision

The **5,257,333 sequences** (about 5.26M) across 202 tasksets contain **74.0B tokens** before repeated passes. Of these, **35.5B** assistant tokens contribute to the loss and **38.5B** supply context only. Prime reshuffled after each pass without changing subset weights. The 136B figure counts tokens processed over the run. The 74B figure measures one pass through the formatted corpus and makes no claim about text deduplication (Sections 1 and 3.2.1, Table 2).

The denominator below is the **35.5B trainable tokens**. The examples illustrate each domain (Appendix J.1, Table 11).

| Domain | Share | Examples |
| --- | ---: | --- |
| Software engineering | 45.5% | Repository changes, terminal work, GPU kernels |
| Search | 27.8% | Research reports, web and document questions |
| Math | 10.1% | Competition problems and Lean proofs |
| Science | 4.9% | Research agents, swarms and science questions |
| Chat | 3.8% | Multilingual conversations, tutoring and writing |
| Professional | 3.4% | Legal, finance and data analysis |
| Enterprise | 2.1% | Workplace tools and workflows |
| Safety | 2.0% | Refusal behavior, reward hacking and prompt injection |
| Computer and browser use | 0.2% | Desktop and web navigation |
| Logic | 0.2% | Games, puzzles and rule discovery |

**Research swarms.** One source of SFT traces was a project on pre-training data. A director allocated compute across teams studying code reuse, PDF extraction and web filtering. A verifier checked claims against run logs. Agents shared a repository, messaging service and GPU queue. Training targeted each agent's own turns, with its peers' messages and experimental logs available as context (Section 3.2.1 and Appendix J.2, Figure 21).

**Optimization.** Muon updated matrices including routers and routed experts. AdamW handled embeddings, the output head and vector parameters. Both used a peak learning rate of $2\times10^{-5}$ after 100 warmup steps, followed by cosine decay (Section 3.3, Table 5).

**Precision.** Most released weights already lay on the FP8 grid. Prime kept FP32 masters and used stochastic rounding with a shared seed across ranks for MXFP8 forward weights. This let small updates affect the forward pass in expectation. Backward ran in BF16. The LM head, routers, attention compressors, indexer and sparse attention output projection stayed in BF16. A simulated nearest cast at step 3,600 retained nearly the full update, and Prime disabled stochastic rounding for RL to limit mismatch variance (Sections 2.1.3 and 3.3, Appendix K.2, Figure 23c).

## Asynchronous RL & Trainer Layout

**264 B200s served inference** across 13 prefill and 20 decode nodes. **192 B200s trained** across 24 nodes. Sessions returned to the same engine pair, allowing prefill to retrieve cached state from decode. The trainer used FSDP2 within replicas and deferred cross-replica gradient reduction until the final micro-batch (Sections 2.1.1–2.1.3, Figures 5–6).

- **Within a node**, eight GPUs shared both context and expert parallelism over NVLink. Contiguous shards exchanged boundary rows and gathered compressed entries. Mirrored rank pairs divided CSA indexer work. Mega MoE reassigned excess expert routes to local helpers while streaming weights. The RL MoE kernel used MXFP8 in both directions (Section 2.1.3, Appendices D and F).
- **Across data ranks**, the trainer packed whole rollouts and equalized micro-batch counts while balancing estimated FLOPs. A rank processing one long document can spend more time scoring compressed history than a rank with the same number of tokens in short documents (Appendix E).
- **At admission**, the controller tracked decode throughput and queued requests per active rollout. It slowed growth near a 10% queued share, reduced concurrency above 15% and stopped expanding when completed rollouts outpaced training. The orchestrator dropped whole rollouts dispatched more than 64 policy steps earlier (Sections 2.1.1–2.1.2 and Appendix C.2).

### Replaying the Sampling Policy

**Rollout Routing Replay (R3)** stored each token's expert choices in a table indexed by KV cache slot. Prefix hits reused those choices. The trainer replayed the gathered routes, which Prime credits with a 60% reduction in trainer–inference mismatch KL (Sections 2.1.2 and 3.4.1).

**IcePop with exact score centering** used the candidate IDs and probabilities captured at each draw with `top-p=0.99` and `top-k=512`. The trainer normalized over that same support. IcePop accepted importance ratios in $[0.2,5.0]$. Masking can leave a nonzero expected score, so the trainer subtracted its exact expectation over the recorded support with the centering weights detached. This correction still applies when the sampled token falls outside the band. Prime reports mismatch KL below 0.007 over more than 1,000 steps with the combined controls (Section 3.4.1 and Appendix M).

**Length penalty.** For valid rollouts in mixed-outcome groups, Prime subtracted a capped linear cost $\min(1,\lambda_e(n_{\mathrm{out}}+0.5n_{\mathrm{in}}))$ from task reward. Only new input tokens counted toward $n_{\mathrm{in}}$. Cached prefixes were free. A higher slope at low reasoning effort rewarded shorter solutions more strongly. Format or budget violations received a fixed reward of $-1$. The trainer subtracted the prompt group's mean reward and weighted prompt groups equally (Sections 3.4.1–3.4.2).

### Synthetic Science Tasks

Separate agents proposed and screened briefs, then a builder without benchmark access wrote task generators, graders and solutions. Intake required a reference score of 1 and an empty-answer score of 0. Reviewers tested the grader, and pilots checked ordinary solutions, exploits and leakage. Tasks solved in all four ordinary attempts stayed out of the RL pool. An isolated verifier recomputed results from withheld inputs. Audits could withdraw families that rewarded trivial submissions (Appendix L, Figure 24, pp. 51–52).

## Native Harness & Fixed-Weight Evaluation

Prime co-trained for **Prime Agent** with `nano-rlm`, its lightweight recursive language model harness, alongside other interfaces. The agent could compose calls in a persistent Python session and delegate to subagents. Context compaction preserved the kernel and running jobs. The supervisor indexed MCP metadata so the model could search on demand with TF-IDF via `rlm.tools.search` and load a typed asynchronous function with `rlm.tools.get` (Section 3.1.3, Figure 12 and Appendix G.2).

On the Harness Tax subset of Terminal-Bench, Prime held INTELLECT-4 weights fixed and changed the harness (Section 4.5, Figure 14).

| Harness | Pass rate | Mean cached cost per episode |
| --- | ---: | ---: |
| Prime Agent | 71.6% | \$0.067 |
| Claude Code | 66.7% | \$0.192 |
| Pi | 63.0% | \$0.054 |

Prime Agent had the highest pass rate and Pi the lowest cost. This comparison measures harness choice for the released policy. It cannot isolate the effect of co-training without a separately trained control.

## Disclosure Boundaries

This report documents Prime's **post-training** of a DeepSeek checkpoint. It does not establish the base model's full pre-training corpus, compute budget or training recipe. Table 5 identifies Blackwell hardware for SFT without specifying the fleet size. The 456 B200s belong to RL. The report identifies intra-node NVLink but leaves the production inter-node fabric unspecified. Appendix F's H200 InfiniBand measurements and B300 kernel results are separate layer benchmarks.
