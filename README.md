# LLM Inference Optimization

Optimizing LLM serving on resource-constrained GPUs through systematic benchmarking, performance modeling and inference-engine optimization.

**29.2 → 755.2 output tokens/s | 25.86× measured serving speedup | 1.283 s p99 TTFT**

## 1. Problem Statement

The original chatbot backend served Qwen2.5-1.5B-Instruct using Hugging Face `generate()`, processing one request at a time. This resulted in low GPU utilization, repeated prompt computation and limited throughput of 29.2 output tokens/s.

The objective of the LLM Inference Sprint 2026 was to maximize throughput on two NVIDIA Tesla T4 GPUs while maintaining p99 time to first token (TTFT) of at most 1.5 seconds and satisfying the competition's answer-quality constraint.

## 2. Approach and Solution

I used a measurement-driven optimization approach: establish a baseline, predict bottlenecks mathematically, evaluate optimizations incrementally, compare throughput and latency, and validate the selected configuration through repeated experiments.

The final solution combines:

- **vLLM:** continuous batching, paged KV-cache management and optimized execution.
- **Automatic prefix caching:** reuse KV entries for the shared 1,436-token system prompt.
- **Chunked prefill:** balance prompt processing and decoding using a 2,048-token scheduling budget.
- **AWQ quantization:** reduce model-weight memory traffic using the official 4-bit checkpoint with FP16 activations.
- **Data parallelism (DP2):** run an independent model replica on each GPU to distribute requests without tensor-parallel collectives.

### Final serving architecture

```text
Concurrent requests
        |
OpenAI-compatible vLLM endpoint
        |
Data-parallel request distribution
       / \
  Tesla T4 0             Tesla T4 1
  Qwen 1.5B AWQ          Qwen 1.5B AWQ
  Prefix cache           Prefix cache
  Continuous batching    Continuous batching
       \ /
  Streaming responses
```

## 3. Theoretical Performance Analysis

The hardware and model architecture guided the optimization decisions.

| Calculation | Formula | Estimate |
|---|---|---:|
| FP16 weight memory | 1.54B × 2 bytes | 3.08 GB |
| Ideal INT4 weight memory | 1.54B × 0.5 bytes | 0.77 GB |
| FP16 KV-cache bytes/token | 2 × 28 × 2 × 128 × 2 | 28 KiB |
| Estimated FP16 KV capacity | 9.63 GiB / 28 KiB | ~360,700 tokens |
| Batch-1 weight-only decode limit | 320 GB/s / 3.08 GB | 103.9 tok/s |
| Ideal prefill time | 2 × 1.54B × 1451 / 65 TFLOPS | 68.76 ms |
| Roofline ridge point | 65 TFLOPS / 320 GB/s | 203 FLOPs/byte |

These simplified estimates suggest that batch-1 decoding is predominantly memory-bandwidth-bound, whereas sufficiently large prefills can become compute-bound. Actual performance also depends on attention, runtime overhead, kernel efficiency and cache traffic. The INT4 estimate excludes higher-precision tensors and quantization metadata.

## 4. Experimental Results

The main optimization experiments used 300 requests at concurrency 32. The sequential baseline used 40 requests at concurrency 1.

| Configuration | Output tok/s | p99 TTFT (s) | DEV accuracy |
|---|---:|---:|---:|
| Hugging Face baseline | 29.2 | 0.461 | 48% |
| vLLM, prefix caching disabled | 110.9 | 15.781 | 48% |
| Prefix caching enabled | 374.3 | 2.149 | 48% |
| Chunked prefill, budget 2048 | 378.0 | 2.085 | 48% |
| AWQ INT4 | 410.5 | 2.208 | 52% |
| Speculative decoding | 247.3 | 3.262 | 54% |
| Tensor parallelism (TP2) | 681.8 | 1.447 | 48% |
| Data parallelism (DP2) | 745.1 | 1.294 | 52% |
| **Final submission benchmark** | **755.2** | **1.283** | Not measured in this run |

Measured serving speedup = 755.2 / 29.2 = **25.86×**.

Estimated competition score = 755.2 / 30 = **25.17**, conditional on passing the official accuracy guard.

The speedup represents a serving-system improvement, not an isolated kernel speedup, because baseline and optimized workloads differ in concurrency and request count.

## 5. Key Findings and Engineering Decisions

| Finding | Engineering decision |
|---|---|
| Prefix caching increased throughput by 237.5% and reduced p99 TTFT by 86.38%. HTTP metrics confirmed a 92.54% token-level cache-hit rate in a later diagnostic. | Keep prefix caching enabled to eliminate redundant prefill computation. |
| A 1024-token DP2 budget achieved 751.2 tok/s but failed the latency guard at 1.686 s. The 4096 budget averaged 724.65 tok/s. | Select 2048 tokens for the best observed throughput-latency balance. |
| AWQ improved single-GPU throughput by 8.60%, considerably less than its ideal 4× weight compression ratio. | Use quantization, but account for dequantization and other inference bottlenecks. |
| Speculative decoding reduced throughput by 39.76% at concurrency 32. | Disable speculation; its overhead outweighed its benefits on this workload. |
| DP2 outperformed TP2 by 9.28%, achieving 90.76% of ideal two-GPU throughput scaling. | Prefer independent replicas when the complete model fits on each GPU. |
| Throughput gains diminished between concurrency 16 and 32 while tail latency increased. | Identify C16–C32 as the practical operating knee; retain C32 for competition evaluation. |
| An initial AWQ experiment mistakenly measured a previous server occupying port 8000. | Exclude the invalid result and check server readiness and port availability. |

## 6. Validation, Profiling and Observability

Three independently initialized DP2 runs achieved 745.1, 753.0 and 714.7 tok/s, giving a mean of 737.6 tok/s and a sample coefficient of variation of 2.74%. All three passed the latency guard and local development accuracy threshold.

A warm-server concurrency sweep achieved up to 972.4 tok/s at concurrency 64, with p99 TTFT of 1.264 s. These measurements were kept separate from the official submission benchmark because cache and runtime conditions differed.

PyTorch profiling of ten baseline FP16 decode steps showed that matrix operations accounted for 80.87% of self CUDA time, with 1,198 kernel launches per step and 9.609 ms of CPU kernel-launch time per step. This highlighted the importance of batching, optimized kernels and reduced dispatch overhead.

A supplemental experiment measured p50 TPOT of 36.4 ms and p99 TPOT of 70.6 ms without modifying the supplied benchmark harness.

Inspection of vLLM's Prometheus-compatible `/metrics` endpoint confirmed a 92.54% prefix-cache hit rate, near-even output-token distribution across both replicas, 417,792 reported KV-cache tokens per replica and zero recorded preemptions.

## 7. Production Scaling Considerations

The project includes a theoretical design for serving a 70B model at 100× the measured traffic (75,520 output tok/s). The design considers FP8 weights, FP16 KV cache, H100-based tensor-parallel replicas, data-parallel scaling, prefix-aware routing, admission control, autoscaling, monitoring and cost per million output tokens.

The estimated replica memory requirement is 120.95 GB (70 GB weights + 42.95 GB KV cache + 8 GB runtime allowance). A pair of 80 GB H100 GPUs is proposed per replica. Fleet sizing and cost projections are hypothetical and require real target-model benchmarks before deployment.

An incident-response exercise also addresses a threefold p99 TTFT regression by investigating queueing, prefix-cache hits, KV pressure and preemptions, followed by rollback or remediation and controlled validation.

## 8. Final Configuration

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct-AWQ \
    --port 8000 \
    --dtype half \
    --enable-prefix-caching \
    --max-num-batched-tokens 2048 \
    --served-model-name Qwen/Qwen2.5-1.5B-Instruct \
    --data-parallel-size 2
```

## 9. Reproducing the Experiments

Open the project notebook in Kaggle, select GPU T4 ×2, connect the authorized competition dataset, install the pinned dependencies specified in the notebook and execute the cells in order. Review the generated benchmark tables, latency-throughput plots, profiler trace and observability results.

## 10. Limitations and Conclusion

Historical p99 TPOT measurements are unavailable because the original harness omitted this percentile. Observability snapshots do not establish peak queue length or KV-cache utilization. Full clean-environment execution and the final official DP2 score remain to be verified. Local development accuracy is not a substitute for hidden-test accuracy.

The project demonstrates how mathematical performance modeling, controlled experiments and operational evidence can guide inference engineering decisions. Combining continuous batching, prefix caching, AWQ and data parallelism increased measured serving throughput by **25.86×**, while the final benchmark satisfied the 1.5-second tail-latency requirement.
