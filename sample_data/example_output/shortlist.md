<!-- Example output, generated from the six synthetic profiles in
     sample_data/candidates.sample.json. These are not real people. -->

# Shortlist: Senior ML Systems / Inference Engineer

6 profiles screened. 2 strong yes, 3 maybe, 1 skip.

## What was checked

**Must-haves**
- Production Rust or C++ experience for low-latency serving
- Hands-on LLM inference optimization: quantization, batching, KV cache, or GPU kernels
- Track record building or maintaining open-source tooling or production APIs

**Nice-to-haves**
- CUDA or Triton experience
- Located in or open to the San Francisco Bay Area (hybrid)

## Strong yes

### Sample Candidate A ([@example-kv-dev](https://github.com/example-kv-dev))

**10/10** | must-haves verified 3/3 | San Francisco, CA

Builds the memory and kernel layer of LLM serving stacks. The work spans allocator design in Rust, quantization kernels in CUDA, and throughput benchmarking, with a vLLM commit history behind it.

**Evidence**
- Production Rust or C++ experience for low-latency serving -- paged-kv is a Rust KV cache allocator built for inference servers; its README states it has been running in production at a mid-size inference provider since mid-2026. Rust is 61% of code volume across top repos.
- Hands-on LLM inference optimization: quantization, batching, KV cache, or GPU kernels -- Covers four of four: paged-kv (KV cache paging), int4-kernels (INT4 dequantization for Ampere/Hopper), serve-bench (continuous batching benchmarks), plus 47 commits to vllm-project/vllm.
- Track record building or maintaining open-source tooling or production APIs -- paged-kv at 2,140 stars with 180 forks, actively pushed (last push 2026-12-09), alongside 47 commits to vLLM and 8 to candle.
- CUDA or Triton experience -- int4-kernels is hand-written CUDA for Ampere and Hopper; Cuda is 25% of code volume.
- Located in or open to the San Francisco Bay Area (hybrid) -- Profile location reads San Francisco, CA. Self-reported and may be stale.

**Opening line:** Your paged-kv README makes the case for page-based KV allocation over per-sequence buffers better than most papers I have read, and the production note at the end is what caught my eye.

**Screening questions**
- Which parts of paged-kv did you own versus inherit at the inference provider running it?
- How did the INT4 kernel work get validated for accuracy loss, not just throughput?
- What took you from distributed storage into inference?

---

### example-quiet-expert ([@example-quiet-expert](https://github.com/example-quiet-expert))

**9/10** | must-haves verified 2/3, 1 partial | Berkeley, CA

A contributor rather than a publisher. No bio, no name, one undescribed repo, and 112 commits to llama.cpp. The signal here is entirely in the commit history of other people's projects.

**Evidence**
- Hands-on LLM inference optimization: quantization, batching, KV cache, or GPU kernels -- 112 commits to llama.cpp and 6 to NVIDIA/TensorRT-LLM. Both projects exist specifically to do inference optimization; 112 commits is not incidental involvement.
- Track record building or maintaining open-source tooling or production APIs -- 112 commits to llama.cpp represents sustained maintenance of major open-source tooling, despite only 6 public repos and 54 stars of their own.
- Located in or open to the San Francisco Bay Area (hybrid) -- Profile location reads Berkeley, CA. Self-reported and may be stale.

**Partial evidence (adjacent, not conclusive)**
- Production Rust or C++ experience for low-latency serving -- 112 commits to ggml-org/llama.cpp, a C/C++ inference engine, and C/C++ account for all code volume. Sustained work on a widely deployed engine, but no statement anywhere that they operated a serving system in production.
- CUDA or Triton experience -- 6 commits to TensorRT-LLM implies GPU work, but there is no CUDA code in their own repos and the commit count is small.

**Opening line:** You have put more commits into llama.cpp than most people put into their own repos, and your ggml-experiments repo suggests you were doing this before it was a job title.

**Screening questions**
- Which areas of llama.cpp have you worked in most, and what drew you to those?
- Have you worked on inference inside a company, or has this been independent?
- What took you to TensorRT-LLM after llama.cpp?

---

## Maybe

### Sample Candidate C ([@example-triton-researcher](https://github.com/example-triton-researcher))

**6/10** | must-haves verified 2/3 | Seattle, WA

Kernel-level inference research rather than production engineering. Strong on the optimization side, with the author's own README flagging the code as not production-hardened.

**Evidence**
- Hands-on LLM inference optimization: quantization, batching, KV cache, or GPU kernels -- sparse-attn-triton implements block-sparse attention kernels benchmarked against dense FlashAttention; quant-eval measures accuracy loss across quantization schemes. 4 commits to vLLM.
- Track record building or maintaining open-source tooling or production APIs -- sparse-attn-triton at 980 stars with 98 forks and quant-eval at 220 stars, both pushed within the last four months.
- CUDA or Triton experience -- sparse-attn-triton is written in Triton; Cuda is 17% of code volume.

**Not verifiable from GitHub (ask, don't assume)**
- Production Rust or C++ experience for low-latency serving -- No Rust at all, and C++ is only 4% of code volume. The sparse-attn-triton README states plainly that it is research code and not hardened for production. What would confirm it: any serving system they have shipped or operated.
- Located in or open to the San Francisco Bay Area (hybrid) -- Profile location reads Seattle, WA. Nothing indicates whether they would relocate. What would confirm it: ask directly.

**Opening line:** Your sparse-attn-triton benchmarks against dense FlashAttention are the clearest comparison I have found of where block sparsity actually pays off.

**Screening questions**
- Has any of the sparse attention work made it into a production serving path?
- Are you looking to move from research code into systems that carry live traffic?
- Would you consider relocating to the Bay Area, or do you need remote?

---

### Sample Candidate B ([@example-rust-infra](https://github.com/example-rust-infra))

**6/10** | must-haves verified 2/3 | Oakland, CA

A low-latency Rust services engineer with real production API work, and no visible exposure to inference or GPUs. The serving half of the role is well covered; the ML half is absent from the public record.

**Evidence**
- Production Rust or C++ experience for low-latency serving -- tower-ratelimit claims sub-microsecond overhead with a lock-free hot path and states it is used in production at two companies handling public API traffic; grpc-proxy does production API routing. Rust is 83% of code volume.
- Track record building or maintaining open-source tooling or production APIs -- tower-ratelimit at 740 stars and grpc-proxy at 265, both actively maintained, both described as serving production API traffic.
- Located in or open to the San Francisco Bay Area (hybrid) -- Profile location reads Oakland, CA. Self-reported and may be stale.

**Not verifiable from GitHub (ask, don't assume)**
- Hands-on LLM inference optimization: quantization, batching, KV cache, or GPU kernels -- Nothing in the profile touches inference, GPUs, or model serving. What would confirm it: ask whether any of the low-latency work has been applied to model serving.
- CUDA or Triton experience -- No GPU code of any kind in the public profile.

**Opening line:** The sharded token bucket with no locks on the hot path in tower-ratelimit is the kind of thing that matters a lot in an inference server, which is why I am writing.

**Screening questions**
- Have you worked on GPU-backed or model-serving systems anywhere, public or not?
- How interested are you in moving from general API infrastructure into inference?
- What is the highest request rate tower-ratelimit has handled in production?

---

### Sample Candidate D ([@example-cpp-games](https://github.com/example-cpp-games))

**5/10** | must-haves verified 1/3, 1 partial | Austin, TX

A game engine performance programmer. Deep C++ and GPU fluency under a hard latency budget, applied to rendering rather than to model serving.

**Evidence**
- Track record building or maintaining open-source tooling or production APIs -- frame-profiler at 1,420 stars with 140 forks, pushed 2026-12-05, plus vulkan-sandbox at 380 stars.

**Partial evidence (adjacent, not conclusive)**
- Production Rust or C++ experience for low-latency serving -- frame-profiler is production C++ with sub-millisecond instrumentation and a lock-free per-thread ring buffer, shipped in two commercial titles. The latency discipline is real, but it is frame-budget work, not request serving.
- CUDA or Triton experience -- vulkan-sandbox covers GPU memory management, which is adjacent GPU systems work, but Vulkan is a graphics API and there is no CUDA or Triton code.

**Not verifiable from GitHub (ask, don't assume)**
- Hands-on LLM inference optimization: quantization, batching, KV cache, or GPU kernels -- No inference work. The GPU work is Vulkan rendering, not compute kernels. What would confirm it: ask whether they have done GPU compute outside graphics.
- Located in or open to the San Francisco Bay Area (hybrid) -- Profile location reads Austin, TX. Nothing indicates willingness to relocate.

**Opening line:** A profiler that costs only a few microseconds per frame is a harder constraint than most server work imposes, which is what made frame-profiler stand out to me.

**Screening questions**
- Have you done GPU compute work outside of graphics, such as CUDA or Vulkan compute shaders?
- Would a move from engine work into ML infrastructure interest you?
- Are you open to relocating to the Bay Area?

---

