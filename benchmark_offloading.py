#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Benchmark script to compare vLLM inference with and without KV cache offloading,
and optionally collect PyTorch profiler traces showing offloading overhead.

Usage:
    # Basic comparison (no profiling):
    python benchmark_offloading.py

    # With PyTorch profiler traces:
    python benchmark_offloading.py --profile

    # Custom model / offload size:
    python benchmark_offloading.py --model meta-llama/Llama-3.1-8B-Instruct \
        --offload-size 2.0 --profile

    # Demo mode — guaranteed store + load visible in trace:
    python benchmark_offloading.py --demo --profile
    python benchmark_offloading.py --demo --profile \
        --model meta-llama/Llama-3.1-8B-Instruct --offload-size 2.0

The script runs two configurations back-to-back:
  1. Baseline  — no KV cache offloading
  2. Offloading — native CPU KV cache offloading enabled

To exercise the offloading path (GPU→CPU store + CPU→GPU load), the benchmark
generates prompts that share a long common prefix but each has a unique suffix.
It sends them in multiple rounds so that:
  - Round 1: KV blocks are computed and proactively stored GPU→CPU.
  - Round 2+: GPU cache pressure forces eviction of earlier blocks.
    New requests with the same prefix find hits in the CPU offloading buffer
    and trigger CPU→GPU loads.

When --profile is passed, it:
  - Sets VLLM_CUSTOM_SCOPES_FOR_PROFILING=1 so that record_function scopes
    (including OffloadingConnector::start_load_kv / start_store_kv) appear.
  - Writes Chrome-compatible JSON traces to ./offload_traces/<run_name>/

Traces can be viewed at chrome://tracing or https://ui.perfetto.dev
"""

import argparse
import gc
import os
import time

import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM with and without KV cache offloading"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="facebook/opt-125m",
        help="HuggingFace model name or path (default: facebook/opt-125m)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
        help="Maximum model context length (default: 2048)",
    )
    parser.add_argument(
        "--offload-size",
        type=float,
        default=1.0,
        help="KV offloading buffer size in GiB (default: 1.0)",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=8,
        help="Number of prompts to generate (default: 8)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max new tokens per prompt (default: 128)",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=512,
        help="Approximate prompt length in tokens (default: 512)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable PyTorch profiler and save traces",
    )
    parser.add_argument(
        "--trace-dir",
        type=str,
        default="./offload_traces",
        help="Directory to save profiler traces (default: ./offload_traces)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        help="Fraction of GPU memory for KV cache (default: 0.8)",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=1,
        help="Number of warmup iterations before measuring (default: 1)",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=3,
        help="Number of generation rounds. More rounds increase GPU cache "
             "pressure, forcing eviction and CPU→GPU reloads (default: 3)",
    )
    parser.add_argument(
        "--prefix-ratio",
        type=float,
        default=0.75,
        help="Fraction of prompt_len used as shared prefix (default: 0.75). "
             "The rest is a unique suffix per prompt.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a 3-phase demo that guarantees both GPU→CPU store and "
             "CPU→GPU load are visible in the trace. Only runs the "
             "offloading configuration (no baseline comparison).",
    )
    return parser.parse_args()


def build_prompts(
    num_prompts: int,
    prompt_len: int,
    prefix_ratio: float = 0.75,
) -> list[str]:
    """Build prompts with a shared prefix and unique suffixes.

    Each prompt shares the same long prefix (controlled by prefix_ratio)
    but has a unique suffix so that block hashes differ after the prefix.
    This creates a workload where:
      - The shared prefix blocks can be offloaded and later reloaded.
      - The unique suffixes prevent full GPU prefix-cache hits across
        prompts, forcing actual computation and cache churn.
    """
    prefix_base = (
        "Explain the history and significance of distributed computing "
        "systems in modern technology. Discuss the evolution from "
        "mainframes to cloud computing, including key milestones, "
        "architectural patterns, and the impact on software engineering "
        "practices. "
    )

    # Diverse topics for unique suffixes
    suffix_topics = [
        "Analyze the role of quantum computing in cryptography and security.",
        "Describe the impact of machine learning on healthcare diagnostics.",
        "Discuss how renewable energy technologies are reshaping economies.",
        "Explain the evolution of programming languages from Fortran to Rust.",
        "Compare microservices architecture with monolithic application design.",
        "Evaluate the environmental impact of large-scale data centers.",
        "Discuss the history of the internet from ARPANET to modern web.",
        "Analyze the ethical implications of artificial general intelligence.",
        "Describe advances in autonomous vehicle navigation and safety.",
        "Explain the principles of distributed consensus like Raft and Paxos.",
        "Discuss the future of space exploration and Mars colonization.",
        "Analyze the impact of social media on democratic processes.",
        "Describe the evolution of database systems from SQL to NewSQL.",
        "Explain containerization technologies like Docker and Kubernetes.",
        "Discuss the role of edge computing in Internet of Things systems.",
        "Analyze the challenges of real-time stream processing at scale.",
        "Describe the impact of 5G networks on mobile application design.",
        "Explain the principles of zero-trust security architecture.",
        "Discuss advancements in natural language processing and transformers.",
        "Analyze the economics of cloud computing versus on-premises hosting.",
    ]

    # Calculate word counts (~1.3 tokens/word)
    total_words = int(prompt_len / 1.3)
    prefix_words = int(total_words * prefix_ratio)
    suffix_words = total_words - prefix_words

    # Build shared prefix
    prefix_repeated = prefix_base * ((prefix_words // len(prefix_base.split())) + 1)
    prefix_text = " ".join(prefix_repeated.split()[:prefix_words])

    prompts = []
    for i in range(num_prompts):
        # Pick a unique suffix topic and repeat it to fill suffix length
        topic = suffix_topics[i % len(suffix_topics)]
        # Add the index to make each prompt truly unique even when
        # recycling topics
        suffix_seed = f"[Prompt {i}] {topic} "
        suffix_repeated = suffix_seed * ((suffix_words // len(suffix_seed.split())) + 1)
        suffix_text = " ".join(suffix_repeated.split()[:suffix_words])

        prompts.append(f"{prefix_text} {suffix_text}")

    return prompts


def build_eviction_prompts(
    num_prompts: int,
    prompt_len: int,
) -> list[str]:
    """Build prompts with fully unique content to evict cached blocks.

    Every prompt is constructed so that ALL of its KV cache blocks have
    unique content—no two prompts share any block via prefix caching.
    This is achieved by weaving the prompt index into every ~16 words
    (roughly one KV cache block worth of tokens), which forces distinct
    block hashes throughout.
    """
    total_words = int(prompt_len / 1.3)
    # Filler sentence fragments (varied enough to produce diverse tokens)
    fillers = [
        "the quick brown fox jumps over the lazy dog near",
        "a diligent researcher carefully examined the complex data",
        "modern distributed systems require fault tolerant designs and",
        "the ancient library contained scrolls written in forgotten",
        "renewable energy sources include solar wind geothermal and",
        "quantum entanglement challenges our classical understanding of",
        "the orchestra performed a symphony composed during the",
        "arctic explorers documented previously unknown species of",
    ]
    prompts = []
    for i in range(num_prompts):
        # Build text word-by-word, injecting unique marker every ~12 words
        # so that each 16-token KV block is guaranteed unique per prompt.
        words: list[str] = []
        filler_idx = 0
        while len(words) < total_words:
            # Unique marker that changes per prompt AND per position
            marker = f"[p{i}b{len(words) // 12}]"
            words.append(marker)
            # Fill with filler words until next marker
            filler = fillers[filler_idx % len(fillers)].split()
            filler_idx += 1
            words.extend(filler[:11])  # 11 filler + 1 marker = 12 words
        prompts.append(" ".join(words[:total_words]))
    return prompts


def run_demo(
    model: str,
    main_prompts: list[str],
    eviction_prompts: list[str],
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    offload_size: float,
    profile: bool,
    trace_dir: str,
):
    """Run a 3-phase demo that guarantees offloading traffic is visible.

    Phase 1 (STORE):  Generate main prompts → KV blocks computed on GPU
                      and proactively stored GPU→CPU.
    Phase 2 (EVICT):  Generate eviction prompts (different content) →
                      fills GPU KV cache, evicting phase-1 cached blocks.
    Phase 3 (LOAD):   Re-generate main prompts → shared prefix blocks
                      found in CPU offloading buffer → CPU→GPU load.

    The trace will show:
      - Phase 1: OffloadingConnector::start_store_kv with DtoH memcpy
      - Phase 3: OffloadingConnector::start_load_kv with HtoD memcpy
    """
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    print(f"\n{'=' * 60}")
    print("  OFFLOADING DEMO (3-phase: Store → Evict → Load)")
    print(f"  Model: {model}")
    print(f"  Offload buffer: {offload_size} GiB")
    print(f"  GPU memory utilization: {gpu_memory_utilization}")
    print(f"  Main prompts: {len(main_prompts)}")
    print(f"  Eviction prompts: {len(eviction_prompts)}")
    print(f"  Max tokens: {max_tokens}")
    print(f"{'=' * 60}\n")

    llm_kwargs = dict(
        model=model,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=True,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "num_cpu_blocks": int(offload_size * 1000),
            },
        ),
        disable_hybrid_kv_cache_manager=True,
    )

    if profile:
        run_trace_dir = os.path.join(trace_dir, "demo")
        os.makedirs(run_trace_dir, exist_ok=True)
        llm_kwargs["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": run_trace_dir,
        }

    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    print("Initializing model...")
    llm = LLM(**llm_kwargs)

    # Brief warmup
    print("Warming up...")
    llm.generate(main_prompts[:1],
                 SamplingParams(temperature=0.0, max_tokens=4))

    if profile:
        llm.start_profile()

    # ---- Phase 1: STORE ----
    print("\n--- Phase 1: STORE (GPU→CPU) ---")
    print(f"  Generating {len(main_prompts)} main prompts...")
    print("  KV blocks will be computed and stored to CPU offloading buffer.")
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    outputs_1 = llm.generate(main_prompts, sampling_params)
    torch.cuda.synchronize()
    t1_end = time.perf_counter()
    gen_toks_1 = sum(len(o.outputs[0].token_ids) for o in outputs_1)
    print(f"  Done: {gen_toks_1} tokens in {t1_end - t1:.3f}s")

    # ---- Phase 2: EVICT ----
    print("\n--- Phase 2: EVICT (fill GPU cache with different content) ---")
    print(f"  Generating {len(eviction_prompts)} eviction prompts...")
    print("  This pushes phase-1 cached blocks out of GPU KV cache.")
    # Use 2× max_tokens so eviction requests consume more KV blocks.
    evict_params = SamplingParams(temperature=0.0,
                                  max_tokens=max(max_tokens * 2, 256))
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    outputs_2 = llm.generate(eviction_prompts, evict_params)
    torch.cuda.synchronize()
    t2_end = time.perf_counter()
    gen_toks_2 = sum(len(o.outputs[0].token_ids) for o in outputs_2)
    print(f"  Done: {gen_toks_2} tokens in {t2_end - t2:.3f}s")

    # ---- Phase 3: LOAD ----
    print("\n--- Phase 3: LOAD (CPU→GPU) ---")
    print(f"  Re-generating {len(main_prompts)} main prompts...")
    print("  Shared prefix blocks should be loaded from CPU buffer.")
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    outputs_3 = llm.generate(main_prompts, sampling_params)
    torch.cuda.synchronize()
    t3_end = time.perf_counter()
    gen_toks_3 = sum(len(o.outputs[0].token_ids) for o in outputs_3)
    print(f"  Done: {gen_toks_3} tokens in {t3_end - t3:.3f}s")

    if profile:
        llm.stop_profile()

    # ---- Summary ----
    print(f"\n{'=' * 60}")
    print("  DEMO SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Phase':<30} {'Time (s)':>10} {'Gen toks':>10}")
    print(f"  {'-' * 30} {'-' * 10} {'-' * 10}")
    print(f"  {'1. Store (GPU→CPU)':<30} {t1_end - t1:>10.3f} {gen_toks_1:>10}")
    print(f"  {'2. Evict (fill GPU cache)':<30} {t2_end - t2:>10.3f} {gen_toks_2:>10}")
    print(f"  {'3. Load (CPU→GPU)':<30} {t3_end - t3:>10.3f} {gen_toks_3:>10}")
    print()
    if profile:
        trace_path = os.path.join(trace_dir, "demo")
        print(f"  Traces saved to: {trace_path}/")
        print()
        print("  Open in https://ui.perfetto.dev and look for:")
        print("  Phase 1 → 'start_store_kv' scopes + DtoH memcpy on side streams")
        print("  Phase 3 → 'start_load_kv' scopes + HtoD memcpy on side streams")
        print()

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    if profile:
        time.sleep(5)


def run_benchmark(
    model: str,
    prompts: list[str],
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    offloading: bool,
    offload_size: float,
    profile: bool,
    trace_dir: str,
    warmup_iters: int,
    num_rounds: int,
):
    """Run multi-round inference and return wall-clock time in seconds.

    Multiple rounds are used to exercise the offloading path:
      - Round 1: Computes KV for all prompts. Completed blocks are
        proactively stored GPU→CPU by the OffloadingConnector.
      - Round 2+: Submits new batches of the same prompts.  GPU
        cache pressure from earlier rounds causes eviction of old
        blocks.  Prompts whose prefix blocks are in the CPU buffer
        trigger CPU→GPU loads (offloading hits).
    """
    from vllm import LLM, SamplingParams

    run_name = "offloading" if offloading else "baseline"
    print(f"\n{'=' * 60}")
    print(f"  Configuration: {run_name.upper()}")
    print(f"  Model: {model}")
    print(f"  Offloading: {offloading}" +
          (f" ({offload_size} GiB)" if offloading else ""))
    print(f"  Prompts: {len(prompts)}, max_tokens: {max_tokens}")
    print(f"  Rounds: {num_rounds}")
    print(f"{'=' * 60}\n")

    # Build LLM kwargs
    llm_kwargs = dict(
        model=model,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=True,  # disable cuda graphs for cleaner profiling
    )

    if offloading:
        # Use the lower-level kv_transfer_config API since the high-level
        # kv_offloading_backend/kv_offloading_size doesn't auto-calculate
        # num_cpu_blocks yet.
        from vllm.config import KVTransferConfig

        llm_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "num_cpu_blocks": int(offload_size * 1000),  # ~1000 blocks/GiB
            },
        )
        llm_kwargs["disable_hybrid_kv_cache_manager"] = True

    if profile:
        run_trace_dir = os.path.join(trace_dir, run_name)
        os.makedirs(run_trace_dir, exist_ok=True)
        llm_kwargs["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": run_trace_dir,
        }

    sampling_params = SamplingParams(
        temperature=0.0,  # greedy for reproducibility
        max_tokens=max_tokens,
    )

    # Create LLM
    print("Initializing model...")
    llm = LLM(**llm_kwargs)

    # Warmup
    if warmup_iters > 0:
        print(f"Running {warmup_iters} warmup iteration(s)...")
        warmup_prompts = prompts[:1]
        warmup_params = SamplingParams(temperature=0.0, max_tokens=8)
        for _ in range(warmup_iters):
            llm.generate(warmup_prompts, warmup_params)

    # Timed run with multiple rounds
    if profile:
        llm.start_profile()

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    total_prompt_tokens = 0
    total_gen_tokens = 0

    for round_idx in range(num_rounds):
        print(f"  Round {round_idx + 1}/{num_rounds}: "
              f"generating {len(prompts)} prompts...")
        outputs = llm.generate(prompts, sampling_params)

        total_prompt_tokens += sum(len(o.prompt_token_ids) for o in outputs)
        total_gen_tokens += sum(len(o.outputs[0].token_ids) for o in outputs)

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    if profile:
        llm.stop_profile()

    elapsed = t_end - t_start

    print(f"\n--- Results ({run_name}) ---")
    print(f"  Wall time:          {elapsed:.3f}s")
    print(f"  Rounds:             {num_rounds}")
    print(f"  Prompt tokens:      {total_prompt_tokens}")
    print(f"  Generated tokens:   {total_gen_tokens}")
    print(f"  Throughput (gen):    {total_gen_tokens / elapsed:.1f} tok/s")
    if profile:
        print(f"  Traces saved to:    {os.path.join(trace_dir, run_name)}/")
    print()

    # Cleanup to free GPU memory before next run
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Give profiler background thread time to flush
    if profile:
        time.sleep(5)

    return elapsed, total_prompt_tokens, total_gen_tokens


def main():
    args = parse_args()

    # Enable profiling scopes so record_function annotations show up.
    # This must be set before importing vllm internals that cache the value.
    if args.profile:
        os.environ["VLLM_CUSTOM_SCOPES_FOR_PROFILING"] = "1"
        print("Profiling enabled: VLLM_CUSTOM_SCOPES_FOR_PROFILING=1")
        print(f"Traces will be saved to: {args.trace_dir}/")

    prompts = build_prompts(args.num_prompts, args.prompt_len, args.prefix_ratio)
    print(f"Built {len(prompts)} prompts (~{args.prompt_len} tokens each, "
          f"{args.prefix_ratio:.0%} shared prefix)")

    # ---- Demo mode: 3-phase store/evict/load demonstration ----
    if args.demo:
        # Use low GPU memory to make the KV cache small enough that
        # eviction prompts can fully displace Phase-1 cached blocks.
        gpu_util = min(args.gpu_memory_utilization, 0.2)
        if gpu_util != args.gpu_memory_utilization:
            print(f"Demo mode: capping gpu_memory_utilization to {gpu_util} "
                  "to ensure GPU cache pressure")

        # Build many eviction prompts with longer length so that their
        # combined KV blocks exceed the (now small) GPU cache capacity.
        evict_len = max(args.prompt_len * 2, 1024)
        num_evict = args.num_prompts * 8
        evict_max_tokens = max(args.max_tokens * 2, 256)
        eviction_prompts = build_eviction_prompts(
            num_prompts=num_evict,
            prompt_len=evict_len,
        )
        print(f"Built {len(eviction_prompts)} eviction prompts "
              f"(~{evict_len} tokens each)")

        # Auto-size CPU offloading buffer to hold ALL blocks from Phase 1
        # AND Phase 2.  Phase 2 proactively stores every completed block;
        # if the buffer is too small, it evicts Phase 1's blocks and the
        # CPU→GPU load path in Phase 3 never triggers.
        kv_block_size = 16  # vLLM default
        main_blocks = (
            args.num_prompts * (args.prompt_len + args.max_tokens)
        ) // kv_block_size
        evict_blocks = (
            num_evict * (evict_len + evict_max_tokens)
        ) // kv_block_size
        required_cpu_blocks = main_blocks + evict_blocks + 500  # margin
        # Convert to GiB (1000 blocks ≈ 1 GiB heuristic used in vllm)
        min_offload_gib = required_cpu_blocks / 1000
        offload_size = max(args.offload_size, min_offload_gib)
        if offload_size != args.offload_size:
            print(f"Demo mode: auto-sizing offload buffer to {offload_size:.1f} GiB "
                  f"({required_cpu_blocks} blocks) to retain Phase-1 blocks "
                  f"through Phase-2 stores")

        run_demo(
            model=args.model,
            main_prompts=prompts,
            eviction_prompts=eviction_prompts,
            max_tokens=args.max_tokens,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=gpu_util,
            offload_size=offload_size,
            profile=args.profile,
            trace_dir=args.trace_dir,
        )
        return

    print(f"Rounds per config: {args.num_rounds}")

    # --- Run baseline (no offloading) ---
    t_base, prompt_toks_base, gen_toks_base = run_benchmark(
        model=args.model,
        prompts=prompts,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        offloading=False,
        offload_size=0,
        profile=args.profile,
        trace_dir=args.trace_dir,
        warmup_iters=args.warmup_iters,
        num_rounds=args.num_rounds,
    )

    # --- Run with offloading ---
    t_offload, prompt_toks_off, gen_toks_off = run_benchmark(
        model=args.model,
        prompts=prompts,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        offloading=True,
        offload_size=args.offload_size,
        profile=args.profile,
        trace_dir=args.trace_dir,
        warmup_iters=args.warmup_iters,
        num_rounds=args.num_rounds,
    )

    # --- Summary ---
    print("\n" + "=" * 60)
    print("  COMPARISON SUMMARY")
    print("=" * 60)
    print(f"  {'Metric':<25} {'Baseline':>12} {'Offloading':>12} {'Delta':>10}")
    print(f"  {'-' * 25} {'-' * 12} {'-' * 12} {'-' * 10}")
    print(f"  {'Wall time (s)':<25} {t_base:>12.3f} {t_offload:>12.3f} "
          f"{t_offload - t_base:>+10.3f}")

    tps_base = gen_toks_base / t_base
    tps_off = gen_toks_off / t_offload
    print(f"  {'Gen throughput (tok/s)':<25} {tps_base:>12.1f} {tps_off:>12.1f} "
          f"{tps_off - tps_base:>+10.1f}")
    print()

    if args.profile:
        print("Profiler traces saved. View them at:")
        print("  - chrome://tracing  (paste the JSON path)")
        print("  - https://ui.perfetto.dev  (drag & drop)")
        print()
        print("Look for these scopes in the trace:")
        print("  - OffloadingConnector::start_load_kv")
        print("  - OffloadingConnector::start_store_kv")
        print("  - OffloadingHandler::transfer_async")
        print()


if __name__ == "__main__":
    main()
