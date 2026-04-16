# turbomoe — notes on this fork

This is a downstream fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). The `master` branch tracks upstream verbatim; all divergent work lives on the `turbomoe` branch.

## What's in `turbomoe`

A stack of CPU-resident MoE optimisations aimed at running very large MoE models (397B+) on workstations with a single consumer GPU and lots of system RAM. The `turbomoe` branch layers three substrates:

1. **[TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)** — contributes:
   - The `turbo3_0` / `turbo4` KV cache quant types for aggressive KV compression (CUDA, HIP, Vulkan).
   - The `TQ3_1S` / `TQ4_1S` weight quant types (CUDA/HIP only — Vulkan support is absent upstream).
   - RDNA4 / gfx1201 arch dispatch, CDNA4 gfx950 support, and related AMD kernel work.
   - Many months of independent rebases onto upstream llama.cpp.

2. **[martinalderson/llama.cpp moe-profile](https://github.com/martinalderson/llama.cpp/tree/moe-profile)** — contributes:
   - The dynamic MoE expert cache in `ggml/src/ggml-backend.cpp` (env-var controlled in the original, commit [`266801eb99f`](https://github.com/martinalderson/llama.cpp/commit/266801eb99f)).
   - The SAM/ReBAR direct-write optimisation for Vulkan in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
   - The `llama-moe-profile` binary (eval-callback-based expert activation profiler, commit [`ff68229b5`](https://github.com/martinalderson/llama.cpp/commit/ff68229b5)).

3. **This fork's own contributions** (on top of the above):
   - Fix two correctness bugs in the upstream cache:
     - OOB write on models with >30 MoE layers (was hardcoded to Gemma 4's 30).
     - Gate/up slot aliasing causing silent output corruption (2-way type classification collapsed two distinct tensor types).
   - Runtime-configurable cache knobs: slot count, layer count, VRAM budget cap, hysteresis threshold — replacing the upstream static-init env-var pattern.
   - Native CLI flags (`--expert-cache`, `--expert-cache-slots`, `--expert-cache-mb`, `--expert-cache-layers`, `--expert-cache-min-sightings`, `--expert-cache-seed-slots`, `--expert-cache-seed-file`).
   - Public ggml API `ggml_backend_expert_cache_configure()` + `ggml_backend_set_op_offload_min_batch` proc-address hook so frontends can configure cache state at runtime, not just via environment variables.
   - Cache-update hysteresis: experts must accumulate N cold misses before being promoted (skips the GPU→GPU update copy for single-use experts).
   - Binary `.moes` seed-file format + `tools/analyze_moe_profile.py` converter: parses `llama-moe-profile` HTML output, emits per-layer top-K hot expert rankings.
   - Bootstrap-based cache seeding (not pinning): seeded slots get preferred placement on first arrival but remain subject to dynamic eviction.

## When this fork helps

The expert-cache architecture's gain depends on the ratio of host-to-GPU PCIe bandwidth vs CPU DRAM bandwidth. The cache only beats a straight CPU-MoE baseline when:

```
cache_hit_rate × PCIe_BW > CPU_DRAM_BW × (1 - cache_hit_rate)
```

On a PCIe Gen4 x16 host with 8-channel DDR4-3200 EPYC (~31.5 GB/s vs ~120 GB/s), this requires hit rates above ~75% — feasible only when the hot-expert set fits generously in VRAM (e.g. 64+ GB for a 397B MoE model). On PCIe Gen5 / dual-GPU / unified-memory APU setups, the break-even drops substantially.

Even where the cache doesn't beat the CPU baseline, the profiler, seed format, and runtime knobs are useful infrastructure for further exploration (e.g. hybrid expert residency, sparse activation, pinned-compute partitioning).

## Layout

- `master` — tracks `ggml-org/llama.cpp` upstream verbatim. Never push changes here directly; only update via `git pull upstream master`.
- `turbomoe` — this work, rebased periodically onto `master`.
- Tag `pre-moe-integration` — marker for the state just before the `moe-profile` cherry-pick. Useful as a rollback anchor for the cache-specific commits.

## Syncing with upstream

```
git fetch upstream
git checkout master
git merge --ff-only upstream/master
git push origin master
git checkout turbomoe
git rebase master    # may require conflict resolution in ggml/src/ggml-backend.cpp
git push --force-with-lease origin turbomoe
```

Conflict hot-spots (where upstream tends to change the same files we touch):

- `ggml/src/ggml-backend.cpp` — scheduler and cache
- `common/arg.cpp` — CLI registration
- `ggml/include/ggml-backend.h` — public API

## License

MIT, inherited from upstream llama.cpp. Contributions from TheTom, martinalderson, and this fork's authors are all MIT-licensed.
