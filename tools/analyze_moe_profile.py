#!/usr/bin/env python3
"""Analyze moe-profile HTML output: compute per-layer expert-activation distribution
and top-K coverage statistics. Optionally emit a binary seed file usable by the
cache's --expert-cache-seed-file flag.

Usage:
    analyze_profile.py /path/to/moe-profile.html                # stats only
    analyze_profile.py profile.html --out seeds.moes --k 64     # emit seed file

Binary .moes format (little-endian):
    magic           4B  "MOES"
    version         u32 = 1
    n_layers        u32
    n_slots (K)     u32
    total_experts   u32 (model fingerprint)
    arch_name_len   u32
    arch_name       bytes (UTF-8, no null term)
    seed_ids        n_layers * n_slots * i32 (expert IDs, layer-major)
"""
import argparse
import json
import re
import struct
import sys
from collections import Counter


def compute_layer_rankings(html):
    """Parse moe-profile HTML; return (n_layers, k_per_token, arch, total_experts,
    layer_rankings) where layer_rankings[L] is a list of (expert_id, count) sorted
    by count descending, using only decode frames."""
    # Metadata: extract arch and expert count from the MODEL stats block, if present.
    arch = "unknown"
    total_experts = 0
    m = re.search(r'n_expert\s*=\s*(\d+)', html)
    if m:
        total_experts = int(m.group(1))
    m = re.search(r'model:\s*([a-z0-9_.]+)', html)
    if m:
        arch = m.group(1)

    # const F = [...] is the per-frame per-layer routing data
    m = re.search(r'const F\s*=\s*(\[.*?\])\s*;\s*const\s', html, re.DOTALL)
    if not m:
        m = re.search(r'const F\s*=\s*(\[[^\x00]*?\])\s*;', html)
    if not m:
        raise RuntimeError("could not find 'const F = [...]' in HTML")
    frames = json.loads(m.group(1))
    if not frames:
        raise RuntimeError("F is empty")

    n_layers = len(frames[0]['sel'])
    k_per_token = len(frames[0]['sel'][0]) if frames[0]['sel'] else 0

    # Count per-layer expert activations, DECODE FRAMES ONLY.
    layer_counts = [Counter() for _ in range(n_layers)]
    for f in frames:
        if not f['gen']:
            continue
        for layer_idx, experts in enumerate(f['sel']):
            for e in experts:
                layer_counts[layer_idx][e] += 1

    rankings = [counts.most_common() for counts in layer_counts]
    return arch, total_experts, n_layers, k_per_token, rankings, len(frames)


def write_seed_file(path, arch, total_experts, rankings, k):
    """Emit binary .moes file. Pads layers with <k distinct experts by repeating -1."""
    n_layers = len(rankings)
    arch_bytes = arch.encode('utf-8')
    with open(path, 'wb') as f:
        f.write(b'MOES')
        f.write(struct.pack('<IIII', 1, n_layers, k, total_experts))
        f.write(struct.pack('<I', len(arch_bytes)))
        f.write(arch_bytes)
        for layer_idx, ranks in enumerate(rankings):
            top = [eid for eid, _ in ranks[:k]]
            while len(top) < k:
                top.append(-1)
            f.write(struct.pack(f'<{k}i', *top))
    sz = 24 + len(arch_bytes) + n_layers * k * 4
    print(f"wrote {path}: {sz} bytes (arch={arch!r}, n_layers={n_layers}, n_slots={k}, total_experts={total_experts})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', help='moe-profile HTML')
    ap.add_argument('--out', help='write binary .moes seed file')
    ap.add_argument('--k', type=int, default=64, help='slots per layer to seed (default 64)')
    ap.add_argument('--log', help='companion moe-profile stderr log (for arch + total_experts autodetect)')
    ap.add_argument('--arch', help='override arch name written to seed file (e.g. qwen35moe)')
    ap.add_argument('--total-experts', type=int, help='override total-experts fingerprint (e.g. 512)')
    args = ap.parse_args()

    html = open(args.path, encoding='utf-8', errors='replace').read()
    arch, total_experts, n_layers, k_per_tok, rankings, n_frames = compute_layer_rankings(html)

    # Pull metadata from companion log if available (HTML omits both fields)
    if args.log:
        log = open(args.log, encoding='utf-8', errors='replace').read()
        m = re.search(r'general\.architecture.*?=\s*(\S+)', log)
        if m and arch == "unknown":
            arch = m.group(1)
        m = re.search(r'n_expert\s*=\s*(\d+)', log)
        if m and not total_experts:
            total_experts = int(m.group(1))

    if args.arch:
        arch = args.arch
    if args.total_experts:
        total_experts = args.total_experts

    print(f"arch: {arch}, total_experts: {total_experts}, n_layers: {n_layers}, frames: {n_frames}, k_per_token: {k_per_tok}")
    main_stats(rankings)

    if args.out:
        write_seed_file(args.out, arch, total_experts, rankings, args.k)


def main_stats(rankings):
    n_layers = len(rankings)
    print("\nTop-K cumulative coverage (fraction of total activations covered by top-K experts per layer):")
    print(f"{'K':>5} | {'avg':>8} | {'min':>8} | {'max':>8} | {'median':>8}")
    print("-" * 56)
    for K in [8, 16, 24, 32, 40, 48, 64, 96, 128, 256]:
        coverages = []
        for ranks in rankings:
            total = sum(n for _, n in ranks)
            if total == 0:
                continue
            top_k_sum = sum(n for _, n in ranks[:K])
            coverages.append(top_k_sum / total)
        if not coverages:
            continue
        coverages.sort()
        avg = sum(coverages) / len(coverages)
        mn, mx = coverages[0], coverages[-1]
        med = coverages[len(coverages) // 2]
        print(f"{K:>5} | {avg*100:>7.1f}% | {mn*100:>7.1f}% | {mx*100:>7.1f}% | {med*100:>7.1f}%")

    # Per-layer histograms for first/middle/last
    for label, idx in [("First", 0), (f"Middle ({n_layers // 2})", n_layers // 2), (f"Last ({n_layers - 1})", n_layers - 1)]:
        print(f"\n{label} layer expert usage (most common 8):")
        ranks = rankings[idx]
        total = sum(n for _, n in ranks) or 1
        for expert_id, n in ranks[:8]:
            print(f"  expert {expert_id:>3}: {n:>5} activations ({n/total*100:.1f}%)")


if __name__ == "__main__":
    main()
