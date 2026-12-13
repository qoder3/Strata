#!/usr/bin/env python3
"""Build an offline ACE (arXiv:2609.05228) per-expert importance table from a Qwen4 GSQ-RCO GGUF.

Computes each routed expert's structural output magnitude proxy from GGUF 256-weight super-block
scales:

    score(layer, expert) = rms(d_down) * sqrt(rms(d_gate) * rms(d_up))

normalized to mean 1.0 per layer, and writes raw little-endian float32[n_layers * n_experts]
(40,960 bytes for 40 layers x 256 experts) for STRATA_METAL_ACE_TABLE.

Usage:
    python3 scripts/build_ace_table.py \
        --gguf /path/to/trunk40.gguf \
        --out  /path/to/ace_importance_v1.bin \
        [--profile /path/to/expert-profile-en-code-ru.bin]
"""
from __future__ import annotations

import argparse
import mmap
import struct
from pathlib import Path

import numpy as np

# GGUF block byte sizes for 256-weight GSQ-RCO super-blocks.
# All types store fp16 d at bytes 0..1 except IQ1_M (type 29), which packs fp16 d
# across the top 4 bits of the 4 uint16 scales at bytes 48..55 (odd bytes 49, 51, 53, 55).
BLOCK_BYTES: dict[int, int] = {
    16: 66,   # IQ2_XXS
    17: 74,   # IQ2_XS
    18: 98,   # IQ3_XXS
    21: 110,  # IQ3_S
    22: 82,   # IQ2_S
    29: 56,   # IQ1_M
}


def read_gguf_tensors(path: Path) -> tuple[dict[str, tuple[tuple[int, ...], int, int]], int]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: bad GGUF magic {magic!r}")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_val(vtype: int) -> None:
            if vtype in scalar_sz:
                f.read(scalar_sz[vtype])
            elif vtype == 8:
                read_str()
            elif vtype == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in scalar_sz:
                    f.read(scalar_sz[et] * cnt)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF metadata value type {vtype}")

        alignment = 32
        for _ in range(n_kv):
            key = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)

        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, offset)

        pos = f.tell()
        data_off = ((pos + alignment - 1) // alignment) * alignment
    return tensors, data_off


def expert_scale_rms(
    mm: mmap.mmap,
    data_off: int,
    dims: tuple[int, ...],
    ttype: int,
    offset: int,
) -> np.ndarray:
    if len(dims) != 3:
        raise ValueError(f"Expected 3D expert tensor, got dims={dims}")
    if ttype not in BLOCK_BYTES:
        raise ValueError(
            f"Unsupported GGUF quant type {ttype} for ACE scale extraction "
            f"(supported GSQ-RCO types: {sorted(BLOCK_BYTES)})"
        )
    n_in, n_out, n_exp = dims
    if n_in % 256 != 0:
        raise ValueError(f"Expected n_in divisible by 256, got {n_in}")
    nb_row = n_in // 256
    bb = BLOCK_BYTES[ttype]
    n_blks = nb_row * n_out
    exp_bytes = n_blks * bb
    base = data_off + offset
    buf = np.frombuffer(mm, dtype=np.uint8, count=n_exp * exp_bytes, offset=base)
    blks = buf.reshape(n_exp, n_blks, bb)
    if ttype == 29:
        # IQ1_M: 4 uint16 scales at bytes 48..55; top nibble of each uint16 sits in odd bytes 49, 51, 53, 55.
        s0 = (blks[:, :, 49].astype(np.uint16) >> 4) & 0xF
        s1 = (blks[:, :, 51].astype(np.uint16) >> 4) & 0xF
        s2 = (blks[:, :, 53].astype(np.uint16) >> 4) & 0xF
        s3 = (blks[:, :, 55].astype(np.uint16) >> 4) & 0xF
        d16 = (s0 | (s1 << 4) | (s2 << 8) | (s3 << 12)).view(np.float16).astype(np.float32)
    else:
        d16 = np.ascontiguousarray(blks[:, :, :2]).view(np.float16).reshape(n_exp, n_blks).astype(np.float32)
    return np.sqrt(np.mean(d16 * d16, axis=1) + 1e-12)


def load_profile_ranks(path: Path, n_layers: int, n_experts: int) -> np.ndarray:
    pb = path.read_bytes()
    _magic, _ver, nl, nexp, cnt, _res = struct.unpack("<6I", pb[:24])
    ranks = np.full((n_layers, n_experts), float(n_experts), dtype=np.float32)
    if cnt == 0:
        return ranks
    for r in range(cnt):
        v = struct.unpack_from("<I", pb, 24 + 4 * r)[0]
        layer, exp = v & 0xFFFF, v >> 16
        if layer < min(n_layers, nl) and exp < min(n_experts, nexp):
            ranks[layer, exp] = float(r) / float(cnt)
    return ranks


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build offline ACE per-expert structural importance table for STRATA_METAL_ACE_TABLE"
    )
    ap.add_argument("--gguf", required=True, help="Path to trunk40.gguf (or GSQ-RCO GGUF with blk.*.ffn_*_exps.weight)")
    ap.add_argument("--out", required=True, help="Output raw float32 table path (e.g. ace_importance_v1.bin)")
    ap.add_argument("--profile", default="", help="Optional expert-profile-*.bin for diagnostic rank correlation")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-layer summary output")
    args = ap.parse_args()

    gguf_path = Path(args.gguf).resolve()
    out_path = Path(args.out).resolve()
    tensors, data_off = read_gguf_tensors(gguf_path)

    # Discover layers and expert count directly from GGUF tensors.
    layer_ids: list[int] = []
    n_experts = 0
    while f"blk.{len(layer_ids)}.ffn_gate_exps.weight" in tensors:
        lid = len(layer_ids)
        dims = tensors[f"blk.{lid}.ffn_gate_exps.weight"][0]
        if n_experts == 0:
            n_experts = dims[2]
        elif dims[2] != n_experts:
            raise ValueError(f"Layer {lid} has {dims[2]} experts, expected {n_experts}")
        layer_ids.append(lid)
    if not layer_ids:
        raise ValueError(f"No blk.*.ffn_gate_exps.weight tensors found in {gguf_path}")
    n_layers = len(layer_ids)

    ranks: np.ndarray | None = None
    if args.profile:
        prof_path = Path(args.profile).resolve()
        if prof_path.is_file():
            ranks = load_profile_ranks(prof_path, n_layers, n_experts)

    scores = np.ones((n_layers, n_experts), dtype=np.float32)
    with open(gguf_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for layer in layer_ids:
                dg = expert_scale_rms(mm, data_off, *tensors[f"blk.{layer}.ffn_gate_exps.weight"])
                du = expert_scale_rms(mm, data_off, *tensors[f"blk.{layer}.ffn_up_exps.weight"])
                dd = expert_scale_rms(mm, data_off, *tensors[f"blk.{layer}.ffn_down_exps.weight"])
                s = dd * np.sqrt(dg * du)
                s = s / (np.mean(s) + 1e-12)
                scores[layer] = s
                if not args.quiet and layer in (0, 11, 12, 16, 20, 24, 27, n_layers - 1):
                    gu_t = tensors[f"blk.{layer}.ffn_gate_exps.weight"][1]
                    dn_t = tensors[f"blk.{layer}.ffn_down_exps.weight"][1]
                    corr_s = ""
                    if ranks is not None:
                        corr = float(np.corrcoef(s, ranks[layer])[0, 1])
                        corr_s = f" corr(norm,rank)={corr:+.3f}"
                    print(
                        f"L{layer:2d} (gu={gu_t:2d} dn={dn_t:2d}): "
                        f"min={s.min():.3f} p10={np.percentile(s, 10):.3f} p50={np.percentile(s, 50):.3f} "
                        f"p90={np.percentile(s, 90):.3f} max={s.max():.3f} std={s.std():.3f}{corr_s}"
                    )
        finally:
            mm.close()

    if not np.all(np.isfinite(scores)) or np.any(scores <= 0):
        raise RuntimeError("Computed non-finite or non-positive ACE scores")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(scores.astype("<f4").tobytes())
    print(
        f"Wrote {out_path} ({n_layers} x {n_experts}, {out_path.stat().st_size} bytes), "
        f"global min={scores.min():.3f} max={scores.max():.3f} std={scores.std():.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
