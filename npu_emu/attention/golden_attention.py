# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
"""numpy reference for flash attention; `cfg` is a dict of the npu_flash_attention_cfg fields."""

import numpy as np

from golden_bits import bits_f32, f32_bits, neg_f32, neg_inf
from golden_block_fp import bfp16_fields, decode_bfp16, encode_bfp16
from golden_float_cvt import acc_to_bf16, bf16_to_f32, f32_to_bf16, kFtzIn, round_float
from golden_int_round import Rnd, wrap
from golden_mac import add_q, fma_q, mac_exact, mul16_f32, mul_q, sub_q, vaddr_f32_reduce
from golden_minmax import vmax, vmin
from golden_mmac import mmac_bf16, mmac_chain_bf16, mmac_chain_bfp16
from golden_nlf import exp2_bf16, hw_exp2_bf16, hw_inv_f32, kLog2eBf16
from golden_quant import dequant, quant

f32 = np.float32
I64 = np.int64
kMaxBias = f32(-895.00099)  # folded into max * log2e


# ---- MMACs ----------------------------------------------------------------------

def bf16_gemm(a, b):
    """A (r x K) @ B (K x c) on bf16 values (the exact bits, subnormal operands included)."""
    return mmac_chain_bf16(None, f32_to_bf16(a), f32_to_bf16(b)).view(f32)


def mx_encode(x, rnd):
    """fp32 rows -> mxint8_ebs8 fields along the last axis (all-zero block -> exponent 0)."""
    x = np.asarray(x, f32)
    rows = x.shape[0]
    packed = encode_bfp16(x.reshape(-1), rnd)
    return bfp16_fields(packed, rows), packed.reshape(rows, -1)


# ---- configuration ----------------------------------------------------------------

def _rnd(cfg):
    """Rounding of the alt_round-dependent conversions: ties away, or half to even."""
    return Rnd.kHalfEven if cfg["alt_round"] else Rnd.kHalfAway


def _mode_s(kind, cfg):
    """Rounding of the masked scores: the integer QK MatMuls leave the mode at half to even."""
    return Rnd.kHalfEven if kind == "u8" or cfg["enable_qdq"] == 2 else _rnd(cfg)


def is_band(cfg):
    return cfg["enable_sliding_window"] == 2


def block_range(cfg, sc):
    """KV blocks [begin, end) visited by Q block sc and its rows' Q positions (causal, grouped
    and band)."""
    nb = cfg["kv_len"] // cfg["block_column_dim"]
    if cfg["mask_type"] not in (1, 7, 8) and not is_band(cfg):
        return 0, nb, None
    br, bc = cfg["block_row_dim"], cfg["block_column_dim"]
    sh = cfg["q_shards"]
    wrap = max(cfg["q_mask_wrap"], 1)
    n = (cfg["q_shard"] + sh * (sc % wrap)) * br + np.arange(br) if sh > 0 else np.zeros(br, I64)
    qpos = cfg["q_mask_offset"] + (n // cfg["q_group"] if cfg["mask_type"] == 8 else n)
    qb = int(qpos[0])
    if cfg["mask_type"] == 7:
        return 0, nb, qpos
    if is_band(cfg):
        begin = min(max(qb - cfg["mask_band_lo"], 0) // bc, nb)
        return begin, max(begin, min((int(qpos[-1]) + cfg["mask_band_hi"]) // bc + 1, nb)), qpos
    # the state entries and mask 8 end at the block of the last Q position, the others at the first
    last = int(qpos[-1]) if cfg.get("state") or cfg["mask_type"] == 8 else qb
    end = min(max(last // bc + 1, 0), nb)
    begin = 0
    w = cfg["sliding_window_size"]
    if cfg["enable_sliding_window"] and w > 0 and qb - w + 1 >= bc:
        begin = (qb - w + 1) // bc
    return min(begin, end), end, qpos


def valid_keys(cfg, blk):
    nb = cfg["kv_len"] // cfg["block_column_dim"]
    v = cfg["k_seq_tail_value"]
    return v if (blk == nb - 1 and 0 < v < cfg["block_column_dim"]) else cfg["block_column_dim"]


# ---- the pieces per data type --------------------------------------------------------

def hide_columns(w_sum, hidden):
    """The offset and column sums of a GEMM, -inf for the hidden columns."""
    return np.where(hidden, neg_inf(), w_sum).astype(f32)


def gemm16(a, w, c0, c1, c2, c3, hidden=False):
    """QDQ mode 2 int16x16 GEMM: byte-split integer sums combined by fp32 MACs."""
    a, w = np.asarray(a, I64) & 0xFFFF, np.asarray(w, I64) & 0xFFFF
    alo, ahi, wlo, whi = a & 0xFF, a >> 8, w & 0xFF, w >> 8
    a_sum = mac_exact(ahi.sum(1), f32(256), alo.sum(1).astype(f32))
    c3_256, c2_256, c2_65536 = mul_q(c3, f32(256)), mul_q(c2, f32(256)), mul_q(c2, f32(65536))
    w_sum = mac_exact(whi.sum(0), c3_256, mac_exact(wlo.sum(0), c3, c0))
    acc = mac_exact(alo @ wlo, c2, hide_columns(w_sum, hidden)[None, :])
    acc = mac_exact(alo @ whi + ahi @ wlo, c2_256, acc)
    acc = mac_exact(ahi @ whi, c2_65536, acc)
    return fma_q(c1, a_sum[:, None], acc)


def offset_hidden(cfg, blk, qpos):
    """The keys of KV block blk that get -inf as the offset of their score sums: the KV tail, and
    the causal bound where the whole Q block shares it (one position, or a tile of 64 keys past the
    last row)."""
    col = np.arange(cfg["block_column_dim"])
    hidden = col >= valid_keys(cfg, blk)
    if cfg["mask_type"] == 1:
        first = int(qpos[0]) - blk * cfg["block_column_dim"]
        hidden |= col > first if cfg["q_shards"] == 0 else (
            col // 64 * 64 >= first + cfg["block_row_dim"])
    return hidden


def scores(kind, qb, kb, cfg, hidden=False):
    """MatMul-QK of one Q block and KV block, as bf16 values (fp32 array). hidden: the keys that
    offset_hidden gives, if the kernel applies them here."""
    c = [f32(x) for x in cfg["matmul_qk_c"]]
    if kind == "bf16":
        s = acc_to_bf16(bf16_gemm(qb, kb.T))
        # exact bf16 product, one rounding
        return mul16_f32(s, cfg["scale"], "bf16")
    if kind == "q16" and cfg["enable_qdq"] == 1:
        qd = acc_to_bf16(dequant(qb, c[0], c[1]))
        kd = acc_to_bf16(dequant(kb, c[2], c[3]))
        return acc_to_bf16(bf16_gemm(qd, kd.T))
    if kind == "q16":
        return round_float(gemm16(qb, kb.T, *c, hidden), "bf16", Rnd.kHalfEven, kFtzIn)
    if kind == "u8":
        q, k = np.asarray(qb, I64), np.asarray(kb, I64)
        a_sum = q.sum(axis=1).astype(f32)
        w_sum = k.sum(axis=1).astype(f32)
        if cfg["block_row_dim"] == 1:
            bias = add_q(c[0], mul_q(c[1], a_sum))  # scalar bias
            acc = fma_q(w_sum[None, :], c[3], bias[:, None])
            acc = mac_exact(q @ k.T, c[2], acc)
        else:
            c0 = hide_columns(fma_q(w_sum, c[3], c[0]), hidden)
            acc = mac_exact(q @ k.T, c[2], c0[None, :])
            acc = fma_q(c[1], a_sum[:, None], acc)
        return round_float(acc, "bf16", Rnd.kHalfEven, kFtzIn)
    # mx: Q / K fields
    (qm, qe), (km, ke) = qb, kb
    return acc_to_bf16(mmac_chain_bfp16(None, qm, qe, km, ke).view(f32))


def add_relpos(s, rec, key, width):
    """Scores s [rows][keys] plus rel_h[key / width] + rel_w[key % width] of the rows' records
    [rel_h | rel_w] (bf16 values)."""
    kh, kw = key // width, key % width
    if width == 64:
        return add_q(rec[:, kh], add_q(s, rec[:, 64 + kw]))
    pick = np.zeros((len(key), 32), f32)  # one MMAC of the record per key
    pick[np.flatnonzero(kh < 16), kh[kh < 16]] = 1
    pick[np.arange(len(key)), 16 + kw] = 1
    return mmac_bf16(f32_bits(s), f32_to_bf16(rec)[:, None], f32_to_bf16(pick)[None]).view(f32)


def grouped_scores(kind, s, key, nv, qpos, cfg):
    """The scores s with the keys outside the group of each row hidden."""
    br, qg, kg = cfg["block_row_dim"], cfg["q_group_size"], cfg["kv_group_size"]
    group = qpos // qg
    if cfg["enable_qdq"] == 2:  # rows past it see the last group with a valid key
        group = np.minimum(group, (nv - 1) // kg)
    keep = key // kg == group[:, None]
    # by selection, or by the min with -inf, which keeps a NaN
    select = br < 64 if kind == "mx" else cfg["enable_qdq"] == 2 and qg * 9 <= br
    hidden = neg_inf() if select else vmin(s, np.full(s.shape, neg_inf(), f32))
    return np.where(keep, s, hidden).astype(f32)


def pad_tail(s, nv, cfg):
    """The scores s of a block with nv valid keys: -inf added within the 32 lanes (Br 1, 2: 64)
    around the end, stored from there on."""
    lanes = 64 if cfg["block_row_dim"] < 8 else 32
    begin, out = nv // lanes * lanes, s.copy()
    out[:, nv:begin + lanes] = add_q(s[:, nv:begin + lanes], neg_inf())
    out[:, begin:nv] = add_q(s[:, begin:nv], f32(0))
    out[:, begin + lanes:] = neg_inf()
    return out


def masked_scores(kind, s, blk, qpos, rows, mh, cfg):
    """The scores s of one Q block (first row `rows`) and KV block with every mask applied; mh:
    the head's mask as bf16 values, or None."""
    bc, br = cfg["block_column_dim"], cfg["block_row_dim"]
    key, nv, rank = blk * bc + np.arange(bc), valid_keys(cfg, blk), cfg["mask_rank"]
    tail = np.arange(bc) >= nv
    mode_s = _mode_s(kind, cfg)

    def add(v):  # mx: the MAC that adds the mask applies the scale
        return fma_q(s, cfg["scale"], v) if kind == "mx" else add_q(s, v)

    def bf(v, rnd):
        return round_float(v, "bf16", rnd, kFtzIn)

    def hide(v, ok):
        return add_q(v, np.where(ok, f32(0), neg_inf()))

    if mh is not None and rank == 2:
        s = bf(add(mh[rows:rows + br, key]), Rnd.kHalfAway)
    elif mh is not None and rank == 3:
        s = bf(add_relpos(s, mh[rows:rows + br], key, cfg["relpos_grid_width"]), Rnd.kHalfAway)
    causal = cfg["mask_type"] in (1, 8)
    if causal and mh is None:
        ok = (key <= qpos[:, None]) & ~tail
        if cfg["enable_sliding_window"] and cfg["sliding_window_size"] > 0:
            ok &= key >= qpos[:, None] - cfg["sliding_window_size"] + 1
        if cfg["fused"]:  # selected, not added
            s = np.where(ok, s, neg_inf()).astype(f32)
        else:
            s = bf(hide(s, ok), mode_s)
    if cfg["mask_type"] == 7:
        s = grouped_scores(kind, s, key, nv, qpos, cfg)
    if nv < bc and not (cfg["offset_mask"] or is_band(cfg) or (causal and mh is None)
                        or (kind == "mx" and mh is not None and rank == 1)):
        s = pad_tail(s, nv, cfg)
    if mh is not None and rank == 1:
        row = mh[key]
        if kind == "mx":
            row = np.where(tail, neg_inf(), row).astype(f32)
        t = add(row[None, :])
        if causal:
            for c in range(0, bc, 64):  # tiles visible to every row, to none, or to some
                tile = slice(c, c + 64)
                if qpos[-1] < key[c]:
                    t[:, tile] = neg_inf()
                elif qpos[0] < key[c] + 63:
                    t[:, tile] = hide(t[:, tile], key[tile] <= qpos[:, None])
        s = bf(t, mode_s)
    if is_band(cfg):
        keep = ((key >= qpos[:, None] - cfg["mask_band_lo"])
                & (key <= qpos[:, None] + cfg["mask_band_hi"]) & ~tail)
        s = vmin(s, np.where(keep, f32(np.inf), neg_inf()).astype(f32))
    return s


def log2e_coeff(kind, cfg):
    if kind == "mx" and cfg["mask_type"] != 2:
        # bf16(scale * log2e), the product exact in fp32
        c = mul_q(cfg["scale"], kLog2eBf16)
        return f32(round_float(c, "bf16", Rnd.kHalfEven, kFtzIn).reshape(-1)[0])
    return kLog2eBf16


def row_max(kind, s, m_pre, cfg):
    """New running max and exp(m_pre - m_new) (bf16 values)."""
    cur = s[:, 0]
    for j in range(1, s.shape[1]):
        cur = vmax(cur, s[:, j])
    if cfg["block_row_dim"] == 1:
        with np.errstate(invalid="ignore"):
            new = np.where(cur > m_pre, cur, m_pre).astype(f32)  # a NaN is never selected
    else:
        cur = np.where(np.isnan(cur), bits_f32(0x7FFFFFFF), cur).astype(f32)  # the reduce's NaN
        new = vmax(cur, m_pre)
    delta = sub_q(m_pre, new)
    if cfg["guard"]:
        delta = np.where((new == neg_inf()) | (cfg["fused"] & np.isnan(delta)), f32(0), delta)
    return new, exp2_bf16(mul_q(delta, log2e_coeff(kind, cfg)))


def compute_p(kind, s, m, cfg):
    """P (bf16 values) and the bf16 row sum."""
    c = log2e_coeff(kind, cfg)
    br, qdq = cfg["block_row_dim"], cfg["enable_qdq"]
    if cfg["guard"]:
        m = np.where(m < -3.0e38, f32(0), m).astype(f32)
    p = hw_exp2_bf16(fma_q(s, c, neg_f32(fma_q(c, m, kMaxBias))[:, None]))
    pt = p.reshape(p.shape[0], -1, 64)
    acc = None
    for t in range(pt.shape[1]):
        p0, p1 = pt[:, t, :32], pt[:, t, 32:]
        if br == 1 and kind != "mx" and qdq != 2:
            e = add_q(p0, p1)  # (p0 + p1) + previous
            acc = e if acc is None else add_q(e, acc)
        else:
            acc = add_q(p0 if acc is None else add_q(p0, acc), p1)  # (p0 + previous) + p1
    if kind == "q16" and qdq == 2 and br >= 32:
        acc = round_float(acc, "bf16", Rnd.kHalfEven, kFtzIn)
    return p, round_float(vaddr_f32_reduce(acc), "bf16", Rnd.kHalfEven, kFtzIn)


def quant_p(kind, p, cfg):
    """P as the PV operand: bf16 values, or integers (QDQ mode 2), or mx fields."""
    if cfg["enable_qdq"] == 2:
        t = "u8" if kind == "u8" else "u16"
        return quant(p, cfg["p_c1"], f32(cfg["p_c0"] & 0xFFFF), t)
    if kind == "mx":
        return mx_encode(p, Rnd.kHalfEven)[0]
    return p


def v_operand(kind, vb, cfg):
    """V of one KV block as the PV engine sees it (bf16 values / ints / mx V^T fields)."""
    c = [f32(x) for x in cfg["matmul_pv_c"]]
    if kind == "bf16":
        if cfg["mat_v_transpose"] or cfg["block_row_dim"] == 1:
            return vb
        # transposed by an identity MMAC over 32 columns: its zero products spread NaN / inf
        out = [bf16_gemm(vb[:, c0:c0 + 32], np.eye(vb[:, c0:c0 + 32].shape[1], dtype=f32))
               for c0 in range(0, vb.shape[1], 32)]
        return round_float(np.concatenate(out, axis=1), "bf16", Rnd.kHalfEven, kFtzIn)
    if kind == "mx":
        vt_fields, vt_vals = vb
        if cfg["mat_v_transpose"]:
            return vt_fields
        # V transposed exactly and re-encoded along the KV axis
        return mx_encode(vt_vals, _rnd(cfg))[0]
    if cfg["enable_qdq"] == 2:
        return np.asarray(vb, I64)
    rnd = _rnd(cfg) if (kind == "u8" or cfg["mat_v_transpose"] == 2) else Rnd.kHalfAway
    return round_float(dequant(vb, c[1], c[0]), "bf16", rnd, kFtzIn)


def pv(kind, p, vd, cfg):
    """MatMul-PV of one KV block (fp32), before the O update."""
    c = [f32(x) for x in cfg["matmul_pv_c"]]
    if kind == "mx":
        (pm, pe), (vm, ve) = p, vd
        return mmac_chain_bfp16(None, pm, pe, vm, ve).view(f32)
    if kind == "q16" and cfg["enable_qdq"] == 2:
        return gemm16(p, vd, *c)
    if kind == "u8" and cfg["enable_qdq"] == 2:
        chunk = p.shape[1] if cfg["block_row_dim"] == 1 else cfg["tile_k"] * 64
        swapped = cfg["mat_v_transpose"] == 3  # V^T P^T: P gives the column sums
        out = None
        for i, k0 in enumerate(range(0, p.shape[1], chunk)):
            pc, vc = p[:, k0:k0 + chunk], vd[k0:k0 + chunk]
            sums = [(vc.sum(axis=0)[None, :], c[3]), (pc.sum(axis=1)[:, None], c[1])]
            (w_sum, cw), (a_sum, ca) = sums[::-1] if swapped else sums
            acc = mac_exact(pc @ vc, c[2], mac_exact(w_sum, cw, c[0] if i == 0 else f32(0)))
            acc = fma_q(ca, a_sum.astype(f32), acc)
            out = acc if out is None else add_q(acc, out)
        return out
    if cfg["block_row_dim"] == 1 and (kind == "bf16" or not cfg["mat_v_transpose"]):
        # GEMV: four MAC chains over the keys (i % 4), summed pairwise
        accs = []
        for ch in range(4):
            acc = np.zeros(vd.shape[1], f32)
            for i in range(ch, p.shape[1], 4):
                acc = fma_q(vd[i], p[0, i], acc)
            accs.append(acc)
        return add_q(add_q(accs[0], accs[1]), add_q(accs[2], accs[3]))[None, :]
    return bf16_gemm(p, vd)


def round_l(l, cfg):
    return round_float(l, "bf16", Rnd.kHalfEven if cfg["block_row_dim"] < 8 else _rnd(cfg), kFtzIn)


def rescale(kind, o, l, cfg):
    inv_l = hw_inv_f32(l)
    if cfg["guard_l"]:
        inv_l = np.where(l > 0, inv_l, f32(0)).astype(f32)  # an empty row gives 0
    if kind == "bf16":
        return f32_to_bf16(mul_q(o, inv_l[:, None]), _rnd(cfg), kFtzIn)
    if kind == "mx":
        val = mul_q(o, inv_l[:, None])
        if cfg["mat_v_transpose"] == 3:
            # swapped PV: O * inv(l) passes through bf16 before the encoding
            val = round_float(val, "bf16", _rnd(cfg), kFtzIn)
        return mx_encode(val, _rnd(cfg))[1]
    t = "u8" if kind == "u8" else ("i16" if cfg["signed"] else "u16")
    c0 = f32(wrap(int(cfg["ofm_c0"]), t))  # ofm_c0 holds the bits of an output-type value
    return quant(o, mul_q(cfg["ofm_c1"], inv_l)[:, None], c0, t, _rnd(cfg))


# ---- driver ------------------------------------------------------------------------

def masks_by_offset(kind, cfg):
    """Whether the integer QK MatMul hides a key by the offset of its sums (-inf for c0 + c3 *
    sum(K)) instead of adding -inf to the bf16 score: at Br 64, uint8 qdq 1 without a mask, and
    qdq 2 with a transposed V or an uint8 causal mask."""
    qdq, mt = cfg["enable_qdq"], cfg["mask_type"]
    if cfg["block_row_dim"] != 64 or mt not in (0, 1):
        return False
    return (kind == "u8" and qdq == 1 and mt == 0) or (
        qdq == 2 and (cfg["mat_v_transpose"] != 0 or (kind == "u8" and mt == 1)))


def flash_attention(kind, q, k, v, mask, cfg, state=None, final=True):
    """npu_flash_attention_<kind>. q / k / v [H][rows][d]: bf16 bits, integer codes (q16:
    cfg["signed"] for int16) or packed mxint8_ebs8 bytes (mat_v_transpose: [H][dv][N/8 * 9]);
    mask [Hm][N], [Hm][M][N] or [Hm][M][record] (mask_rank 1 / 2 / 3) or None. Returns
    [H][M][dv], or mx bytes [H][M][dv/8 * 9].
    state (bf16 only): fp32 arrays (m [H][M], l [H][M], o [H][M][dv]) the running state starts
    from, updated in place; then without final the result is None."""
    H, M, N = cfg["heads"], cfg["q_len"], cfg["kv_len"]
    br, bc = cfg["block_row_dim"], cfg["block_column_dim"]
    dv = cfg["v_head_dim"]
    use_mask = mask is not None and cfg["mask_type"] in (1, 2)
    # rows (and with a window, KV blocks) without a visible key
    guard_l = state is not None or is_band(cfg) or (use_mask and kind in ("bf16", "mx"))
    # the causal mask applied by the QK kernel itself
    fused = (cfg["mask_type"] in (1, 8) and not use_mask and br >= 8
             and cfg["m_granularity"] == br
             and (kind == "bf16" or (kind == "mx" and not cfg["enable_sliding_window"])))
    fp32_l = kind == "bf16" and br <= 8 and state is None
    offset_mask = masks_by_offset(kind, cfg)
    cfg = dict(cfg, state=state is not None, guard_l=guard_l, fused=fused, offset_mask=offset_mask,
               guard=guard_l or bool(cfg["enable_sliding_window"]))
    cfg["scale"] = bf16_to_f32(np.uint16(cfg["alpha_bf16"]))
    outs = []
    for h in range(H):
        if kind == "bf16":
            qh, kh, vh = bf16_to_f32(q[h]), bf16_to_f32(k[h]), bf16_to_f32(v[h])
        elif kind == "mx":
            qh, kh = bfp16_fields(q[h], M), bfp16_fields(k[h], N)
            if cfg["mat_v_transpose"]:
                vh = bfp16_fields(v[h], dv)
            else:
                vh = decode_bfp16(v[h]).reshape(N, dv)
        else:
            qh, kh, vh = (np.asarray(x[h], I64) for x in (q, k, v))
        mh = None
        if use_mask:
            mr = np.asarray(mask[h % cfg["mask_heads"]])
            if kind in ("bf16", "mx"):
                mh = bf16_to_f32(mr)
            else:
                mv = dequant(mr.astype(I64), cfg["mask_dequant_c0"], cfg["mask_dequant_c1"])
                mh = round_float(mv, "bf16", _mode_s(kind, cfg), kFtzIn)
        rows = []
        for sc in range(M // br):
            r0 = sc * br
            if kind == "mx":
                qb = (qh[0][r0:r0 + br], qh[1][r0:r0 + br])
            else:
                qb = qh[r0:r0 + br, :cfg["head_dim"]]
            begin, end, qpos = block_range(cfg, sc)
            if state is None:
                m = np.full(br, neg_inf(), f32)
                l = np.zeros(br, f32)
                o = np.zeros((br, dv), f32)
            else:
                m, l, o = (x[h, r0:r0 + br].copy() for x in state)
            for blk in range(begin, end):
                c0, c1 = blk * bc, (blk + 1) * bc
                if kind == "mx":
                    kb = (kh[0][c0:c1], kh[1][c0:c1])
                    if cfg["mat_v_transpose"]:
                        vb = ((vh[0][:, c0:c1], vh[1][:, c0 // 8:c1 // 8]), None)
                    else:
                        vb = (None, np.ascontiguousarray(vh[c0:c1].T))
                else:
                    kb, vb = kh[c0:c1, :cfg["head_dim"]], vh[c0:c1, :dv]
                s = scores(kind, qb, kb, cfg, offset_mask and offset_hidden(cfg, blk, qpos))
                s = masked_scores(kind, s, blk, qpos, r0, mh, cfg)
                m, emd = row_max(kind, s, m, cfg)
                p, rs = compute_p(kind, s, m, cfg)
                l = fma_q(emd, l, rs)
                if not fp32_l:
                    l = round_l(l, cfg)
                pvb = pv(kind, quant_p(kind, p, cfg), v_operand(kind, vb, cfg), cfg)[:, :dv]
                o = fma_q(o, emd[:, None], pvb)
            if fp32_l:
                l = round_l(l, cfg)
            if state is not None:
                for x, y in zip(state, (m, l, o)):
                    x[h, r0:r0 + br] = y
            if final:
                rows.append(rescale(kind, o, l, cfg))
        if final:
            outs.append(np.concatenate(rows, axis=0))
    return np.stack(outs) if final else None


def flash_attention_state_io(q, k, v, m, l, u, cfg, final):
    """npu_flash_attention_state_io on bf16 bits: m / l [H][M] and U [H][M][dv] in, returns
    (m, l, out) with out = O when final, else U."""
    st = tuple(np.array(bf16_to_f32(np.asarray(x, np.uint16)), f32) for x in (m, l, u))
    o = flash_attention("bf16", q, k, v, None, cfg, st, final)
    out = o if final else f32_to_bf16(st[2], _rnd(cfg), kFtzIn)
    return f32_to_bf16(st[0]), f32_to_bf16(st[1]), out


def flash_attention_state_cache(q, k, v, st, cfg, init, final):
    """npu_flash_attention_state_cache: st = (m, l, U) fp32 arrays kept across calls, reset by
    init; returns O (bf16 bits) when final, else None."""
    if init:
        st[0][:], st[1][:], st[2][:] = neg_inf(), 0, 0
    return flash_attention("bf16", q, k, v, None, cfg, st, final)
