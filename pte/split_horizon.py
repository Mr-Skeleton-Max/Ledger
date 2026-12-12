"""
Contractive-RoPE + Native LogN-Scaling Attention for Ledger (PTE):
  q = [q_cnt (D/2), q_pos_rope (D/2)],  k = [k_cnt (D/2), k_pos_rope (D/2)]
  scale_mb = scale * max(1.0, log2(max(cnt_mb, 2)) / log2(N_ref))   [Native Entropy-Invariant LogN!]
  s_ij = scale_mb * ( <q_cnt_i, k_cnt_j> + 2^{-max(i-j, 0) / tau_h} * <q_pos_i, k_pos_j> )

- ZERO test-time calibration, ZERO L_test hyperparameter, ZERO extra parameters, ZERO Oscillator, ZERO Conv!
- Works natively at Ledger's FIXED W=512!
"""
import math
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _crope_fwd(
    Q, K, V, IDX, NE, CNT, O, LSE, TAU,
    sqb, sql, sqh, sqd, skb, skl, skh, skd, sob, sol, soh, sod, sib, sinb, scb, scnb,
    H, L, scale, log2_nref, BLK: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, D2: tl.constexpr,
):
    mb = tl.program_id(0); bh = tl.program_id(1); b = bh // H; h = bh % H
    ref = mb * BLK; offs_m = ref + tl.arange(0, BLK)
    offs_c = tl.arange(0, D2); offs_p = D2 + tl.arange(0, D2); offs_d = tl.arange(0, D)
    qmask = offs_m < L

    cnt = tl.load(CNT + b * scb + mb * scnb); cnt_up = tl.cdiv(cnt, BN) * BN
    # Native per-block LogN entropy scaling: automatically 1.0 when cnt <= N_ref, log(cnt)/log(N_ref) when cnt > N_ref!
    logn = tl.maximum(1.0, tl.log2(tl.maximum(cnt.to(tl.float32), 2.0)) / log2_nref)
    sc_mb = scale * logn

    qb = b * sqb + h * sqh
    qc = tl.load(Q + qb + offs_m[:, None] * sql + offs_c[None, :] * sqd, mask=qmask[:, None], other=0.0)
    qp = tl.load(Q + qb + offs_m[:, None] * sql + offs_p[None, :] * sqd, mask=qmask[:, None], other=0.0)
    qcs = (qc.to(tl.float32) * (sc_mb * LOG2E)).to(tl.bfloat16)
    qps = (qp.to(tl.float32) * (sc_mb * LOG2E)).to(tl.bfloat16)

    kvb = b * skb + h * skh
    inv_tau = 1.0 / tl.load(TAU + h).to(tl.float32)
    m_i = tl.full([BLK], -float("inf"), tl.float32); l_i = tl.zeros([BLK], tl.float32)
    acc = tl.zeros([BLK, D], tl.float32)

    for jt in range(0, cnt_up, BN):
        o = jt + tl.arange(0, BN)
        idx = tl.load(IDX + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        nx = tl.load(NE + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        km = (o < cnt)[:, None]
        kc = tl.load(K + kvb + idx[:, None] * skl + offs_c[None, :] * skd, mask=km, other=0.0)
        kp = tl.load(K + kvb + idx[:, None] * skl + offs_p[None, :] * skd, mask=km, other=0.0)
        dt = tl.maximum((offs_m[:, None] - idx[None, :]).to(tl.float32), 0.0)
        w = tl.exp2(-dt * inv_tau)
        s = tl.dot(qcs, tl.trans(kc), out_dtype=tl.float32) + w * tl.dot(qps, tl.trans(kp), out_dtype=tl.float32)
        keep = (o[None, :] < cnt) & (idx[None, :] <= offs_m[:, None]) & (nx[None, :] > offs_m[:, None])
        s = tl.where(keep, s, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(s > -float("inf"), tl.exp2(s - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp2(m_i - m_ij), 1.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        vt = tl.load(V + kvb + idx[:, None] * skl + offs_d[None, :] * skd, mask=km, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt, out_dtype=tl.float32)
        m_i = m_ij

    l_safe = tl.where(l_i == 0, 1.0, l_i); acc = acc / l_safe[:, None]
    tl.store(O + b * sob + offs_m[:, None] * sol + h * soh + offs_d[None, :] * sod, acc.to(O.dtype.element_ty), mask=qmask[:, None])
    tl.store(LSE + bh * L + offs_m, tl.where(l_i == 0, 0.0, m_i / LOG2E + tl.log(l_safe)), mask=qmask)


@triton.jit
def _crope_delta(O, DO, DELTA, sob, sol, soh, sod, H, L, D: tl.constexpr, BLK: tl.constexpr):
    m = tl.program_id(0); bh = tl.program_id(1); b = bh // H; h = bh % H
    offs = m * BLK + tl.arange(0, BLK); offs_d = tl.arange(0, D); base = b * sob + h * soh
    o = tl.load(O + base + offs[:, None] * sol + offs_d[None, :] * sod, mask=offs[:, None] < L, other=0.0).to(tl.float32)
    do = tl.load(DO + base + offs[:, None] * sol + offs_d[None, :] * sod, mask=offs[:, None] < L, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * L + offs, tl.sum(o * do, 1), mask=offs < L)


@triton.jit
def _crope_dq(
    Q, K, V, DO, IDX, NE, CNT, LSE, DELTA, DQ, TAU,
    sqb, sql, sqh, sqd, skb, skl, skh, skd, sdb, sdl, sdh, sdd, sib, sinb, scb, scnb,
    H, L, scale, log2_nref, BLK: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, D2: tl.constexpr,
):
    mb = tl.program_id(0); bh = tl.program_id(1); b = bh // H; h = bh % H
    ref = mb * BLK; offs_m = ref + tl.arange(0, BLK)
    offs_c = tl.arange(0, D2); offs_p = D2 + tl.arange(0, D2); offs_d = tl.arange(0, D)
    qmask = offs_m < L

    cnt = tl.load(CNT + b * scb + mb * scnb); cnt_up = tl.cdiv(cnt, BN) * BN
    logn = tl.maximum(1.0, tl.log2(tl.maximum(cnt.to(tl.float32), 2.0)) / log2_nref)
    sc_mb = scale * logn

    qb = b * sqb + h * sqh
    qc = tl.load(Q + qb + offs_m[:, None] * sql + offs_c[None, :] * sqd, mask=qmask[:, None], other=0.0)
    qp = tl.load(Q + qb + offs_m[:, None] * sql + offs_p[None, :] * sqd, mask=qmask[:, None], other=0.0)
    qcs = (qc.to(tl.float32) * (sc_mb * LOG2E)).to(tl.bfloat16)
    qps = (qp.to(tl.float32) * (sc_mb * LOG2E)).to(tl.bfloat16)
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sdl + offs_d[None, :] * sdd, mask=qmask[:, None], other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=qmask, other=0.0) * LOG2E
    delta = tl.load(DELTA + bh * L + offs_m, mask=qmask, other=0.0)

    kvb = b * skb + h * skh
    inv_tau = 1.0 / tl.load(TAU + h).to(tl.float32)
    dqc = tl.zeros([BLK, D2], tl.float32); dqp = tl.zeros([BLK, D2], tl.float32)

    for jt in range(0, cnt_up, BN):
        o = jt + tl.arange(0, BN)
        idx = tl.load(IDX + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        nx = tl.load(NE + b * sib + mb * sinb + o, mask=o < cnt, other=0)
        km = (o < cnt)[:, None]
        kc = tl.load(K + kvb + idx[:, None] * skl + offs_c[None, :] * skd, mask=km, other=0.0)
        kp = tl.load(K + kvb + idx[:, None] * skl + offs_p[None, :] * skd, mask=km, other=0.0)
        dt = tl.maximum((offs_m[:, None] - idx[None, :]).to(tl.float32), 0.0)
        w = tl.exp2(-dt * inv_tau)
        s = tl.dot(qcs, tl.trans(kc), out_dtype=tl.float32) + w * tl.dot(qps, tl.trans(kp), out_dtype=tl.float32)
        keep = (o[None, :] < cnt) & (idx[None, :] <= offs_m[:, None]) & (nx[None, :] > offs_m[:, None])
        p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
        vt = tl.load(V + kvb + idx[:, None] * skl + offs_d[None, :] * skd, mask=km, other=0.0)
        dp = tl.dot(do, tl.trans(vt), out_dtype=tl.float32)
        ds_f = p * (dp - delta[:, None])
        dqc += tl.dot(ds_f.to(tl.bfloat16), kc, out_dtype=tl.float32)
        dqp += tl.dot((ds_f * w).to(tl.bfloat16), kp, out_dtype=tl.float32)

    tl.store(DQ + qb + offs_m[:, None] * sql + offs_c[None, :] * sqd, (dqc * sc_mb).to(DQ.dtype.element_ty), mask=qmask[:, None])
    tl.store(DQ + qb + offs_m[:, None] * sql + offs_p[None, :] * sqd, (dqp * sc_mb).to(DQ.dtype.element_ty), mask=qmask[:, None])


@triton.jit
def _crope_dkdv(
    Q, K, V, DO, NX, KIDX, QLO, QHI, CNT, LSE, DELTA, DK, DV, TAU,
    sqb, sql, sqh, sqd, skb, skl, skh, skd, sdb, sdl, sdh, sdd, sgb, sgl, sgh, sgd,
    sxb, sxl, shb, shn, scb, scnb, H, L, scale, log2_nref,
    BLK: tl.constexpr, BQ: tl.constexpr, D: tl.constexpr, D2: tl.constexpr,
):
    kb = tl.program_id(0); bh = tl.program_id(1); b = bh // H; h = bh % H
    lr = tl.arange(0, BLK); offs_c = tl.arange(0, D2); offs_p = D2 + tl.arange(0, D2); offs_d = tl.arange(0, D)
    kidx = tl.load(KIDX + b * sxb + (kb * BLK + lr) * sxl)
    kmask = kidx < L
    kvb = b * skb + h * skh
    kc = tl.load(K + kvb + kidx[:, None] * skl + offs_c[None, :] * skd, mask=kmask[:, None], other=0.0)
    kp = tl.load(K + kvb + kidx[:, None] * skl + offs_p[None, :] * skd, mask=kmask[:, None], other=0.0)
    v = tl.load(V + kvb + kidx[:, None] * skl + offs_d[None, :] * skd, mask=kmask[:, None], other=0.0)
    nx = tl.load(NX + b * L + kidx, mask=kmask, other=0)
    qlo = tl.load(QLO + b * shb + kb * shn); qhi = tl.load(QHI + b * shb + kb * shn)
    inv_tau = 1.0 / tl.load(TAU + h).to(tl.float32)

    dkc = tl.zeros([BLK, D2], tl.float32); dkp = tl.zeros([BLK, D2], tl.float32); dv_acc = tl.zeros([BLK, D], tl.float32)
    mb_lo = qlo // BQ; mb_hi = (qhi - 1) // BQ
    qb = b * sqb + h * sqh
    for mb in range(mb_lo, mb_hi + 1):
        offs_m = mb * BQ + tl.arange(0, BQ); qmask = offs_m < L
        cnt_mb = tl.load(CNT + b * scb + mb * scnb)
        logn = tl.maximum(1.0, tl.log2(tl.maximum(cnt_mb.to(tl.float32), 2.0)) / log2_nref)
        sc_mb = scale * logn
        qc = tl.load(Q + qb + offs_m[:, None] * sql + offs_c[None, :] * sqd, mask=qmask[:, None], other=0.0)
        qp = tl.load(Q + qb + offs_m[:, None] * sql + offs_p[None, :] * sqd, mask=qmask[:, None], other=0.0)
        qcs = (qc.to(tl.float32) * (sc_mb * LOG2E)).to(tl.bfloat16)
        qps = (qp.to(tl.float32) * (sc_mb * LOG2E)).to(tl.bfloat16)
        do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sdl + offs_d[None, :] * sdd, mask=qmask[:, None], other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=qmask, other=0.0) * LOG2E
        delta = tl.load(DELTA + bh * L + offs_m, mask=qmask, other=0.0)
        dt = tl.maximum((offs_m[None, :] - kidx[:, None]).to(tl.float32), 0.0)
        w = tl.exp2(-dt * inv_tau)
        st = tl.dot(kc, tl.trans(qcs), out_dtype=tl.float32) + w * tl.dot(kp, tl.trans(qps), out_dtype=tl.float32)
        keep = (kidx[:, None] <= offs_m[None, :]) & kmask[:, None] & (nx[:, None] > offs_m[None, :]) & qmask[None, :]
        pt = tl.where(keep, tl.exp2(st - lse[None, :]), 0.0)
        dv_acc += tl.dot(pt.to(tl.bfloat16), do, out_dtype=tl.float32)
        dpt = tl.dot(v, tl.trans(do), out_dtype=tl.float32)
        dst_f = pt * (dpt - delta[None, :])
        dkc += tl.dot(dst_f.to(tl.bfloat16), qcs, out_dtype=tl.float32)
        dkp += tl.dot((dst_f * w).to(tl.bfloat16), qps, out_dtype=tl.float32)

    gvb = b * sgb + h * sgh
    tl.store(DK + gvb + kidx[:, None] * sgl + offs_c[None, :] * sgd, (dkc / LOG2E).to(DK.dtype.element_ty), mask=kmask[:, None])
    tl.store(DK + gvb + kidx[:, None] * sgl + offs_p[None, :] * sgd, (dkp / LOG2E).to(DK.dtype.element_ty), mask=kmask[:, None])
    tl.store(DV + gvb + kidx[:, None] * sgl + offs_d[None, :] * sgd, dv_acc.to(DV.dtype.element_ty), mask=kmask[:, None])


class _ContractivePTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, scale, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, tau, log2_nref):
        B, L, H, D = q.shape
        D2 = D // 2
        BLK = 64; BN = 64
        o = torch.empty_like(q)
        lse = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
        NB = (L + BLK - 1) // BLK
        _crope_fwd[(NB, B * H)](
            q, k, v, idx, ne, cnt, o, lse, tau,
            *q.stride(), *k.stride(), *o.stride(),
            idx.stride(0), idx.stride(1), cnt.stride(0), cnt.stride(1),
            H, L, scale, log2_nref, BLK=BLK, BN=BN, D=D, D2=D2, num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q, k, v, o, lse, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, tau)
        ctx.scale = scale
        ctx.log2_nref = log2_nref
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, idx, ne, cnt, nocc_x, kidx, kqlo, kqhi, tau = ctx.saved_tensors
        do = do.contiguous()
        B, L, H, D = q.shape
        D2 = D // 2
        BLK = 64; BN = 64; BQ = 64
        delta = torch.empty((B * H, L), device=q.device, dtype=torch.float32)
        NB = (L + BLK - 1) // BLK
        _crope_delta[(NB, B * H)](o, do, delta, *o.stride(), H, L, D=D, BLK=BLK, num_warps=4)
        dq = torch.empty_like(q)
        _crope_dq[(NB, B * H)](
            q, k, v, do, idx, ne, cnt, lse, delta, dq, tau,
            *q.stride(), *k.stride(), *do.stride(),
            idx.stride(0), idx.stride(1), cnt.stride(0), cnt.stride(1),
            H, L, ctx.scale, ctx.log2_nref, BLK=BLK, BN=BN, D=D, D2=D2, num_warps=4, num_stages=2,
        )
        dk = torch.empty_like(k); dv = torch.empty_like(v)
        NBK = kidx.shape[1] // BLK
        _crope_dkdv[(NBK, B * H)](
            q, k, v, do, nocc_x, kidx, kqlo, kqhi, cnt, lse, delta, dk, dv, tau,
            *q.stride(), *k.stride(), *do.stride(), *dk.stride(),
            kidx.stride(0), kidx.stride(1), kqlo.stride(0), kqlo.stride(1),
            cnt.stride(0), cnt.stride(1), H, L, ctx.scale, ctx.log2_nref,
            BLK=BLK, BQ=BQ, D=D, D2=D2, num_warps=4, num_stages=2,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None


def contractive_pte_attention(q, k, v, scale, index, tau, n_ref=2048.0):
    return _ContractivePTEFn.apply(
        q, k, v, scale, index.idx, index.ne, index.cnt,
        index.nocc_x, index.kidx, index.qlo, index.qhi, tau.float().contiguous(), math.log2(n_ref)
    )


if __name__ == "__main__":
    # Exact parity check WITH active LogN (n_ref=32.0 so LogN > 1.0 on L=256!)
    import sys; sys.path.insert(0, "/root/FreqDomainLab")
    from pte.visibility import expiry, nocc_x, dense_reference
    from pte.kernel import Index

    torch.manual_seed(0)
    B, L, H, D = 2, 256, 4, 128
    ids = torch.randint(0, 80, (B, L), device="cuda")
    e = expiry(ids, 64)
    idx = Index(nocc_x(e), cuda=False)
    vis = dense_reference(ids, 64)
    tau = torch.tensor([16.0, 32.0, 64.0, 128.0], device="cuda", dtype=torch.float32)
    n_ref = 32.0

    q = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    sc = 1.0 / math.sqrt(D)

    o_tri = contractive_pte_attention(q, k, v, sc, idx, tau, n_ref=n_ref)
    (o_tri * do).sum().backward()
    dq_tri, dk_tri, dv_tri = q.grad.clone(), k.grad.clone(), v.grad.clone()

    # Exact fp32 dense reference with per-block LogN(cnt_mb)
    q2 = q.detach().float().requires_grad_(True)
    k2 = k.detach().float().requires_grad_(True)
    v2 = v.detach().float().requires_grad_(True)
    qc, qp = q2.chunk(2, dim=-1); kc, kp = k2.chunk(2, dim=-1)
    dt = (torch.arange(L, device="cuda")[:, None] - torch.arange(L, device="cuda")[None, :]).float().clamp(min=0)
    w = torch.pow(2.0, -dt[None, None, :, :] / tau[None, :, None, None])
    cnt_per_q = idx.cnt.repeat_interleave(64, dim=1)[:, :L].float().clamp(min=2.0)  # [B, L]
    logn = (torch.log2(cnt_per_q) / math.log2(n_ref)).clamp(min=1.0)[:, None, :, None]  # [B, 1, L, 1]
    sc_c = torch.einsum("bihd,bjhd->bhij", qc, kc)
    sc_p = torch.einsum("bihd,bjhd->bhij", qp, kp) * w
    s = (sc_c + sc_p) * sc * logn
    s = s.masked_fill(~vis[:, None, :, :], -1e9)
    p = torch.softmax(s, dim=-1)
    o_ref = torch.einsum("bhij,bjhd->bihd", p, v2)
    (o_ref * do.float()).sum().backward()

    print(f"NATIVE LogN PARITY CHECK (bf16 Triton vs fp32 Dense, logn max={logn.max().item():.2f}):")
    print(f"  out rel = {(o_tri.float() - o_ref).norm().item() / o_ref.norm().item():.5f}")
    print(f"  dq  rel = {(dq_tri.float() - q2.grad).norm().item() / q2.grad.norm().item():.5f}")
    print(f"  dk  rel = {(dk_tri.float() - k2.grad).norm().item() / k2.grad.norm().item():.5f}")
    print(f"  dv  rel = {(dv_tri.float() - v2.grad).norm().item() / v2.grad.norm().item():.5f}")
