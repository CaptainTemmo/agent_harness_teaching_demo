"""Optional Triton code, imported by the GPU CLI only."""
import triton
import triton.language as tl


@triton.jit
def causal32(Q, K, V, Out, length, BLOCK: tl.constexpr):
    # Single head of width 32, contiguous [N,32]. A program owns one Q tile.
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, 32)
    q_offsets = rows[:, None] * 32 + d[None, :]
    q = tl.load(Q + q_offsets, mask=rows[:, None] < length, other=0.)
    peak = tl.full((BLOCK,), -float("inf"), tl.float32)
    norm = tl.zeros((BLOCK,), tl.float32)
    acc = tl.zeros((BLOCK, 32), tl.float32)
    for begin in tl.range(0, (pid + 1) * BLOCK, BLOCK):
        cols = begin + tl.arange(0, BLOCK)
        offsets = cols[:, None] * 32 + d[None, :]
        k = tl.load(K + offsets, mask=cols[:, None] < length, other=0.)
        v = tl.load(V + offsets, mask=cols[:, None] < length, other=0.)
        logits = tl.dot(q, tl.trans(k), input_precision="ieee") * 0.1767766952966369
        valid = (cols[None, :] < length) & (cols[None, :] <= rows[:, None])
        logits = tl.where(valid, logits, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, axis=1))
        alpha = tl.exp(peak - new_peak)
        weights = tl.exp(logits - new_peak[:, None])
        norm = norm * alpha + tl.sum(weights, axis=1)
        acc = acc * alpha[:, None] + tl.dot(weights, v, input_precision="ieee")
        peak = new_peak
    tl.store(Out + q_offsets, acc / norm[:, None], mask=rows[:, None] < length)
