// CuPy RawKernel. The launch has N thread blocks of exactly 32 threads.
// Each warp computes one causal output row and keeps only the running state.
extern "C" __global__ void causal32(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out) {
    int i = blockIdx.x;
    int lane = threadIdx.x;
    float qi = q[i * 32 + lane];
    float peak = -3.402823466e+38F;
    float norm = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j <= i; ++j) {
        int pos = j * 32 + lane;
        float score = qi * k[pos];
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            score += __shfl_xor_sync(0xffffffffu, score, delta);
        }
        score *= 0.1767766952966369f;
        float next_peak = fmaxf(peak, score);
        float alpha = expf(peak - next_peak);
        float w = expf(score - next_peak);
        norm = norm * alpha + w;
        acc = acc * alpha + w * v[pos];
        peak = next_peak;
    }
    out[i * 32 + lane] = acc / norm;
}
