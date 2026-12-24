// The CPU attention primitives used by the model and the offline calibrator.
#pragma once

#include <algorithm>

#include "core/gemm.h"
#include "support/vmath.h"

namespace tfi::detail {

// Earlier positions' keys or values of one head for HeadAttention, rows of D: float32, or fp16 bit patterns (a KV
// cache kept in fp16, read as it is).
struct Prefix {
    const float* f = nullptr;
    const uint16_t* h = nullptr;
};

void scores_half(const float* q, int64_t rows, int64_t first, int64_t D, const uint16_t* k, float* probs, int64_t ld);
void apply_half(const float* probs, int64_t rows, int64_t first, int64_t ld, int64_t D, const uint16_t* v, float* out,
                int64_t ldo);

// Attention of n queries at positions first, first+1, ... over keys 0..first+n-1 for one head.
// Keys and values of positions before `first` come from (kp, vp), the rest from (kn, vn), all
// rows of D floats. `probs` (n rows, stride ld >= first + n) receives the attention pattern: each
// row is masked and softmaxed over the keys it may attend to (j <= its position, within the
// window); disallowed entries are exactly 0.
// Query rows per block on the CPU (TransformerModel::attend_into): the setting
// cpu.causal_block_rows (128).

struct HeadAttention {
    int64_t D;
    float scale, cap;  // cap 0 = no softcap
    float slope;       // ALiBi slope, 0 = none
    int64_t window;    // 0 = none

    void pattern(const float* q, int64_t n, int64_t first, Prefix kp, const float* kn, float* probs, int64_t ld) const {
        scores(q, n, first, n, kp, kn, probs, ld);
        for (int64_t r = 0; r < n; ++r) finish(probs + r * ld, first + r, first + n);
    }

    // Raw scores q . k of `rows` query rows (stride D) against keys 0..first-1 (kp) and the n_new keys
    // after them (kn) into probs (stride ld). Rows may be several heads' queries sharing these keys.
    void scores(const float* q, int64_t rows, int64_t first, int64_t n_new, Prefix kp, const float* kn, float* probs,
                int64_t ld) const {
        if (first && kp.h) scores_half(q, rows, first, D, kp.h, probs, ld);
        else if (first) detail::gemm(/*trans_b=*/true, rows, first, D, q, D, kp.f, D, probs, ld);
        detail::gemm(/*trans_b=*/true, rows, n_new, D, q, D, kn, D, probs + first, ld);
    }

    // One row of scores into attention weights for the query at position i, over keys 0..end-1: scaled,
    // softcapped, ALiBi'd (this->slope), masked to j <= i (and the window) and softmaxed; disallowed
    // entries exactly 0.
    void finish(float* rowp, int64_t i, int64_t end) const {
        const int64_t j0 = window ? std::max<int64_t>(0, i - window + 1) : 0;
        float* seg = rowp + j0;
        const int64_t m = i + 1 - j0;
        for (int64_t j = 0; j < m; ++j) seg[j] *= scale;
        if (cap)
            for (int64_t j = 0; j < m; ++j) seg[j] = cap * vm::tanh(seg[j] / cap);
        if (slope != 0.f)
            for (int64_t j = 0; j < m; ++j) seg[j] += -slope * static_cast<float>(i - j0 - j);
        vm::softmax(std::span(seg, m));
        std::fill(rowp, seg, 0.f);
        std::fill(rowp + i + 1, rowp + end, 0.f);
    }

    // out (n rows, stride ldo) = probs @ values.
    void apply(const float* probs, int64_t n, int64_t first, int64_t ld, Prefix vp, const float* vn, float* out,
               int64_t ldo) const {
        apply_rows(probs, n, first, n, ld, vp, vn, out, ldo);
    }

    // apply for `rows` rows of weights over keys 0..first-1 (vp) and the n_new after them (vn).
    void apply_rows(const float* probs, int64_t rows, int64_t first, int64_t n_new, int64_t ld, Prefix vp,
                    const float* vn, float* out, int64_t ldo) const {
        if (first && vp.h) apply_half(probs, rows, first, ld, D, vp.h, out, ldo);
        else if (first) detail::gemm(/*trans_b=*/false, rows, D, first, probs, ld, vp.f, D, out, ldo);
        detail::gemm(/*trans_b=*/false, rows, D, n_new, probs + first, ld, vn, D, out, ldo, /*accumulate=*/first > 0);
    }
};

}  // namespace tfi::detail
