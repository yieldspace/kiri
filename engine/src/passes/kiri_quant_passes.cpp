#include "kiri_quant_passes.hpp"

#include "../kiri_pgo.hpp"
#include "../kiri_solver.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(KIRI_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#elif defined(KIRI_USE_CBLAS)
#include <cblas.h>
#if defined(KIRI_USE_LAPACK)
extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dtrtri_(const char* uplo, const char* diag, const int* n, double* a, const int* lda, int* info);
}
#endif
#endif

namespace kiri::compiler {

namespace {

// =========================================================================
// BLAS / Cache-Blocked DGEMM Helper (Row-Major)
// =========================================================================

void fast_dgemm(
    bool transA,
    bool transB,
    int M,
    int N,
    int K,
    double alpha,
    const double* A,
    int lda,
    const double* B,
    int ldb,
    double beta,
    double* C,
    int ldc
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        if (beta == 0.0) {
            for (int i = 0; i < M; ++i) std::fill_n(C + static_cast<size_t>(i) * ldc, N, 0.0);
        } else if (beta != 1.0) {
            for (int i = 0; i < M; ++i) {
                double* cr = C + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < N; ++j) cr[j] *= beta;
            }
        }
        return;
    }
#if defined(KIRI_USE_ACCELERATE) || defined(KIRI_USE_CBLAS)
    cblas_dgemm(
        CblasRowMajor,
        transA ? CblasTrans : CblasNoTrans,
        transB ? CblasTrans : CblasNoTrans,
        M, N, K,
        alpha, A, lda, B, ldb,
        beta, C, ldc
    );
#else
    if (beta == 0.0) {
        for (int i = 0; i < M; ++i) std::fill_n(C + static_cast<size_t>(i) * ldc, N, 0.0);
    } else if (beta != 1.0) {
        for (int i = 0; i < M; ++i) {
            double* cr = C + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < N; ++j) cr[j] *= beta;
        }
    }
    constexpr int BM = 64, BK = 64;
    for (int i0 = 0; i0 < M; i0 += BM) {
        const int i1 = std::min(M, i0 + BM);
        for (int k0 = 0; k0 < K; k0 += BK) {
            const int k1 = std::min(K, k0 + BK);
            for (int i = i0; i < i1; ++i) {
                double* cr = C + static_cast<size_t>(i) * ldc;
                for (int k = k0; k < k1; ++k) {
                    const double a = alpha * (transA ? A[static_cast<size_t>(k) * lda + i]
                                                     : A[static_cast<size_t>(i) * lda + k]);
                    if (a == 0.0) continue;
                    if (!transB) {
                        const double* br = B + static_cast<size_t>(k) * ldb;
                        for (int j = 0; j < N; ++j) cr[j] += a * br[j];
                    } else {
                        for (int j = 0; j < N; ++j) {
                            cr[j] += a * B[static_cast<size_t>(j) * ldb + k];
                        }
                    }
                }
            }
        }
    }
#endif
}

// =========================================================================
// Glob Matching & String Helpers
// =========================================================================

bool glob_match(std::string_view pat, std::string_view text) {
    size_t pi = 0, ti = 0, star_p = std::string_view::npos, star_t = 0;
    while (ti < text.size()) {
        if (pi < pat.size() && (pat[pi] == '?' || pat[pi] == text[ti])) {
            ++pi; ++ti;
        } else if (pi < pat.size() && pat[pi] == '*') {
            star_p = pi++;
            star_t = ti;
        } else if (star_p != std::string_view::npos) {
            pi = star_p + 1;
            ti = ++star_t;
        } else {
            return false;
        }
    }
    while (pi < pat.size() && pat[pi] == '*') ++pi;
    return pi == pat.size();
}

std::vector<std::string> split_list(std::string_view s, char sep = ',') {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t pos = s.find(sep, start);
        std::string_view tok = (pos == std::string_view::npos) ? s.substr(start) : s.substr(start, pos - start);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (!tok.empty()) out.emplace_back(tok);
        if (pos == std::string_view::npos) break;
        start = pos + 1;
    }
    return out;
}

bool is_protected(std::string_view wkey, const std::vector<std::string>& globs) {
    if (globs.empty()) return false;
    std::string_view mod_key = wkey;
    if (auto p = wkey.rfind(".weight"); p != std::string_view::npos) {
        mod_key = wkey.substr(0, p);
    }
    for (const auto& g : globs) {
        if (glob_match(g, wkey) || glob_match(g, mod_key)) return true;
    }
    return false;
}

double eval_act(std::string_view op, double x) {
    if (op == "silu") return x / (1.0 + std::exp(-x));
    if (op == "relu") return x > 0.0 ? x : 0.0;
    if (op == "gelu") return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475244));
    if (op == "gelu_tanh") {
        constexpr double c = 0.79788456080286535588;
        return 0.5 * x * (1.0 + std::tanh(c * (x + 0.044715 * x * x * x)));
    }
    return x;
}

bool is_pointwise_act(std::string_view op) {
    return op == "silu" || op == "relu" || op == "gelu" || op == "gelu_tanh";
}

// =========================================================================
// Deterministic FWHT Transform (Exact match with kiri-runtime)
// =========================================================================

int choose_fwht_block_size(int K, int requested = 128) {
    if (requested >= 16 && requested <= 1024 && !(requested & (requested - 1)) && (K % requested) == 0) {
        return requested;
    }
    for (int bs : {128, 64, 32, 16, 256, 512, 1024}) {
        if (K >= bs && (K % bs) == 0) return bs;
    }
    return 0;
}

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<int8_t> make_fwht_signs(int K, uint64_t seed) {
    std::vector<int8_t> signs(static_cast<size_t>(K));
    uint64_t state = seed ? seed : 0x517cc1b727220a95ULL;
    for (int i = 0; i < K; ++i) {
        signs[static_cast<size_t>(i)] = (splitmix64(state) & 1ULL) ? int8_t(1) : int8_t(-1);
    }
    return signs;
}

void fwht_inplace_f64(double* buf, int n) {
    for (int h = 1; h < n; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = i; j < i + h; ++j) {
                double u = buf[j];
                double v = buf[j + h];
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
        }
    }
}

void fwht_rotate_row_f64(double* row, int K, const int8_t* signs, int block_size) {
    const double inv_sq = 1.0 / std::sqrt(static_cast<double>(block_size));
    const int n_blk = K / block_size;
    for (int b = 0; b < n_blk; ++b) {
        double* p = row + b * block_size;
        for (int i = 0; i < block_size; ++i) p[i] *= static_cast<double>(signs[b * block_size + i]);
        fwht_inplace_f64(p, block_size);
        for (int i = 0; i < block_size; ++i) p[i] *= inv_sq;
    }
}

void fwht_unrotate_row_f64(double* row, int K, const int8_t* signs, int block_size) {
    const double inv_sq = 1.0 / std::sqrt(static_cast<double>(block_size));
    const int n_blk = K / block_size;
    for (int b = 0; b < n_blk; ++b) {
        double* p = row + b * block_size;
        fwht_inplace_f64(p, block_size);
        for (int i = 0; i < block_size; ++i) p[i] *= static_cast<double>(signs[b * block_size + i]) * inv_sq;
    }
}

// Symmetric Jacobi eigendecomposition of small p x p matrix A (eigenvalues desc).
void jacobi_eigen_symmetric_desc(
    std::vector<double> A,
    int p,
    std::vector<double>& evals,
    std::vector<double>& evecs // column-major: col j = eigenvector j, stored as evecs[row*p + j]
) {
    evecs.assign(static_cast<size_t>(p) * p, 0.0);
    for (int i = 0; i < p; ++i) evecs[static_cast<size_t>(i) * p + i] = 1.0;
    const int max_sweeps = 64;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        double max_off = 0.0;
        for (int i = 0; i < p; ++i) {
            for (int j = i + 1; j < p; ++j) {
                double aij = A[static_cast<size_t>(i) * p + j];
                if (std::abs(aij) > max_off) max_off = std::abs(aij);
                if (std::abs(aij) < 1e-14) continue;
                double aii = A[static_cast<size_t>(i) * p + i];
                double ajj = A[static_cast<size_t>(j) * p + j];
                double tau = (ajj - aii) / (2.0 * aij);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[static_cast<size_t>(i) * p + i] = aii - t * aij;
                A[static_cast<size_t>(j) * p + j] = ajj + t * aij;
                A[static_cast<size_t>(i) * p + j] = 0.0;
                A[static_cast<size_t>(j) * p + i] = 0.0;
                for (int k = 0; k < p; ++k) {
                    if (k == i || k == j) continue;
                    double aki = A[static_cast<size_t>(k) * p + i];
                    double akj = A[static_cast<size_t>(k) * p + j];
                    A[static_cast<size_t>(k) * p + i] = c * aki - s * akj;
                    A[static_cast<size_t>(i) * p + k] = A[static_cast<size_t>(k) * p + i];
                    A[static_cast<size_t>(k) * p + j] = s * aki + c * akj;
                    A[static_cast<size_t>(j) * p + k] = A[static_cast<size_t>(k) * p + j];
                }
                for (int k = 0; k < p; ++k) {
                    double vki = evecs[static_cast<size_t>(k) * p + i];
                    double vkj = evecs[static_cast<size_t>(k) * p + j];
                    evecs[static_cast<size_t>(k) * p + i] = c * vki - s * vkj;
                    evecs[static_cast<size_t>(k) * p + j] = s * vki + c * vkj;
                }
            }
        }
        if (max_off < 1e-12) break;
    }
    std::vector<int> order(static_cast<size_t>(p));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return A[static_cast<size_t>(a) * p + a] > A[static_cast<size_t>(b) * p + b];
    });
    evals.resize(static_cast<size_t>(p));
    std::vector<double> sorted_v(static_cast<size_t>(p) * p, 0.0);
    for (int j = 0; j < p; ++j) {
        int oj = order[static_cast<size_t>(j)];
        evals[static_cast<size_t>(j)] = std::max(0.0, A[static_cast<size_t>(oj) * p + oj]);
        for (int i = 0; i < p; ++i) {
            sorted_v[static_cast<size_t>(i) * p + j] = evecs[static_cast<size_t>(i) * p + oj];
        }
    }
    evecs.swap(sorted_v);
}

// Orthonormalize columns of N x p matrix Y via two-pass modified Gram-Schmidt.
void mgs_orthonormalize(std::vector<double>& Q, int N, int p) {
    for (int j = 0; j < p; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
                double dot = 0.0;
                for (int i = 0; i < N; ++i) {
                    dot += Q[static_cast<size_t>(i) * p + k] * Q[static_cast<size_t>(i) * p + j];
                }
                for (int i = 0; i < N; ++i) {
                    Q[static_cast<size_t>(i) * p + j] -= dot * Q[static_cast<size_t>(i) * p + k];
                }
            }
        }
        double norm2 = 0.0;
        for (int i = 0; i < N; ++i) {
            double v = Q[static_cast<size_t>(i) * p + j];
            norm2 += v * v;
        }
        double norm = std::sqrt(norm2);
        if (norm > 1e-12) {
            double inv = 1.0 / norm;
            for (int i = 0; i < N; ++i) Q[static_cast<size_t>(i) * p + j] *= inv;
        } else {
            for (int i = 0; i < N; ++i) Q[static_cast<size_t>(i) * p + j] = 0.0;
        }
    }
}

// Deterministic randomized Rank-R SVD residual factorization: E ~= U * V
// Returns U: [N, R], V: [R, K] with balanced singular-value scaling sqrt(S).
void fit_low_rank_residual(
    const std::vector<double>& E,
    int N,
    int K,
    int rank,
    uint64_t seed,
    std::vector<double>& U_out,
    std::vector<double>& V_out
) {
    const int R = std::min({rank, N, K});
    const int p = std::min({N, K, R + 8});
    U_out.assign(static_cast<size_t>(N) * R, 0.0);
    V_out.assign(static_cast<size_t>(R) * K, 0.0);
    if (R <= 0 || p <= 0) return;

    // Seeded Rademacher/uniform sketch Omega: [K, p]
    uint64_t rng = seed ^ 0xd1b54a32d192ed03ULL;
    std::vector<double> Omega(static_cast<size_t>(K) * p);
    for (size_t i = 0; i < Omega.size(); ++i) {
        double u = static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        Omega[i] = u * 2.0 - 1.0;
    }

    // Q = E * Omega  ([N, p])
    std::vector<double> Q(static_cast<size_t>(N) * p, 0.0);
    fast_dgemm(false, false, N, p, K, 1.0, E.data(), K, Omega.data(), p, 0.0, Q.data(), p);
    mgs_orthonormalize(Q, N, p);

    // 2 subspace power iterations: B = Q^T * E ([p, K]), Q = E * B^T ([N, p])
    std::vector<double> B(static_cast<size_t>(p) * K, 0.0);
    for (int it = 0; it < 2; ++it) {
        fast_dgemm(true, false, p, K, N, 1.0, Q.data(), p, E.data(), K, 0.0, B.data(), K);
        fast_dgemm(false, true, N, p, K, 1.0, E.data(), K, B.data(), K, 0.0, Q.data(), p);
        mgs_orthonormalize(Q, N, p);
    }

    // Final B = Q^T * E ([p, K])
    fast_dgemm(true, false, p, K, N, 1.0, Q.data(), p, E.data(), K, 0.0, B.data(), K);

    // Gram G = B * B^T ([p, p])
    std::vector<double> G(static_cast<size_t>(p) * p, 0.0);
    fast_dgemm(false, true, p, p, K, 1.0, B.data(), K, B.data(), K, 0.0, G.data(), p);

    std::vector<double> evals, W_eig;
    jacobi_eigen_symmetric_desc(std::move(G), p, evals, W_eig);

    // Top-R balanced factors:
    //   U_out[:, r] = (Q * w_r) * s_r^{1/2}
    //   V_out[r, :] = (w_r^T * B) / s_r^{1/2}
    for (int r = 0; r < R; ++r) {
        double ev = evals[static_cast<size_t>(r)];
        double sigma = std::sqrt(std::max(0.0, ev));
        if (sigma < 1e-12) continue;
        double sqrt_s = std::sqrt(sigma);
        double inv_sqrt_s = 1.0 / sqrt_s;
        for (int i = 0; i < N; ++i) {
            const double* qi = Q.data() + static_cast<size_t>(i) * p;
            double u_val = 0.0;
            for (int j = 0; j < p; ++j) u_val += qi[j] * W_eig[static_cast<size_t>(j) * p + r];
            U_out[static_cast<size_t>(i) * R + r] = u_val * sqrt_s;
        }
        double* vr = V_out.data() + static_cast<size_t>(r) * K;
        for (int j = 0; j < p; ++j) {
            double wrj = W_eig[static_cast<size_t>(j) * p + r] * inv_sqrt_s;
            if (wrj == 0.0) continue;
            const double* bj = B.data() + static_cast<size_t>(j) * K;
            for (int k = 0; k < K; ++k) vr[k] += wrj * bj[k];
        }
    }
}

void quantize_row_i8_f16(
    const std::vector<double>& M,
    int rows,
    int cols,
    std::vector<int8_t>& q_out,
    std::vector<double>& s_out,
    std::vector<double>& M_hat
) {
    q_out.assign(static_cast<size_t>(rows) * cols, 0);
    s_out.assign(static_cast<size_t>(rows), 1.0);
    M_hat.assign(static_cast<size_t>(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r) * cols;
        double amax = 0.0;
        for (int c = 0; c < cols; ++c) amax = std::max(amax, std::abs(M[off + c]));
        double s = (amax > 0.0) ? (amax / 127.0) : 1.0;
        double s_f16 = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(s))));
        if (!(s_f16 > 0.0)) s_f16 = 1e-6;
        s_out[static_cast<size_t>(r)] = s_f16;
        for (int c = 0; c < cols; ++c) {
            int qi = std::clamp(static_cast<int>(std::round(M[off + c] / s_f16)), -127, 127);
            q_out[off + c] = static_cast<int8_t>(qi);
            M_hat[off + c] = static_cast<double>(qi) * s_f16;
        }
    }
}

void fwht_rotate_hessian_f64(std::vector<double>& H, int K, const int8_t* signs, int block_size) {
    // R = (1/sqrt(B)) H_B diag(s), so H_rot = R H R^T.
    // Row transform: for each row r of H, apply r <- r R^T (same transform!)
    for (int r = 0; r < K; ++r) {
        fwht_rotate_row_f64(H.data() + static_cast<size_t>(r) * K, K, signs, block_size);
    }
    // Column transform: for each col c of H, extract, apply R, store back
    std::vector<double> col(static_cast<size_t>(K));
    for (int c = 0; c < K; ++c) {
        for (int r = 0; r < K; ++r) col[static_cast<size_t>(r)] = H[static_cast<size_t>(r) * K + c];
        fwht_rotate_row_f64(col.data(), K, signs, block_size);
        for (int r = 0; r < K; ++r) H[static_cast<size_t>(r) * K + c] = col[static_cast<size_t>(r)];
    }
}

// =========================================================================
// Linear Algebra: Cholesky Factor of H^{-1} (H^{-1} = U^T U, U upper tri)
// =========================================================================

// Computes lower Cholesky L of SPD matrix A (A = L L^T), returns false if not SPD.
// Cache-blocked BLAS-3 lower Cholesky L of SPD matrix A (A = L L^T), returns false if not SPD.
// Uses 64x64 panel factorization + `fast_dgemm` Schur complement update (zero LAPACK symbol collisions).
bool cholesky_lower(const std::vector<double>& A, int n, std::vector<double>& L) {
    L.assign(static_cast<size_t>(n) * n, 0.0);
    if (n <= 0) return true;
    constexpr int NB = 64;

    if (n <= NB) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = A[static_cast<size_t>(i) * n + j];
                for (int k = 0; k < j; ++k) {
                    sum -= L[static_cast<size_t>(i) * n + k] * L[static_cast<size_t>(j) * n + k];
                }
                if (i == j) {
                    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                    L[static_cast<size_t>(i) * n + j] = std::sqrt(sum);
                } else {
                    L[static_cast<size_t>(i) * n + j] = sum / L[static_cast<size_t>(j) * n + j];
                }
            }
        }
        return true;
    }

    // Copy lower triangle of A into L so we can update in-place via BLAS-3 DGEMM
    for (int i = 0; i < n; ++i) {
        std::memcpy(L.data() + static_cast<size_t>(i) * n, A.data() + static_cast<size_t>(i) * n, static_cast<size_t>(i + 1) * sizeof(double));
    }

    for (int j0 = 0; j0 < n; j0 += NB) {
        const int jb = std::min(NB, n - j0);

        // 1. Update diagonal panel L[j0:j0+jb, j0:j0+jb] -= L[j0:j0+jb, 0:j0] @ L[j0:j0+jb, 0:j0]^T
        if (j0 > 0) {
            fast_dgemm(
                false, true, jb, jb, j0,
                -1.0, L.data() + static_cast<size_t>(j0) * n, n,
                L.data() + static_cast<size_t>(j0) * n, n,
                1.0, L.data() + static_cast<size_t>(j0) * n + j0, n
            );
        }

        // 2. Factor diagonal panel jb x jb
        for (int i = 0; i < jb; ++i) {
            double* li = L.data() + static_cast<size_t>(j0 + i) * n + j0;
            for (int j = 0; j <= i; ++j) {
                double* lj = L.data() + static_cast<size_t>(j0 + j) * n + j0;
                double sum = li[j];
                for (int k = 0; k < j; ++k) sum -= li[k] * lj[k];
                if (i == j) {
                    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                    li[j] = std::sqrt(sum);
                } else {
                    li[j] = sum / lj[j];
                }
            }
            for (int j = i + 1; j < jb; ++j) li[j] = 0.0;
        }

        const int rem = n - (j0 + jb);
        if (rem > 0) {
            // 3. Update sub-diagonal panel L[j0+jb:n, j0:j0+jb] -= L[j0+jb:n, 0:j0] @ L[j0:j0+jb, 0:j0]^T
            if (j0 > 0) {
                fast_dgemm(
                    false, true, rem, jb, j0,
                    -1.0, L.data() + static_cast<size_t>(j0 + jb) * n, n,
                    L.data() + static_cast<size_t>(j0) * n, n,
                    1.0, L.data() + static_cast<size_t>(j0 + jb) * n + j0, n
                );
            }
            // 4. Triangular solve L[j0+jb:n, j0:j0+jb] <- L[j0+jb:n, j0:j0+jb] @ L_diag^{-T}
            for (int i = j0 + jb; i < n; ++i) {
                double* li = L.data() + static_cast<size_t>(i) * n + j0;
                for (int j = 0; j < jb; ++j) {
                    const double* lj = L.data() + static_cast<size_t>(j0 + j) * n + j0;
                    double sum = li[j];
                    for (int k = 0; k < j; ++k) sum -= li[k] * lj[k];
                    li[j] = sum / lj[j];
                }
            }
        }
    }
    return true;
}

// Cache-blocked BLAS-3 lower-triangular inverse: Linv = L^{-1} (L lower-triangular, non-singular).
void invert_lower_triangular(const std::vector<double>& L, int n, std::vector<double>& Linv) {
    Linv.assign(static_cast<size_t>(n) * n, 0.0);
    if (n <= 0) return;
    constexpr int NB = 64;

    // 1. Invert each diagonal NB x NB block
    for (int b0 = 0; b0 < n; b0 += NB) {
        const int bs = std::min(NB, n - b0);
        for (int i = 0; i < bs; ++i) {
            const double diag = L[static_cast<size_t>(b0 + i) * n + (b0 + i)];
            Linv[static_cast<size_t>(b0 + i) * n + (b0 + i)] = 1.0 / diag;
            for (int j = 0; j < i; ++j) {
                double s = 0.0;
                for (int k = j; k < i; ++k) {
                    s += L[static_cast<size_t>(b0 + i) * n + (b0 + k)] *
                         Linv[static_cast<size_t>(b0 + k) * n + (b0 + j)];
                }
                Linv[static_cast<size_t>(b0 + i) * n + (b0 + j)] = -s / diag;
            }
        }
    }

    // 2. Compute off-diagonal blocks row-panel by row-panel via BLAS-3 DGEMM:
    //    Linv[i0:i1, 0:i0] = -Linv[i0:i1, i0:i1] @ (L[i0:i1, 0:i0] @ Linv[0:i0, 0:i0])
    std::vector<double> tmp;
    for (int i0 = NB; i0 < n; i0 += NB) {
        const int ib = std::min(NB, n - i0);
        tmp.assign(static_cast<size_t>(ib) * i0, 0.0);
        fast_dgemm(
            false, false, ib, i0, i0,
            1.0, L.data() + static_cast<size_t>(i0) * n, n,
            Linv.data(), n,
            0.0, tmp.data(), i0
        );
        fast_dgemm(
            false, false, ib, i0, ib,
            -1.0, Linv.data() + static_cast<size_t>(i0) * n + i0, n,
            tmp.data(), i0,
            0.0, Linv.data() + static_cast<size_t>(i0) * n, n
        );
    }
}

// Computes upper Cholesky U such that (H + damp*I)^{-1} = U^T U (standard GPTQ layout).
// Uses the single-Cholesky flip identity: P (H + damp*I) P = L_r L_r^T => U = P L_r^{-1} P.
bool compute_gptq_hinv_upper(
    const std::vector<double>& H,
    int K,
    double damp_ratio,
    std::vector<double>& U
) {
    if (static_cast<int64_t>(H.size()) != static_cast<int64_t>(K) * K || K <= 0) return false;
    double mean_diag = 0.0;
    for (int i = 0; i < K; ++i) mean_diag += H[static_cast<size_t>(i) * K + i];
    mean_diag = std::max(mean_diag / static_cast<double>(K), 1e-8);

    std::vector<double> A_rev(static_cast<size_t>(K) * K, 0.0);
    std::vector<double> Linv_rev;
    double damp = damp_ratio * mean_diag;
    bool ok = false;

    for (int attempt = 0; attempt < 6; ++attempt) {
        for (int i = 0; i < K; ++i) {
            const int ri = K - 1 - i;
            for (int j = 0; j <= i; ++j) {
                const int rj = K - 1 - j;
                double v = 0.5 * (H[static_cast<size_t>(ri) * K + rj] + H[static_cast<size_t>(rj) * K + ri]);
                if (i == j) v += damp;
                A_rev[static_cast<size_t>(i) * K + j] = v;
                A_rev[static_cast<size_t>(j) * K + i] = v;
            }
        }
        std::vector<double> L;
        if (cholesky_lower(A_rev, K, L)) {
            invert_lower_triangular(L, K, Linv_rev);
            ok = true;
            break;
        }
        damp *= 10.0;
    }
    if (!ok) return false;

    // Unflip lower-triangular L_r^{-1} into upper-triangular U: U[i, j] = Linv_rev[K-1-i, K-1-j]
    U.assign(static_cast<size_t>(K) * K, 0.0);
    for (int i = 0; i < K; ++i) {
        const int ri = K - 1 - i;
        const double* lrow = Linv_rev.data() + static_cast<size_t>(ri) * K;
        double* urow = U.data() + static_cast<size_t>(i) * K;
        for (int j = i; j < K; ++j) {
            urow[j] = lrow[K - 1 - j];
        }
    }
    return true;
}

// Compute Hessian-weighted distortion tr((W - What) H (W - What)^T) using BLAS DGEMM.
double compute_weighted_distortion(
    const std::vector<double>& W_orig,
    const std::vector<double>& W_hat,
    int N,
    int K,
    const std::vector<double>* H
) {
    if (!H || static_cast<int64_t>(H->size()) != static_cast<int64_t>(K) * K) {
        double dist = 0.0;
        for (size_t i = 0; i < W_orig.size(); ++i) {
            double d = W_orig[i] - W_hat[i];
            dist += d * d;
        }
        return dist;
    }
    std::vector<double> E(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < E.size(); ++i) E[i] = W_orig[i] - W_hat[i];
    std::vector<double> EH(static_cast<size_t>(N) * K, 0.0);
    fast_dgemm(false, false, N, K, K, 1.0, E.data(), K, H->data(), K, 0.0, EH.data(), K);
    double dist = 0.0;
    for (size_t i = 0; i < E.size(); ++i) dist += E[i] * EH[i];
    return std::max(0.0, dist);
}

// =========================================================================
// Weight Slicing Helper
// =========================================================================

std::expected<WeightTensor, std::string> slice_weight_rows_cols(
    const WeightTensor& wt,
    const std::vector<int64_t>* keep_rows,
    const std::vector<int64_t>* keep_cols
) {
    auto vals = wt.to_f64();
    if (!vals) return std::unexpected(vals.error());
    if (wt.shape.size() == 1) {
        if (!keep_rows) return wt;
        std::vector<double> out;
        out.reserve(keep_rows->size());
        for (int64_t r : *keep_rows) out.push_back((*vals)[static_cast<size_t>(r)]);
        return WeightTensor::from_f64(out, {static_cast<int64_t>(out.size())}, wt.dtype);
    }
    if (wt.shape.size() != 2) return std::unexpected("expected 1D or 2D weight tensor");
    int64_t N = wt.shape[0];
    int64_t K = wt.shape[1];
    int64_t new_N = keep_rows ? static_cast<int64_t>(keep_rows->size()) : N;
    int64_t new_K = keep_cols ? static_cast<int64_t>(keep_cols->size()) : K;
    std::vector<double> out(static_cast<size_t>(new_N * new_K));
    for (int64_t nr = 0; nr < new_N; ++nr) {
        int64_t r = keep_rows ? (*keep_rows)[static_cast<size_t>(nr)] : nr;
        for (int64_t nc = 0; nc < new_K; ++nc) {
            int64_t c = keep_cols ? (*keep_cols)[static_cast<size_t>(nc)] : nc;
            out[static_cast<size_t>(nr * new_K + nc)] = (*vals)[static_cast<size_t>(r * K + c)];
        }
    }
    return WeightTensor::from_f64(out, {new_N, new_K}, wt.dtype);
}

void update_last_dim(TensorNode& tn, int64_t new_dim) {
    if (!tn.shape.empty()) {
        tn.shape.back() = new_dim;
        tn.recompute_bytes();
    }
}

// Helper: find `up_linear -> (optional act) -> down_linear` chain patterns
struct MlpSite {
    OpId up_id = INVALID_ID;
    OpId gate_id = INVALID_ID; // optional SwiGLU gate sibling
    OpId act_id = INVALID_ID;  // optional silu/gelu/relu
    OpId mul_id = INVALID_ID;  // optional mul(act(gate), up)
    OpId down_id = INVALID_ID;
    TensorId mid_tid = INVALID_ID; // tensor feeding down_linear
    int64_t width = 0;
};

std::vector<MlpSite> find_mlp_sites(const IRFunction& fn, const DefUseResult& du) {
    std::vector<MlpSite> sites;
    std::unordered_set<OpId> used_ups;
    for (OpId down_id : fn.op_order) {
        const OpNode* down = fn.get_op(down_id);
        if (!down || !down->alive || down->op != "linear" || down->inputs.empty()) continue;
        if (down->attrs.get_bool("fused_residual", false)) continue;
        TensorId mid_tid = down->inputs[0];
        OpId prod_id = du.get_producer(mid_tid);
        if (prod_id == INVALID_ID || du.use_count(mid_tid) != 1) continue;
        const OpNode* prod = fn.get_op(prod_id);
        if (!prod || !prod->alive) continue;

        if (prod->op == "linear" && !used_ups.contains(prod_id)) {
            const auto* mt = fn.get_tensor(mid_tid);
            if (!mt || mt->shape.empty() || mt->shape.back() <= 1) continue;
            sites.push_back(MlpSite{prod_id, INVALID_ID, INVALID_ID, INVALID_ID, down_id, mid_tid, mt->shape.back()});
            used_ups.insert(prod_id);
            continue;
        }
        if (is_pointwise_act(prod->op) && !prod->inputs.empty()) {
            TensorId pre_act = prod->inputs[0];
            OpId up_id = du.get_producer(pre_act);
            const OpNode* up = fn.get_op(up_id);
            if (up && up->alive && up->op == "linear" && du.use_count(pre_act) == 1 && !used_ups.contains(up_id)) {
                const auto* mt = fn.get_tensor(mid_tid);
                if (!mt || mt->shape.empty() || mt->shape.back() <= 1) continue;
                sites.push_back(MlpSite{up_id, INVALID_ID, prod_id, INVALID_ID, down_id, mid_tid, mt->shape.back()});
                used_ups.insert(up_id);
            }
            continue;
        }
        // SwiGLU: mul(act(gate_lin(x)), up_lin(x)) -> down_lin
        if (prod->op == "mul" && prod->inputs.size() == 2) {
            for (int side = 0; side < 2; ++side) {
                TensorId a_tid = prod->inputs[static_cast<size_t>(side)];
                TensorId b_tid = prod->inputs[static_cast<size_t>(1 - side)];
                if (du.use_count(a_tid) != 1 || du.use_count(b_tid) != 1) continue;
                OpId act_id = du.get_producer(a_tid);
                OpId up_id = du.get_producer(b_tid);
                const OpNode* act_op = fn.get_op(act_id);
                const OpNode* up_op = fn.get_op(up_id);
                if (!act_op || !up_op || !is_pointwise_act(act_op->op) || up_op->op != "linear") continue;
                if (act_op->inputs.empty() || du.use_count(act_op->inputs[0]) != 1) continue;
                OpId gate_id = du.get_producer(act_op->inputs[0]);
                const OpNode* gate_op = fn.get_op(gate_id);
                if (!gate_op || gate_op->op != "linear" || gate_id == up_id) continue;
                if (used_ups.contains(up_id) || used_ups.contains(gate_id)) continue;
                const auto* mt = fn.get_tensor(mid_tid);
                if (!mt || mt->shape.empty() || mt->shape.back() <= 1) continue;
                sites.push_back(MlpSite{up_id, gate_id, act_id, prod_id, down_id, mid_tid, mt->shape.back()});
                used_ups.insert(up_id);
                used_ups.insert(gate_id);
                break;
            }
        }
    }
    return sites;
}

bool apply_mlp_channel_slice(
    IRFunction& fn,
    WeightStore& ws,
    const MlpSite& site,
    const std::vector<int64_t>& keep_idx,
    const std::vector<double>* folded_bias_add = nullptr
) {
    OpNode* up = fn.get_op(site.up_id);
    OpNode* down = fn.get_op(site.down_id);
    if (!up || !down) return false;
    auto up_it = up->weights.find("weight");
    auto dn_it = down->weights.find("weight");
    if (up_it == up->weights.end() || dn_it == down->weights.end()) return false;
    const WeightTensor* w_up = ws.find(up_it->second);
    const WeightTensor* w_dn = ws.find(dn_it->second);
    if (!w_up || !w_dn || w_up->shape.size() != 2 || w_dn->shape.size() != 2) return false;

    const int64_t new_w = static_cast<int64_t>(keep_idx.size());
    const int64_t out_d = w_dn->shape[0];

    auto new_wup = slice_weight_rows_cols(*w_up, &keep_idx, nullptr);
    auto new_wdn = slice_weight_rows_cols(*w_dn, nullptr, &keep_idx);
    if (!new_wup || !new_wdn) return false;

    up_it->second = ws.add_unique(up_it->second, std::move(*new_wup));
    dn_it->second = ws.add_unique(dn_it->second, std::move(*new_wdn));

    if (auto ub_it = up->weights.find("bias"); ub_it != up->weights.end()) {
        if (const WeightTensor* b_up = ws.find(ub_it->second)) {
            if (auto nb = slice_weight_rows_cols(*b_up, &keep_idx, nullptr)) {
                ub_it->second = ws.add_unique(ub_it->second, std::move(*nb));
            }
        }
    }

    if (site.gate_id != INVALID_ID) {
        if (OpNode* gate = fn.get_op(site.gate_id)) {
            if (auto git = gate->weights.find("weight"); git != gate->weights.end()) {
                if (const WeightTensor* wg = ws.find(git->second)) {
                    if (auto nwg = slice_weight_rows_cols(*wg, &keep_idx, nullptr)) {
                        git->second = ws.add_unique(git->second, std::move(*nwg));
                    }
                }
            }
            if (auto gbit = gate->weights.find("bias"); gbit != gate->weights.end()) {
                if (const WeightTensor* bg = ws.find(gbit->second)) {
                    if (auto nbg = slice_weight_rows_cols(*bg, &keep_idx, nullptr)) {
                        gbit->second = ws.add_unique(gbit->second, std::move(*nbg));
                    }
                }
            }
            if (!gate->outputs.empty()) {
                if (auto* t = fn.get_tensor(gate->outputs[0])) update_last_dim(*t, new_w);
            }
        }
    }

    // Update intermediate tensor shapes
    if (!up->outputs.empty()) {
        if (auto* t = fn.get_tensor(up->outputs[0])) update_last_dim(*t, new_w);
    }
    if (site.act_id != INVALID_ID) {
        if (const OpNode* act = fn.get_op(site.act_id); act && !act->outputs.empty()) {
            if (auto* t = fn.get_tensor(act->outputs[0])) update_last_dim(*t, new_w);
        }
    }
    if (site.mul_id != INVALID_ID) {
        if (const OpNode* mul = fn.get_op(site.mul_id); mul && !mul->outputs.empty()) {
            if (auto* t = fn.get_tensor(mul->outputs[0])) update_last_dim(*t, new_w);
        }
    }

    // Optionally add folded bias contribution into down_linear
    if (folded_bias_add && static_cast<int64_t>(folded_bias_add->size()) == out_d) {
        bool nonzero = false;
        for (double v : *folded_bias_add) if (std::abs(v) > 0.0) { nonzero = true; break; }
        if (nonzero) {
            std::vector<double> bvec(static_cast<size_t>(out_d), 0.0);
            KiriDType b_dt = KIRI_DTYPE_F32;
            std::string base_key = dn_it->second + ".bias";
            if (auto db_it = down->weights.find("bias"); db_it != down->weights.end()) {
                if (const WeightTensor* bd = ws.find(db_it->second)) {
                    b_dt = bd->dtype;
                    if (auto bv = bd->to_f64(); bv && bv->size() == bvec.size()) {
                        bvec = std::move(*bv);
                    }
                    base_key = db_it->second;
                }
            }
            for (int64_t r = 0; r < out_d; ++r) {
                bvec[static_cast<size_t>(r)] += (*folded_bias_add)[static_cast<size_t>(r)];
            }
            if (auto nb = WeightTensor::from_f64(bvec, {out_d}, b_dt)) {
                down->weights["bias"] = ws.add_unique(base_key, std::move(*nb));
            }
        }
    }
    return true;
}

// =========================================================================
// Pass 1: `graph-const-fold` (PGO Dead / Constant Channel Folding)
// =========================================================================

class GraphConstFoldPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-const-fold"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights || !ctx.pgo || ctx.pgo->empty()) return PreservedAnalyses::all();
        const double var_ratio = ctx.get_opt_double("var_ratio", 0.01);
        const int min_width = std::max(1, ctx.get_opt_int("min_width", 1));
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);

        auto sites = find_mlp_sites(fn, du);
        bool changed = false;

        for (const auto& site : sites) {
            if (site.gate_id != INVALID_ID) continue; // Keep SwiGLU simple for const folding
            const OpNode* up = fn.get_op(site.up_id);
            const OpNode* down = fn.get_op(site.down_id);
            if (!up || !down) continue;

            // Prefer down input stats (post-activation), fallback to up output stats (pre-activation)
            const OpPgoStats* dn_st = ctx.pgo->find_for_op(*down, &fn);
            const OpPgoStats* up_st = ctx.pgo->find_for_op(*up, &fn);

            std::vector<double> ch_mean, ch_var;
            bool apply_act = false;
            if (dn_st && static_cast<int64_t>(dn_st->mean.size()) == site.width &&
                static_cast<int64_t>(dn_st->var.size()) == site.width) {
                ch_mean = dn_st->mean;
                ch_var = dn_st->var;
                apply_act = false;
            } else if (up_st && static_cast<int64_t>(up_st->out_mean.size()) == site.width &&
                       static_cast<int64_t>(up_st->out_var.size()) == site.width) {
                ch_mean = up_st->out_mean;
                ch_var = up_st->out_var;
                apply_act = (site.act_id != INVALID_ID);
            } else {
                continue;
            }

            std::string act_op_name;
            if (apply_act) {
                if (const OpNode* act = fn.get_op(site.act_id)) act_op_name = act->op;
            }

            std::vector<int64_t> keep_idx;
            std::vector<std::pair<int64_t, double>> fold_idx_val;
            for (int64_t j = 0; j < site.width; ++j) {
                double m = ch_mean[static_cast<size_t>(j)];
                double v = std::max(0.0, ch_var[static_cast<size_t>(j)]);
                double ratio = v / (m * m + v + 1e-12);
                if (ratio < var_ratio) {
                    double c = apply_act ? eval_act(act_op_name, m) : m;
                    fold_idx_val.emplace_back(j, c);
                } else {
                    keep_idx.push_back(j);
                }
            }
            if (fold_idx_val.empty() || static_cast<int64_t>(keep_idx.size()) < min_width) continue;

            const WeightTensor* w_dn = ctx.weights->find(down->weights.at("weight"));
            if (!w_dn || w_dn->shape.size() != 2) continue;
            auto wdn_f64 = w_dn->to_f64();
            if (!wdn_f64) continue;
            const int64_t out_d = w_dn->shape[0];
            std::vector<double> bias_add(static_cast<size_t>(out_d), 0.0);
            for (const auto& [j, cval] : fold_idx_val) {
                if (cval == 0.0) continue;
                for (int64_t r = 0; r < out_d; ++r) {
                    bias_add[static_cast<size_t>(r)] += (*wdn_f64)[static_cast<size_t>(r * site.width + j)] * cval;
                }
            }

            if (apply_mlp_channel_slice(fn, *ctx.weights, site, keep_idx, &bias_add)) {
                changed = true;
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Applied, "graph-const-fold", fn.name, site.up_id, "linear",
                    "folded " + std::to_string(fold_idx_val.size()) + "/" + std::to_string(site.width) +
                        " constant channels into downstream bias",
                    0.0, 0
                });
            }
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 2: `graph-width-carve` (RD-Guided FFN/MLP Width Carving)
// =========================================================================

class GraphWidthCarvePass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-width-carve"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const double budget_ratio = ctx.get_opt_double("budget", 1.0);
        if (budget_ratio >= 1.0 - 1e-9 || budget_ratio <= 0.0) return PreservedAnalyses::all();
        const double min_ratio = std::clamp(ctx.get_opt_double("min_ratio", 0.25), 0.05, 1.0);
        const int align = std::max(1, ctx.get_opt_int("align", 8));
        const std::string metric = ctx.get_opt("metric", "params");
        const auto protect = split_list(ctx.get_opt("protect", ""));

        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        auto raw_sites = find_mlp_sites(fn, du);
        std::vector<MlpSite> sites;
        for (const auto& s : raw_sites) {
            const OpNode* up = fn.get_op(s.up_id);
            const OpNode* dn = fn.get_op(s.down_id);
            if (!up || !dn) continue;
            if (up->weights.contains("weight") && is_protected(up->weights.at("weight"), protect)) continue;
            if (dn->weights.contains("weight") && is_protected(dn->weights.at("weight"), protect)) continue;
            sites.push_back(s);
        }
        if (sites.empty()) return PreservedAnalyses::all();

        struct SitePlan {
            MlpSite site;
            std::vector<int64_t> sorted_idx; // descending importance
            std::vector<int64_t> cand_widths;
        };

        std::vector<SitePlan> plans;
        std::vector<SiteCandidates> rd_sites;
        double full_cost = 0.0;

        for (size_t si = 0; si < sites.size(); ++si) {
            const auto& site = sites[si];
            const OpNode* up = fn.get_op(site.up_id);
            const OpNode* dn = fn.get_op(site.down_id);
            const WeightTensor* w_up = ctx.weights->find(up->weights.at("weight"));
            const WeightTensor* w_dn = ctx.weights->find(dn->weights.at("weight"));
            if (!w_up || !w_dn || w_up->shape.size() != 2 || w_dn->shape.size() != 2) continue;
            auto wup_f = w_up->to_f64();
            auto wdn_f = w_dn->to_f64();
            if (!wup_f || !wdn_f) continue;

            const int64_t D = site.width;
            const int64_t K_in = w_up->shape[1];
            const int64_t N_out = w_dn->shape[0];
            const double n_up_proj = (site.gate_id != INVALID_ID) ? 2.0 : 1.0;

            // Compute neuron importance score
            const OpPgoStats* dn_st = ctx.pgo ? ctx.pgo->find_for_op(*dn, &fn) : nullptr;
            const OpPgoStats* up_st = ctx.pgo ? ctx.pgo->find_for_op(*up, &fn) : nullptr;
            std::vector<double> scores(static_cast<size_t>(D), 0.0);
            for (int64_t j = 0; j < D; ++j) {
                double dn_norm2 = 0.0;
                for (int64_t r = 0; r < N_out; ++r) {
                    double v = (*wdn_f)[static_cast<size_t>(r * D + j)];
                    dn_norm2 += v * v;
                }
                double act_rms = 0.0;
                if (dn_st && static_cast<int64_t>(dn_st->rms.size()) == D) {
                    act_rms = dn_st->rms[static_cast<size_t>(j)];
                } else if (dn_st && dn_st->has_gram() && dn_st->dim == D) {
                    act_rms = std::sqrt(std::max(0.0, dn_st->gram[static_cast<size_t>(j * D + j)]));
                } else if (up_st && static_cast<int64_t>(up_st->out_rms.size()) == D) {
                    act_rms = up_st->out_rms[static_cast<size_t>(j)];
                } else {
                    double up_norm2 = 0.0;
                    for (int64_t c = 0; c < K_in; ++c) {
                        double v = (*wup_f)[static_cast<size_t>(j * K_in + c)];
                        up_norm2 += v * v;
                    }
                    act_rms = std::sqrt(up_norm2);
                }
                scores[static_cast<size_t>(j)] = act_rms * std::sqrt(dn_norm2);
            }

            std::vector<int64_t> order(static_cast<size_t>(D));
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
            });

            std::vector<double> tail_sq(static_cast<size_t>(D + 1), 0.0);
            for (int64_t i = D - 1; i >= 0; --i) {
                double s = scores[static_cast<size_t>(order[static_cast<size_t>(i)])];
                tail_sq[static_cast<size_t>(i)] = tail_sq[static_cast<size_t>(i + 1)] + s * s;
            }
            const double tot_sq = std::max(tail_sq[0], 1e-18);

            const int64_t min_w = std::max<int64_t>(
                1, std::min<int64_t>(D, static_cast<int64_t>(std::ceil(D * min_ratio / align)) * align)
            );
            std::vector<int64_t> cands;
            for (int64_t w = min_w; w < D; w += align) cands.push_back(w);
            if (cands.empty() || cands.back() != D) cands.push_back(D);

            SiteCandidates sc;
            sc.site_name = "mlp_" + std::to_string(si);
            sc.weight = 1.0;

            auto width_cost = [&](int64_t w) -> double {
                double params = static_cast<double>(w) * (n_up_proj * static_cast<double>(K_in) + static_cast<double>(N_out));
                if (metric == "latency") {
                    double bw = std::max(1.0, ctx.tti.spec().mem_bandwidth_bps);
                    return (params * 2.0 / bw) * 1e6;
                }
                return params;
            };
            full_cost += width_cost(D);

            for (int64_t w : cands) {
                double c = width_cost(w);
                double d = tail_sq[static_cast<size_t>(w)] / tot_sq;
                sc.options.push_back(CandidateOption{
                    std::to_string(w), "graph-width-carve", c, c, d, "{}"
                });
            }
            plans.push_back(SitePlan{site, std::move(order), std::move(cands)});
            rd_sites.push_back(std::move(sc));
        }

        if (rd_sites.empty()) return PreservedAnalyses::all();
        SolverConfig cfg;
        cfg.objective = (metric == "latency") ? OptObjective::Latency : OptObjective::Size;
        cfg.budget_cost = full_cost * budget_ratio;
        auto sol = solve_global_rd(rd_sites, cfg);
        if (!sol) return std::unexpected("graph-width-carve RD solver failed: " + sol.error());

        bool changed = false;
        for (size_t si = 0; si < plans.size(); ++si) {
            const std::string sname = "mlp_" + std::to_string(si);
            auto it = sol->selected_option_ids.find(sname);
            if (it == sol->selected_option_ids.end()) continue;
            int64_t target_w = std::stoll(it->second);
            const auto& sp = plans[si];
            if (target_w >= sp.site.width || target_w <= 0) continue;

            // Keep original relative order of selected channels for cache locality
            std::vector<int64_t> keep(sp.sorted_idx.begin(), sp.sorted_idx.begin() + target_w);
            std::sort(keep.begin(), keep.end());

            if (apply_mlp_channel_slice(fn, *ctx.weights, sp.site, keep, nullptr)) {
                changed = true;
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Applied, "graph-width-carve", fn.name, sp.site.up_id, "linear",
                    "carved width " + std::to_string(sp.site.width) + " -> " + std::to_string(target_w),
                    0.0, 0
                });
            }
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 3: `graph-quantize` (Native W8 / W4 / E8 + OBQ + FWHT + Auto RD)
// =========================================================================

enum class QuantMode {
    Fp16,
    W8,
    W4,
    E8_1p0, // k=2
    E8_1p5, // k=3
    E8_2p0, // k=4
    E8_2p5, // k=5
    E8_3p0, // k=6
    Trellis_1p0, // k_bits=2
    Trellis_1p5, // k_bits=3
    Trellis_2p0, // k_bits=4
    Trellis_2p5, // k_bits=5
    Trellis_3p0, // k_bits=6
    Auto,
};

std::expected<QuantMode, std::string> parse_quant_mode(std::string_view s) {
    std::string lo(s);
    std::transform(lo.begin(), lo.end(), lo.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lo == "fp16" || lo == "f16" || lo == "16bit" || lo == "none" || lo == "dense") return QuantMode::Fp16;
    if (lo == "8bit" || lo == "8" || lo == "int8" || lo == "w8") return QuantMode::W8;
    if (lo == "4bit" || lo == "4" || lo == "int4" || lo == "w4") return QuantMode::W4;
    if (lo == "1bit" || lo == "1.0bit" || lo == "1p0bit" || lo == "1" || lo == "e8_1p0" || lo == "e8-1bit" || lo == "e8_k2") return QuantMode::E8_1p0;
    if (lo == "1.5bit" || lo == "1p5bit" || lo == "1.5" || lo == "e8_1p5" || lo == "e8-1.5bit" || lo == "e8_k3") return QuantMode::E8_1p5;
    if (lo == "2bit" || lo == "2.0bit" || lo == "2p0bit" || lo == "2" || lo == "e8_2p0" || lo == "e8-2bit" || lo == "e8_k4") return QuantMode::E8_2p0;
    if (lo == "2.5bit" || lo == "2p5bit" || lo == "2.5" || lo == "e8_2p5" || lo == "e8-2.5bit" || lo == "e8_k5") return QuantMode::E8_2p5;
    if (lo == "3bit" || lo == "3.0bit" || lo == "3p0bit" || lo == "3" || lo == "e8_3p0" || lo == "e8-3bit" || lo == "e8_k6") return QuantMode::E8_3p0;
    if (lo == "trellis_1p0" || lo == "trellis-1bit" || lo == "trellis_1bit" || lo == "trellis_1.0") return QuantMode::Trellis_1p0;
    if (lo == "trellis_1p5" || lo == "trellis-1.5bit" || lo == "trellis_1.5bit" || lo == "trellis_1.5") return QuantMode::Trellis_1p5;
    if (lo == "trellis" || lo == "trellis_2p0" || lo == "trellis-2bit" || lo == "trellis_2bit" || lo == "trellis_2.0") return QuantMode::Trellis_2p0;
    if (lo == "trellis_2p5" || lo == "trellis-2.5bit" || lo == "trellis_2.5bit" || lo == "trellis_2.5") return QuantMode::Trellis_2p5;
    if (lo == "trellis_3p0" || lo == "trellis-3bit" || lo == "trellis_3bit" || lo == "trellis_3.0") return QuantMode::Trellis_3p0;
    if (lo == "auto") return QuantMode::Auto;
    return std::unexpected(
        "unknown precision '" + std::string(s) +
        "' (expected: auto, fp16, 8bit, 4bit, 3bit, 2.5bit, 2bit, 1.5bit, 1bit, trellis_1p0..trellis_3p0)"
    );
}

std::string_view quant_mode_name(QuantMode m) {
    switch (m) {
        case QuantMode::Fp16:        return "fp16";
        case QuantMode::W8:          return "8bit";
        case QuantMode::W4:          return "4bit";
        case QuantMode::E8_1p0:      return "1bit";
        case QuantMode::E8_1p5:      return "1.5bit";
        case QuantMode::E8_2p0:      return "2bit";
        case QuantMode::E8_2p5:      return "2.5bit";
        case QuantMode::E8_3p0:      return "3bit";
        case QuantMode::Trellis_1p0: return "trellis_1p0";
        case QuantMode::Trellis_1p5: return "trellis_1p5";
        case QuantMode::Trellis_2p0: return "trellis_2p0";
        case QuantMode::Trellis_2p5: return "trellis_2p5";
        case QuantMode::Trellis_3p0: return "trellis_3p0";
        case QuantMode::Auto:        return "auto";
    }
    return "8bit";
}

int e8_k_level(QuantMode m) {
    switch (m) {
        case QuantMode::E8_1p0: return 2;
        case QuantMode::E8_1p5: return 3;
        case QuantMode::E8_2p0: return 4;
        case QuantMode::E8_2p5: return 5;
        case QuantMode::E8_3p0: return 6;
        default: return 0;
    }
}

int trellis_k_bits(QuantMode m) {
    switch (m) {
        case QuantMode::Trellis_1p0: return 2;
        case QuantMode::Trellis_1p5: return 3;
        case QuantMode::Trellis_2p0: return 4;
        case QuantMode::Trellis_2p5: return 5;
        case QuantMode::Trellis_3p0: return 6;
        default: return 0;
    }
}

struct QuantizedArtifact {
    std::string target_op;
    std::map<std::string, WeightTensor> tensors;
    std::vector<std::pair<std::string, int64_t>> int_attrs;
    std::vector<std::pair<std::string, bool>> bool_attrs;
    std::vector<std::pair<std::string, std::string>> str_attrs;
    double distortion = 0.0;
    size_t weight_bytes = 0;
};

WeightTensor make_f16_tensor_from_f64(const std::vector<double>& vals, std::vector<int64_t> shape) {
    WeightTensor wt;
    wt.dtype = KIRI_DTYPE_F16;
    wt.shape = std::move(shape);
    wt.data.resize(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint16_t h = f32_to_fp16_bits(static_cast<float>(vals[i]));
        std::memcpy(wt.data.data() + i * 2, &h, 2);
    }
    return wt;
}

WeightTensor make_i8_tensor(const std::vector<int8_t>& vals, std::vector<int64_t> shape) {
    WeightTensor wt;
    wt.dtype = KIRI_DTYPE_I8;
    wt.shape = std::move(shape);
    wt.data.resize(vals.size());
    std::memcpy(wt.data.data(), vals.data(), vals.size());
    return wt;
}

WeightTensor make_u8_tensor(const std::vector<uint8_t>& vals, std::vector<int64_t> shape) {
    WeightTensor wt;
    wt.dtype = KIRI_DTYPE_U8;
    wt.shape = std::move(shape);
    wt.data = vals;
    return wt;
}

// Quantize linear weight to symmetric W8 or W4 with blocked GPTQ (B=128) OBQ compensation.
std::expected<QuantizedArtifact, std::string> quantize_scalar_wn(
    const std::vector<double>& W_orig,
    int N,
    int K,
    int bits,
    int group_size,
    bool use_obq,
    const std::vector<double>* H,
    bool compute_distortion = true,
    const std::vector<double>* precomputed_U = nullptr
) {
    const int qmax = (bits == 4) ? 7 : 127;
    const int g = (group_size <= 0) ? K : std::min(K, group_size);
    const int n_g = (K + g - 1) / g;

    std::vector<double> W = W_orig;
    std::vector<double> W_hat(compute_distortion ? (static_cast<size_t>(N) * K) : 0, 0.0);
    std::vector<int8_t> qvals(static_cast<size_t>(N) * K, 0);
    std::vector<double> scales(static_cast<size_t>(N) * n_g, 1.0);

    std::vector<double> U_local;
    const std::vector<double>* U_ptr = nullptr;
    bool obq_active = false;
    if (use_obq) {
        if (precomputed_U && static_cast<int64_t>(precomputed_U->size()) == static_cast<int64_t>(K) * K) {
            U_ptr = precomputed_U;
            obq_active = true;
        } else if (H && static_cast<int64_t>(H->size()) == static_cast<int64_t>(K) * K) {
            if (compute_gptq_hinv_upper(*H, K, 0.01, U_local)) {
                U_ptr = &U_local;
                obq_active = true;
            }
        }
    }

    constexpr int BLOCK_SIZE = 128;
    std::vector<double> Err_blk;

    for (int b0 = 0; b0 < K; b0 += BLOCK_SIZE) {
        const int b1 = std::min(K, b0 + BLOCK_SIZE);
        const int bw = b1 - b0;
        if (obq_active && b1 < K) {
            Err_blk.assign(static_cast<size_t>(N) * bw, 0.0);
        }

        for (int c = b0; c < b1; ++c) {
            const int gi = c / g;
            // Compute group scales when entering a new group
            if (c == gi * g) {
                const int gc1 = std::min(K, (gi + 1) * g);
                for (int r = 0; r < N; ++r) {
                    double amax = 0.0;
                    const double* row = W.data() + static_cast<size_t>(r) * K;
                    for (int cc = c; cc < gc1; ++cc) amax = std::max(amax, std::abs(row[cc]));
                    double s = (amax > 0.0) ? (amax / static_cast<double>(qmax)) : 1.0;
                    double s_f16 = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(s))));
                    if (!(s_f16 > 0.0)) s_f16 = 1e-6;
                    scales[static_cast<size_t>(r) * n_g + gi] = s_f16;
                }
            }

            const double u_cc = obq_active ? (*U_ptr)[static_cast<size_t>(c) * K + c] : 1.0;
            const double inv_u_cc = obq_active ? (1.0 / u_cc) : 1.0;
            const double* u_row = obq_active ? (U_ptr->data() + static_cast<size_t>(c) * K) : nullptr;
            const int col_local = c - b0;

            for (int r = 0; r < N; ++r) {
                const size_t idx = static_cast<size_t>(r) * K + c;
                double s = scales[static_cast<size_t>(r) * n_g + gi];
                double qf = std::round(W[idx] / s);
                int qi = std::clamp(static_cast<int>(qf), -qmax, qmax);
                double wh = static_cast<double>(qi) * s;
                qvals[idx] = static_cast<int8_t>(qi);
                if (compute_distortion) W_hat[idx] = wh;
                if (obq_active) {
                    double err = (W[idx] - wh) * inv_u_cc;
                    if (b1 < K) Err_blk[static_cast<size_t>(r) * bw + col_local] = err;
                    if (err != 0.0 && c + 1 < b1) {
                        double* w_row = W.data() + static_cast<size_t>(r) * K;
                        for (int j = c + 1; j < b1; ++j) w_row[j] -= err * u_row[j];
                    }
                }
            }
        }

        // Single BLAS DGEMM update for the trailing columns [b1, K)
        if (obq_active && b1 < K) {
            fast_dgemm(
                false, false, N, K - b1, bw,
                -1.0, Err_blk.data(), bw,
                U_ptr->data() + static_cast<size_t>(b0) * K + b1, K,
                1.0, W.data() + b1, K
            );
        }
    }

    QuantizedArtifact art;
    art.target_op = (bits == 4) ? "w4_linear" : "w8_linear";
    WeightTensor s_wt = make_f16_tensor_from_f64(scales, {N, n_g});
    if (bits == 8) {
        WeightTensor qw_wt = make_i8_tensor(qvals, {N, K});
        art.weight_bytes = qw_wt.nbytes() + s_wt.nbytes();
        art.tensors.emplace("qweight", std::move(qw_wt));
    } else {
        const int K_pack = (K + 1) / 2;
        std::vector<uint8_t> packed(static_cast<size_t>(N) * K_pack, 0);
        for (int r = 0; r < N; ++r) {
            const int8_t* qr = qvals.data() + static_cast<size_t>(r) * K;
            uint8_t* pr = packed.data() + static_cast<size_t>(r) * K_pack;
            for (int c = 0; c < K; c += 2) {
                uint8_t lo = static_cast<uint8_t>(static_cast<int>(qr[c]) + 8) & 0x0Fu;
                uint8_t hi = (c + 1 < K) ? (static_cast<uint8_t>(static_cast<int>(qr[c + 1]) + 8) & 0x0Fu) : 8u;
                pr[c >> 1] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        WeightTensor qw_wt = make_u8_tensor(packed, {N, K_pack});
        art.weight_bytes = qw_wt.nbytes() + s_wt.nbytes();
        art.tensors.emplace("qweight", std::move(qw_wt));
    }
    art.tensors.emplace("scales", std::move(s_wt));
    art.int_attrs.emplace_back("group_size", g);
    art.bool_attrs.emplace_back("symmetric", true);
    art.distortion = compute_distortion ? compute_weighted_distortion(W_orig, W_hat, N, K, H) : 0.0;
    return art;
}

// Cached per-layer rotation & Cholesky factorization reused across `mode=auto` candidates.
struct PreparedLayer {
    int N = 0;
    int K = 0;
    int fwht_bs = 0;
    std::vector<int8_t> signs;
    std::vector<double> W_rot;
    std::vector<double> H_rot;
    bool has_H_rot = false;
    std::vector<double> U_orig;
    bool has_U_orig = false;
    std::vector<double> U_rot;
    bool has_U_rot = false;
};

PreparedLayer prepare_layer(
    const std::vector<double>& W_orig,
    int N,
    int K,
    bool use_obq,
    bool use_fwht,
    int req_fwht_bs,
    uint64_t fwht_seed,
    const std::vector<double>* H
) {
    PreparedLayer pl;
    pl.N = N;
    pl.K = K;
    const bool has_H = (H && static_cast<int64_t>(H->size()) == static_cast<int64_t>(K) * K);
    if (use_obq && has_H) {
        pl.has_U_orig = compute_gptq_hinv_upper(*H, K, 0.01, pl.U_orig);
    }
    pl.fwht_bs = use_fwht ? choose_fwht_block_size(K, req_fwht_bs) : 0;
    if (pl.fwht_bs > 0) {
        pl.signs = make_fwht_signs(K, fwht_seed);
        pl.W_rot = W_orig;
        for (int r = 0; r < N; ++r) {
            fwht_rotate_row_f64(pl.W_rot.data() + static_cast<size_t>(r) * K, K, pl.signs.data(), pl.fwht_bs);
        }
        if (has_H) {
            pl.H_rot = *H;
            fwht_rotate_hessian_f64(pl.H_rot, K, pl.signs.data(), pl.fwht_bs);
            pl.has_H_rot = true;
            if (use_obq) {
                pl.has_U_rot = compute_gptq_hinv_upper(pl.H_rot, K, 0.01, pl.U_rot);
            }
        }
    }
    return pl;
}

// Quantize linear weight to E8 Voronoi lattice (k in 2..6) using multithreaded C++ kernel,
// with optional FWHT rotation, BLAS-accelerated block-OBQ, ECVQ, effort modes, and LRQ branch.
std::expected<QuantizedArtifact, std::string> quantize_e8(
    const std::vector<double>& W_orig,
    int N,
    int K,
    int k_level,
    int group_size,
    bool use_obq,
    bool use_fwht,
    int req_fwht_bs,
    uint64_t fwht_seed,
    const std::vector<double>* H,
    int lrq_rank = 0,
    int lrq_bits = 8,
    double ecvq_lambda = 0.0,
    std::string_view effort = "balanced",
    bool compute_distortion = true,
    const PreparedLayer* prepared = nullptr,
    bool use_u8_scales = false
) {
    const int B = (K + 7) / 8;
    const int g_blk = (group_size <= 0) ? B : std::min(B, std::max(1, group_size / 8));
    const int n_g = (B + g_blk - 1) / g_blk;
    const bool fast_mode = (effort == "fast");
    const int refine_240 = fast_mode ? 0 : 1;

    int fwht_bs = 0;
    std::vector<int8_t> signs_local;
    const int8_t* signs_ptr = nullptr;
    std::vector<double> W;
    std::vector<double> H_work;
    const std::vector<double>* H_eff = H;
    std::vector<double> U_local;
    const std::vector<double>* U_ptr = nullptr;
    bool obq_active = false;

    if (prepared && prepared->N == N && prepared->K == K) {
        fwht_bs = use_fwht ? prepared->fwht_bs : 0;
        if (fwht_bs > 0) {
            signs_ptr = prepared->signs.data();
            W = prepared->W_rot;
            H_eff = prepared->has_H_rot ? &prepared->H_rot : nullptr;
            if (use_obq && prepared->has_U_rot) {
                U_ptr = &prepared->U_rot;
                obq_active = true;
            }
        } else {
            W = W_orig;
            if (use_obq && prepared->has_U_orig) {
                U_ptr = &prepared->U_orig;
                obq_active = true;
            }
        }
    } else {
        fwht_bs = use_fwht ? choose_fwht_block_size(K, req_fwht_bs) : 0;
        W = W_orig;
        if (fwht_bs > 0) {
            signs_local = make_fwht_signs(K, fwht_seed);
            signs_ptr = signs_local.data();
            for (int r = 0; r < N; ++r) {
                fwht_rotate_row_f64(W.data() + static_cast<size_t>(r) * K, K, signs_ptr, fwht_bs);
            }
            if (H && static_cast<int64_t>(H->size()) == static_cast<int64_t>(K) * K) {
                H_work = *H;
                fwht_rotate_hessian_f64(H_work, K, signs_ptr, fwht_bs);
                H_eff = &H_work;
            }
        }
        if (use_obq && H_eff && static_cast<int64_t>(H_eff->size()) == static_cast<int64_t>(K) * K) {
            if (compute_gptq_hinv_upper(*H_eff, K, 0.01, U_local)) {
                U_ptr = &U_local;
                obq_active = true;
            }
        }
    }

    const bool need_w_rot_orig = compute_distortion && (lrq_rank <= 0);
    std::vector<double> W_rot_orig;
    if (need_w_rot_orig) W_rot_orig = W;
    const bool need_w_hat = compute_distortion || (lrq_rank > 0);
    std::vector<double> W_hat(need_w_hat ? (static_cast<size_t>(N) * K) : 0, 0.0);

    static constexpr std::array<double, 13> kRatiosFull = {
        0.55, 0.65, 0.72, 0.78, 0.84, 0.90, 0.95, 1.00, 1.06, 1.12, 1.20, 1.30, 1.45
    };
    static constexpr std::array<double, 5> kRatiosFast = {
        0.70, 0.85, 0.95, 1.05, 1.20
    };
    const double* ratios_ptr = fast_mode ? kRatiosFast.data() : kRatiosFull.data();
    const int n_ratios = fast_mode ? static_cast<int>(kRatiosFast.size()) : static_cast<int>(kRatiosFull.size());

    std::vector<double> scales(static_cast<size_t>(N) * n_g, 1.0);
    std::vector<uint8_t> u8_scales;
    std::vector<double> scale_rows;
    const bool pack_u8_scales = use_u8_scales && (n_g >= 2);
    std::vector<double> gdiag_grp;
    if (pack_u8_scales && !obq_active) {
        for (int gi = 0; gi < n_g; ++gi) {
            const int b0 = gi * g_blk;
            const int b1 = std::min(B, b0 + g_blk);
            const int cur_gb = b1 - b0;
            const int c0 = b0 * 8;
            const int c1 = std::min(K, b1 * 8);
            const int cur_dim = c1 - c0;
            const int active_dim_last = std::clamp(K - (b1 - 1) * 8, 1, 8);
            const double* gdiag_ptr = nullptr;
            int gdiag_len = 0;
            if (H_eff && static_cast<int64_t>(H_eff->size()) == static_cast<int64_t>(K) * K) {
                gdiag_grp.resize(static_cast<size_t>(cur_dim));
                for (int i = 0; i < cur_dim; ++i) {
                    gdiag_grp[static_cast<size_t>(i)] = std::max(0.0, (*H_eff)[static_cast<size_t>(c0 + i) * K + (c0 + i)]);
                }
                gdiag_ptr = gdiag_grp.data();
                gdiag_len = cur_dim;
            }
            std::vector<double> grp_scales_f64(static_cast<size_t>(N), 1.0);
            int rc = kiri_cpu_e8_group_scale_f64(
                W.data() + c0, N, cur_gb, K, k_level, active_dim_last,
                ratios_ptr, n_ratios, gdiag_ptr, gdiag_len, 2, grp_scales_f64.data()
            );
            if (rc != 0) return std::unexpected("kiri_cpu_e8_group_scale_f64 failed with rc=" + std::to_string(rc));
            for (int r = 0; r < N; ++r) {
                double s_f16 = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(grp_scales_f64[static_cast<size_t>(r)]))));
                if (!(s_f16 > 0.0)) s_f16 = 1e-6;
                scales[static_cast<size_t>(r) * n_g + gi] = s_f16;
            }
        }
        u8_scales.resize(static_cast<size_t>(N) * n_g, 0);
        scale_rows.resize(static_cast<size_t>(N), 1e-6);
        for (int r = 0; r < N; ++r) {
            double rmax = 0.0;
            for (int g = 0; g < n_g; ++g) rmax = std::max(rmax, std::abs(scales[static_cast<size_t>(r) * n_g + g]));
            double rmax_f16 = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(std::max(rmax, 1e-6)))));
            if (!(rmax_f16 > 0.0)) rmax_f16 = 1e-6;
            scale_rows[static_cast<size_t>(r)] = rmax_f16;
            for (int g = 0; g < n_g; ++g) {
                int q = static_cast<int>(std::llround(std::clamp(scales[static_cast<size_t>(r) * n_g + g] / rmax_f16 * 255.0, 0.0, 255.0)));
                if (q < 1 && scales[static_cast<size_t>(r) * n_g + g] > 0.0) q = 1;
                u8_scales[static_cast<size_t>(r) * n_g + g] = static_cast<uint8_t>(std::clamp(q, 0, 255));
                scales[static_cast<size_t>(r) * n_g + g] = rmax_f16 * (static_cast<double>(u8_scales[static_cast<size_t>(r) * n_g + g]) / 255.0);
            }
        }
    }
    std::vector<int64_t> all_codes(static_cast<size_t>(N) * B, 0);
    std::vector<double> blk_buf(static_cast<size_t>(N) * 8, 0.0);
    std::vector<double> alpha_buf(static_cast<size_t>(N), 1.0);
    std::vector<int64_t> code_buf(static_cast<size_t>(N), 0);
    std::vector<double> u_buf(static_cast<size_t>(N) * 8, 0.0);
    std::vector<double> err_blk;

    for (int gi = 0; gi < n_g; ++gi) {
        const int b0 = gi * g_blk;
        const int b1 = std::min(B, b0 + g_blk);
        const int cur_gb = b1 - b0;
        const int c0 = b0 * 8;
        const int c1 = std::min(K, b1 * 8);
        const int cur_dim = c1 - c0;
        const int active_last = K - (b1 - 1) * 8;
        const int active_dim_last = std::clamp(active_last, 1, 8);
        int rc = 0;

        if (pack_u8_scales && !obq_active) {
            for (int r = 0; r < N; ++r) {
                alpha_buf[static_cast<size_t>(r)] = scales[static_cast<size_t>(r) * n_g + gi];
            }
        } else {
            const double* gdiag_ptr = nullptr;
            int gdiag_len = 0;
            if (H_eff && static_cast<int64_t>(H_eff->size()) == static_cast<int64_t>(K) * K) {
                gdiag_grp.resize(static_cast<size_t>(cur_dim));
                for (int i = 0; i < cur_dim; ++i) {
                    gdiag_grp[static_cast<size_t>(i)] = std::max(0.0, (*H_eff)[static_cast<size_t>(c0 + i) * K + (c0 + i)]);
                }
                gdiag_ptr = gdiag_grp.data();
                gdiag_len = cur_dim;
            }

            std::vector<double> grp_scales_f64(static_cast<size_t>(N), 1.0);
            rc = kiri_cpu_e8_group_scale_f64(
                W.data() + c0, N, cur_gb, K, k_level, active_dim_last,
                ratios_ptr, n_ratios,
                gdiag_ptr, gdiag_len, /*scale_dtype=F64*/ 2, grp_scales_f64.data()
            );
            if (rc != 0) return std::unexpected("kiri_cpu_e8_group_scale_f64 failed with rc=" + std::to_string(rc));

            for (int r = 0; r < N; ++r) {
                double s_f16 = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(grp_scales_f64[static_cast<size_t>(r)]))));
                if (!(s_f16 > 0.0)) s_f16 = 1e-6;
                scales[static_cast<size_t>(r) * n_g + gi] = s_f16;
                alpha_buf[static_cast<size_t>(r)] = s_f16;
            }
        }

        for (int b = b0; b < b1; ++b) {
            const int j0 = b * 8;
            const int d = std::min(8, K - j0);
            for (int r = 0; r < N; ++r) {
                double* dst = blk_buf.data() + static_cast<size_t>(r) * 8;
                const double* src = W.data() + static_cast<size_t>(r) * K + j0;
                for (int i = 0; i < d; ++i) dst[i] = src[i];
                for (int i = d; i < 8; ++i) dst[i] = 0.0;
            }

            double U_bb_inv[64] = {};
            const double* L_ptr = nullptr;
            if (obq_active) {
                for (int i = 0; i < d; ++i) {
                    double diag = (*U_ptr)[static_cast<size_t>(j0 + i) * K + (j0 + i)];
                    U_bb_inv[i * d + i] = 1.0 / diag;
                }
                for (int i = d - 2; i >= 0; --i) {
                    for (int j = i + 1; j < d; ++j) {
                        double s = 0.0;
                        for (int m = i + 1; m <= j; ++m) {
                            s += (*U_ptr)[static_cast<size_t>(j0 + i) * K + (j0 + m)] * U_bb_inv[m * d + j];
                        }
                        U_bb_inv[i * d + j] = -s / (*U_ptr)[static_cast<size_t>(j0 + i) * K + (j0 + i)];
                    }
                }
                L_ptr = U_bb_inv;
            }

            if (k_level == 2) {
                rc = kiri_cpu_e8_1p0_encode_block_f64(
                    blk_buf.data(), alpha_buf.data(), L_ptr,
                    N, 8, d, d, d, ecvq_lambda, nullptr,
                    code_buf.data(), u_buf.data()
                );
            } else {
                rc = kiri_cpu_e8_encode_block_f64(
                    blk_buf.data(), alpha_buf.data(), L_ptr,
                    N, 8, d, d, k_level, refine_240, d,
                    ecvq_lambda, nullptr, 0,
                    code_buf.data(), u_buf.data()
                );
            }
            if (rc != 0) return std::unexpected("kiri_cpu_e8_encode failed with rc=" + std::to_string(rc));

            const bool propagate = obq_active && (j0 + d < K);
            if (propagate) err_blk.resize(static_cast<size_t>(N) * d);

            for (int r = 0; r < N; ++r) {
                all_codes[static_cast<size_t>(r) * B + b] = code_buf[static_cast<size_t>(r)];
                const double a = alpha_buf[static_cast<size_t>(r)];
                const double* u_row = u_buf.data() + static_cast<size_t>(r) * 8;
                const double* w_src = W.data() + static_cast<size_t>(r) * K + j0;
                double* wh_row = need_w_hat ? (W_hat.data() + static_cast<size_t>(r) * K + j0) : nullptr;
                double e[8] = {};
                for (int i = 0; i < d; ++i) {
                    double wh = a * u_row[i];
                    if (wh_row) wh_row[i] = wh;
                    e[i] = w_src[i] - wh;
                }
                if (propagate) {
                    double* eb = err_blk.data() + static_cast<size_t>(r) * d;
                    for (int j = 0; j < d; ++j) {
                        double acc = 0.0;
                        for (int i = 0; i <= j; ++i) acc += e[i] * U_bb_inv[i * d + j];
                        eb[j] = acc;
                    }
                }
            }
            if (propagate) {
                const int j1 = j0 + d;
                fast_dgemm(
                    false, false, N, K - j1, d,
                    -1.0, err_blk.data(), d,
                    U_ptr->data() + static_cast<size_t>(j0) * K + j1, K,
                    1.0, W.data() + j1, K
                );
            }
        }
    }

    // Fast 64-bit word shift-OR little-endian packing matching `kiri-runtime`
    const int bits_per_blk = 4 * k_level;
    const int row_bytes = (B * bits_per_blk + 7) / 8;
    std::vector<uint8_t> packed(static_cast<size_t>(N) * row_bytes, 0);
    const uint64_t code_mask = (bits_per_blk >= 64) ? ~0ULL : ((1ULL << bits_per_blk) - 1ULL);
    for (int r = 0; r < N; ++r) {
        uint8_t* pr = packed.data() + static_cast<size_t>(r) * row_bytes;
        uint64_t bitbuf = 0;
        int nbits = 0;
        int byte_idx = 0;
        const int64_t* crow = all_codes.data() + static_cast<size_t>(r) * B;
        for (int b = 0; b < B; ++b) {
            uint64_t code = static_cast<uint64_t>(crow[b]) & code_mask;
            bitbuf |= (code << nbits);
            nbits += bits_per_blk;
            while (nbits >= 8) {
                pr[byte_idx++] = static_cast<uint8_t>(bitbuf & 0xFFu);
                bitbuf >>= 8;
                nbits -= 8;
            }
        }
        if (nbits > 0 && byte_idx < row_bytes) {
            pr[byte_idx] = static_cast<uint8_t>(bitbuf & 0xFFu);
        }
    }

    QuantizedArtifact art;
    art.target_op = "e8_linear";
    WeightTensor c_wt = make_u8_tensor(packed, {N, row_bytes});
    art.weight_bytes = c_wt.nbytes();
    art.tensors.emplace("codes", std::move(c_wt));
    if (pack_u8_scales) {
        if (u8_scales.empty()) {
            u8_scales.resize(static_cast<size_t>(N) * n_g, 0);
            scale_rows.resize(static_cast<size_t>(N), 1e-6);
            for (int r = 0; r < N; ++r) {
                double rmax = 0.0;
                for (int g = 0; g < n_g; ++g) rmax = std::max(rmax, std::abs(scales[static_cast<size_t>(r) * n_g + g]));
                double rmax_f16 = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(std::max(rmax, 1e-6)))));
                if (!(rmax_f16 > 0.0)) rmax_f16 = 1e-6;
                scale_rows[static_cast<size_t>(r)] = rmax_f16;
                for (int g = 0; g < n_g; ++g) {
                    int q = static_cast<int>(std::llround(std::clamp(scales[static_cast<size_t>(r) * n_g + g] / rmax_f16 * 255.0, 0.0, 255.0)));
                    if (q < 1 && scales[static_cast<size_t>(r) * n_g + g] > 0.0) q = 1;
                    u8_scales[static_cast<size_t>(r) * n_g + g] = static_cast<uint8_t>(std::clamp(q, 0, 255));
                }
            }
        }
        WeightTensor s_wt = make_u8_tensor(u8_scales, {N, n_g});
        WeightTensor sr_wt = make_f16_tensor_from_f64(scale_rows, {N, 1});
        art.weight_bytes += s_wt.nbytes() + sr_wt.nbytes();
        art.tensors.emplace("scales", std::move(s_wt));
        art.tensors.emplace("scale_row", std::move(sr_wt));
    } else {
        WeightTensor s_wt = make_f16_tensor_from_f64(scales, {N, n_g});
        art.weight_bytes += s_wt.nbytes();
        art.tensors.emplace("scales", std::move(s_wt));
    }
    if (fwht_bs > 0 && signs_ptr != nullptr) {
        std::vector<int8_t> sg_copy(signs_ptr, signs_ptr + K);
        WeightTensor sg_wt = make_i8_tensor(sg_copy, {K});
        art.weight_bytes += sg_wt.nbytes();
        art.tensors.emplace("fwht_signs", std::move(sg_wt));
        art.int_attrs.emplace_back("fwht_block_size", fwht_bs);
    }
    art.int_attrs.emplace_back("k_level", k_level);
    art.int_attrs.emplace_back("group_blocks", g_blk);
    art.distortion = need_w_rot_orig ? compute_weighted_distortion(W_rot_orig, W_hat, N, K, H_eff) : 0.0;

    // Optional native LRQ residual branch: E = W_orig - unrotate(W_hat) ~= U * V
    const int eff_rank = std::min({std::max(0, lrq_rank), N, K});
    if (eff_rank > 0) {
        std::vector<double> W_hat_unrot = W_hat;
        if (fwht_bs > 0 && signs_ptr != nullptr) {
            for (int r = 0; r < N; ++r) {
                fwht_unrotate_row_f64(W_hat_unrot.data() + static_cast<size_t>(r) * K, K, signs_ptr, fwht_bs);
            }
        }
        std::vector<double> E(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < E.size(); ++i) E[i] = W_orig[i] - W_hat_unrot[i];

        std::vector<double> U_fac, V_fac;
        fit_low_rank_residual(E, N, K, eff_rank, fwht_seed, U_fac, V_fac);

        std::vector<double> U_hat, V_hat;
        if (lrq_bits == 16) {
            WeightTensor u_wt = make_f16_tensor_from_f64(U_fac, {N, eff_rank});
            WeightTensor v_wt = make_f16_tensor_from_f64(V_fac, {eff_rank, K});
            art.weight_bytes += u_wt.nbytes() + v_wt.nbytes();
            art.tensors.emplace("lrq_u", std::move(u_wt));
            art.tensors.emplace("lrq_v", std::move(v_wt));
            if (compute_distortion) { U_hat = std::move(U_fac); V_hat = std::move(V_fac); }
        } else {
            std::vector<int8_t> qu, qv;
            std::vector<double> su, sv;
            quantize_row_i8_f16(U_fac, N, eff_rank, qu, su, U_hat);
            quantize_row_i8_f16(V_fac, eff_rank, K, qv, sv, V_hat);
            WeightTensor u_wt = make_i8_tensor(qu, {N, eff_rank});
            WeightTensor us_wt = make_f16_tensor_from_f64(su, {N, 1});
            WeightTensor v_wt = make_i8_tensor(qv, {eff_rank, K});
            WeightTensor vs_wt = make_f16_tensor_from_f64(sv, {eff_rank, 1});
            art.weight_bytes += u_wt.nbytes() + us_wt.nbytes() + v_wt.nbytes() + vs_wt.nbytes();
            art.tensors.emplace("lrq_u", std::move(u_wt));
            art.tensors.emplace("lrq_u_scales", std::move(us_wt));
            art.tensors.emplace("lrq_v", std::move(v_wt));
            art.tensors.emplace("lrq_v_scales", std::move(vs_wt));
            art.int_attrs.emplace_back("lrq_group_size", 0);
        }

        if (compute_distortion) {
            fast_dgemm(false, false, N, K, eff_rank, 1.0, U_hat.data(), eff_rank, V_hat.data(), K, 1.0, W_hat_unrot.data(), K);
            art.distortion = compute_weighted_distortion(W_orig, W_hat_unrot, N, K, H);
        }
    }

    return art;
}

// Compute lower Cholesky L of damped symmetric H (H_reg = L L^T) and K_mat = L^{-1} for Col-Trellis OBQ.
bool compute_trellis_obq_cholesky(
    const std::vector<double>& H,
    int K,
    double damp_ratio,
    std::vector<double>& L_diag,
    std::vector<double>& K_mat
) {
    if (static_cast<int64_t>(H.size()) != static_cast<int64_t>(K) * K || K <= 0) return false;
    double mean_diag = 0.0;
    for (int i = 0; i < K; ++i) mean_diag += std::max(H[static_cast<size_t>(i) * K + i], 0.0);
    mean_diag = std::max(mean_diag / static_cast<double>(K), 1e-8);

    std::vector<double> A(static_cast<size_t>(K) * K, 0.0);
    double damp = damp_ratio * mean_diag;
    for (int attempt = 0; attempt < 6; ++attempt) {
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j <= i; ++j) {
                double v = 0.5 * (H[static_cast<size_t>(i) * K + j] + H[static_cast<size_t>(j) * K + i]);
                if (i == j) v += damp;
                A[static_cast<size_t>(i) * K + j] = v;
                A[static_cast<size_t>(j) * K + i] = v;
            }
        }
        std::vector<double> L;
        if (cholesky_lower(A, K, L)) {
            L_diag.resize(static_cast<size_t>(K));
            for (int i = 0; i < K; ++i) L_diag[static_cast<size_t>(i)] = L[static_cast<size_t>(i) * K + i];
            invert_lower_triangular(L, K, K_mat);
            return true;
        }
        damp *= 10.0;
    }
    return false;
}

std::vector<int> build_trellis_act_order_perm(const std::vector<double>& g_diag, int K, int group_size) {
    const int n_full_g = K / group_size;
    std::vector<int> grp_order(static_cast<size_t>(n_full_g));
    std::iota(grp_order.begin(), grp_order.end(), 0);
    std::sort(grp_order.begin(), grp_order.end(), [&](int a, int b) {
        double ma = -1.0, mb = -1.0;
        for (int c = a * group_size; c < (a + 1) * group_size; ++c) ma = std::max(ma, g_diag[static_cast<size_t>(c)]);
        for (int c = b * group_size; c < (b + 1) * group_size; ++c) mb = std::max(mb, g_diag[static_cast<size_t>(c)]);
        return ma < mb;
    });
    std::vector<int> perm;
    perm.reserve(static_cast<size_t>(K));
    for (int gi : grp_order) {
        std::vector<int> cols(static_cast<size_t>(group_size));
        std::iota(cols.begin(), cols.end(), gi * group_size);
        std::sort(cols.begin(), cols.end(), [&](int a, int b) {
            return g_diag[static_cast<size_t>(a)] < g_diag[static_cast<size_t>(b)];
        });
        perm.insert(perm.end(), cols.begin(), cols.end());
    }
    const int tail_start = n_full_g * group_size;
    if (tail_start < K) {
        std::vector<int> cols(static_cast<size_t>(K - tail_start));
        std::iota(cols.begin(), cols.end(), tail_start);
        std::sort(cols.begin(), cols.end(), [&](int a, int b) {
            return g_diag[static_cast<size_t>(a)] < g_diag[static_cast<size_t>(b)];
        });
        perm.insert(perm.end(), cols.begin(), cols.end());
    }
    return perm;
}

// Quantize linear weight to Output-Axis Bitshift-Trellis (`Col-Trellis`, `trellis_linear`)
// with optional FWHT rotation, whole-group act_order + exact 1-col Reverse-Cholesky OBQ,
// 2-sweep post-Viterbi scale refit, `f16` / `uint8_row` scale packing, and optional LRQ.
std::expected<QuantizedArtifact, std::string> quantize_trellis(
    const std::vector<double>& W_orig,
    int N,
    int K,
    int k_bits,
    int group_size,
    bool use_obq,
    bool use_fwht,
    int req_fwht_bs,
    uint64_t fwht_seed,
    const std::vector<double>* H,
    int lrq_rank = 0,
    int lrq_bits = 8,
    bool compute_distortion = true,
    const PreparedLayer* prepared = nullptr,
    bool use_u8_scales = true,
    int trellis_L = 12,
    int trellis_tile_n = 256,
    std::string_view codebook_mode = "ih4",
    uint32_t trellis_seed = 0x5452454Cu
) {
    if (trellis_L != 10 && trellis_L != 11 && trellis_L != 12 && trellis_L != 14) {
        return std::unexpected("unsupported trellis_L=" + std::to_string(trellis_L) + " (expected 10, 11, 12, or 14)");
    }
    if (k_bits < 2 || k_bits > 6 || k_bits >= trellis_L) {
        return std::unexpected("unsupported trellis k_bits=" + std::to_string(k_bits));
    }
    const int cb_id = (codebook_mode == "gauss_inv") ? 0 : 1;
    const std::string cb_name = (cb_id == 0) ? "gauss_inv" : "ih4";
    const int gs = (group_size <= 0) ? K : std::min(K, group_size);
    const int n_g = (K + gs - 1) / gs;
    const int tile_n = std::max(2, trellis_tile_n);

    int fwht_bs = 0;
    std::vector<int8_t> signs_local;
    const int8_t* signs_ptr = nullptr;
    std::vector<double> W_rot;
    std::vector<double> H_work;
    const std::vector<double>* H_eff = H;

    if (prepared && prepared->N == N && prepared->K == K) {
        fwht_bs = use_fwht ? prepared->fwht_bs : 0;
        if (fwht_bs > 0) {
            signs_ptr = prepared->signs.data();
            W_rot = prepared->W_rot;
            H_eff = prepared->has_H_rot ? &prepared->H_rot : nullptr;
        } else {
            W_rot = W_orig;
        }
    } else {
        fwht_bs = use_fwht ? choose_fwht_block_size(K, req_fwht_bs) : 0;
        W_rot = W_orig;
        if (fwht_bs > 0) {
            signs_local = make_fwht_signs(K, fwht_seed);
            signs_ptr = signs_local.data();
            for (int r = 0; r < N; ++r) {
                fwht_rotate_row_f64(W_rot.data() + static_cast<size_t>(r) * K, K, signs_ptr, fwht_bs);
            }
            if (H && static_cast<int64_t>(H->size()) == static_cast<int64_t>(K) * K) {
                H_work = *H;
                fwht_rotate_hessian_f64(H_work, K, signs_ptr, fwht_bs);
                H_eff = &H_work;
            }
        }
    }

    // Build procedural codebook LUT [1 << L, 2]
    std::vector<float> lut(static_cast<size_t>(1u << trellis_L) * 2u, 0.0f);
    if (int rc = kiri_cpu_trellis_build_lut(trellis_L, cb_id, trellis_seed, lut.data()); rc != 0) {
        return std::unexpected("kiri_cpu_trellis_build_lut failed with rc=" + std::to_string(rc));
    }

    // Optional act_order permutation + lower Cholesky OBQ
    std::vector<double> W_in = W_rot;
    std::vector<int> col_perm;
    std::vector<double> g_diag_perm;
    std::vector<double> L_diag;
    std::vector<double> K_mat;
    bool obq_active = false;

    if (use_obq && H_eff && static_cast<int64_t>(H_eff->size()) == static_cast<int64_t>(K) * K) {
        std::vector<double> g_diag(static_cast<size_t>(K), 0.0);
        for (int c = 0; c < K; ++c) g_diag[static_cast<size_t>(c)] = std::max((*H_eff)[static_cast<size_t>(c) * K + c], 0.0);
        col_perm = build_trellis_act_order_perm(g_diag, K, gs);

        std::vector<double> H_perm(static_cast<size_t>(K) * K, 0.0);
        g_diag_perm.resize(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) {
            const int pi = col_perm[static_cast<size_t>(i)];
            g_diag_perm[static_cast<size_t>(i)] = g_diag[static_cast<size_t>(pi)];
            for (int j = 0; j < K; ++j) {
                H_perm[static_cast<size_t>(i) * K + j] = (*H_eff)[static_cast<size_t>(pi) * K + col_perm[static_cast<size_t>(j)]];
            }
        }
        if (compute_trellis_obq_cholesky(H_perm, K, 0.01, L_diag, K_mat)) {
            obq_active = true;
            for (int r = 0; r < N; ++r) {
                const double* src = W_rot.data() + static_cast<size_t>(r) * K;
                double* dst = W_in.data() + static_cast<size_t>(r) * K;
                for (int c = 0; c < K; ++c) dst[c] = src[col_perm[static_cast<size_t>(c)]];
            }
        } else {
            col_perm.clear();
            g_diag_perm.clear();
        }
    }

    auto calc_tb = [&](int rows) -> int {
        const int steps = (rows + 1) / 2;
        return ((trellis_L - k_bits) + steps * k_bits + 7) / 8;
    };
    const int n_full = N / tile_n;
    const int rem = N % tile_n;
    const int tb_full = calc_tb(tile_n);
    const int tb_last = (rem > 0) ? calc_tb(rem) : 0;
    const size_t code_bytes = static_cast<size_t>(n_full) * K * tb_full +
                              (rem > 0 ? static_cast<size_t>(K) * tb_last : 0) + 4u;

    const double rate = 0.5 * static_cast<double>(k_bits);
    const double rd_scale = std::sqrt(std::max(1.0 - std::pow(2.0, -2.0 * rate), 1e-6));

    std::vector<double> scales(static_cast<size_t>(N) * n_g, 1.0);
    std::vector<uint8_t> codes_packed(code_bytes, 0);
    std::vector<double> out_u(static_cast<size_t>(N) * K, 0.0);

    int rc = kiri_cpu_trellis_col_obq_f64(
        W_in.data(),
        obq_active ? L_diag.data() : nullptr,
        obq_active ? K_mat.data() : nullptr,
        obq_active ? g_diag_perm.data() : nullptr,
        obq_active ? col_perm.data() : nullptr,
        lut.data(),
        N, K, trellis_L, k_bits, tile_n, gs, rd_scale,
        scales.data(),
        codes_packed.data(),
        out_u.data(),
        kiri_cpu_quant_get_num_threads()
    );
    if (rc != 0) {
        return std::unexpected("kiri_cpu_trellis_col_obq_f64 failed with rc=" + std::to_string(rc));
    }

    // Post-Viterbi 2-sweep group-scale refit (Hessian coordinate descent if H_eff available, else closed-form LS)
    if (H_eff && static_cast<int64_t>(H_eff->size()) == static_cast<int64_t>(K) * K) {
        std::vector<double> W_hat_tmp(static_cast<size_t>(N) * K, 0.0);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                W_hat_tmp[static_cast<size_t>(r) * K + c] =
                    out_u[static_cast<size_t>(r) * K + c] * scales[static_cast<size_t>(r) * n_g + (c / gs)];
            }
        }
        std::vector<double> W_g(static_cast<size_t>(N) * K, 0.0);
        std::vector<double> Wh_g(static_cast<size_t>(N) * K, 0.0);
        fast_dgemm(false, false, N, K, K, 1.0, W_rot.data(), K, H_eff->data(), K, 0.0, W_g.data(), K);
        fast_dgemm(false, false, N, K, K, 1.0, W_hat_tmp.data(), K, H_eff->data(), K, 0.0, Wh_g.data(), K);

        std::vector<double> ug(static_cast<size_t>(N) * gs);
        std::vector<double> ug_g(static_cast<size_t>(N) * gs);
        std::vector<double> delta_ug(static_cast<size_t>(N) * gs);
        for (int sw = 0; sw < 2; ++sw) {
            for (int gi = 0; gi < n_g; ++gi) {
                const int c0 = gi * gs;
                const int d = std::min(gs, K - c0);
                for (int r = 0; r < N; ++r) {
                    std::memcpy(ug.data() + static_cast<size_t>(r) * d,
                                out_u.data() + static_cast<size_t>(r) * K + c0,
                                static_cast<size_t>(d) * sizeof(double));
                }
                // ug_g = ug @ H_eff[c0:c0+d, c0:c0+d]
                fast_dgemm(false, false, N, d, d, 1.0, ug.data(), d,
                           H_eff->data() + static_cast<size_t>(c0) * K + c0, K, 0.0, ug_g.data(), d);
                bool any_change = false;
                for (int r = 0; r < N; ++r) {
                    double denom = 0.0, res_dot = 0.0;
                    const double* ugr = ug.data() + static_cast<size_t>(r) * d;
                    const double* uggr = ug_g.data() + static_cast<size_t>(r) * d;
                    const double* wgr = W_g.data() + static_cast<size_t>(r) * K + c0;
                    const double* whgr = Wh_g.data() + static_cast<size_t>(r) * K + c0;
                    for (int j = 0; j < d; ++j) {
                        denom += uggr[j] * ugr[j];
                        res_dot += (wgr[j] - whgr[j]) * ugr[j];
                    }
                    double cur_s = scales[static_cast<size_t>(r) * n_g + gi];
                    double new_s = (denom > 1e-24) ? std::max((cur_s * denom + res_dot) / denom, 1e-8) : cur_s;
                    double delta = new_s - cur_s;
                    if (std::abs(delta) > 0.0) any_change = true;
                    scales[static_cast<size_t>(r) * n_g + gi] = new_s;
                    double* dugr = delta_ug.data() + static_cast<size_t>(r) * d;
                    for (int j = 0; j < d; ++j) dugr[j] = ugr[j] * delta;
                }
                if (any_change) {
                    fast_dgemm(false, false, N, K, d, 1.0, delta_ug.data(), d,
                               H_eff->data() + static_cast<size_t>(c0) * K, K, 1.0, Wh_g.data(), K);
                }
            }
        }
    } else {
        for (int r = 0; r < N; ++r) {
            for (int gi = 0; gi < n_g; ++gi) {
                const int c0 = gi * gs;
                const int c1 = std::min(K, c0 + gs);
                double denom = 0.0, numer = 0.0;
                const double* wr = W_rot.data() + static_cast<size_t>(r) * K;
                const double* ur = out_u.data() + static_cast<size_t>(r) * K;
                for (int c = c0; c < c1; ++c) {
                    denom += ur[c] * ur[c];
                    numer += wr[c] * ur[c];
                }
                if (denom > 1e-24) {
                    scales[static_cast<size_t>(r) * n_g + gi] = std::max(numer / denom, 1e-8);
                }
            }
        }
    }

    QuantizedArtifact art;
    art.target_op = "trellis_linear";
    WeightTensor c_wt = make_u8_tensor(codes_packed, {static_cast<int64_t>(codes_packed.size())});
    art.weight_bytes = c_wt.nbytes();
    art.tensors.emplace("codes", std::move(c_wt));

    const bool pack_u8_scales = use_u8_scales && (n_g >= 2);
    std::vector<double> eff_scales(static_cast<size_t>(N) * n_g, 0.0);
    if (pack_u8_scales) {
        std::vector<uint8_t> u8_scales(static_cast<size_t>(N) * n_g, 0);
        std::vector<double> scale_rows(static_cast<size_t>(N), 1e-6);
        for (int r = 0; r < N; ++r) {
            double rmax = 0.0;
            for (int g = 0; g < n_g; ++g) rmax = std::max(rmax, std::abs(scales[static_cast<size_t>(r) * n_g + g]));
            double rmax_f16 = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(std::max(rmax, 1e-6)))));
            if (!(rmax_f16 > 0.0)) rmax_f16 = 1e-6;
            scale_rows[static_cast<size_t>(r)] = rmax_f16;
            for (int g = 0; g < n_g; ++g) {
                int q = static_cast<int>(std::llround(std::clamp(scales[static_cast<size_t>(r) * n_g + g] / rmax_f16 * 255.0, 0.0, 255.0)));
                if (q < 1 && scales[static_cast<size_t>(r) * n_g + g] > 0.0) q = 1;
                q = std::clamp(q, 0, 255);
                u8_scales[static_cast<size_t>(r) * n_g + g] = static_cast<uint8_t>(q);
                eff_scales[static_cast<size_t>(r) * n_g + g] = static_cast<double>(
                    fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(rmax_f16 * (static_cast<double>(q) / 255.0))))
                );
            }
        }
        WeightTensor s_wt = make_u8_tensor(u8_scales, {N, n_g});
        WeightTensor sr_wt = make_f16_tensor_from_f64(scale_rows, {N, 1});
        art.weight_bytes += s_wt.nbytes() + sr_wt.nbytes();
        art.tensors.emplace("scales", std::move(s_wt));
        art.tensors.emplace("scale_row", std::move(sr_wt));
    } else {
        for (size_t i = 0; i < scales.size(); ++i) {
            eff_scales[i] = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(scales[i]))));
        }
        WeightTensor s_wt = make_f16_tensor_from_f64(scales, {N, n_g});
        art.weight_bytes += s_wt.nbytes();
        art.tensors.emplace("scales", std::move(s_wt));
    }

    if (fwht_bs > 0 && signs_ptr != nullptr) {
        std::vector<int8_t> sg_copy(signs_ptr, signs_ptr + K);
        WeightTensor sg_wt = make_i8_tensor(sg_copy, {K});
        art.weight_bytes += sg_wt.nbytes();
        art.tensors.emplace("fwht_signs", std::move(sg_wt));
        art.int_attrs.emplace_back("fwht_block_size", fwht_bs);
    }

    art.int_attrs.emplace_back("L", trellis_L);
    art.int_attrs.emplace_back("k_bits", k_bits);
    art.int_attrs.emplace_back("tile_n", tile_n);
    art.int_attrs.emplace_back("group_size", gs);
    art.int_attrs.emplace_back("trellis_seed", static_cast<int64_t>(trellis_seed));
    art.str_attrs.emplace_back("codebook_mode", cb_name);

    const bool need_w_hat = compute_distortion || (lrq_rank > 0);
    std::vector<double> W_hat(need_w_hat ? static_cast<size_t>(N) * K : 0, 0.0);
    if (need_w_hat) {
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                W_hat[static_cast<size_t>(r) * K + c] =
                    out_u[static_cast<size_t>(r) * K + c] * eff_scales[static_cast<size_t>(r) * n_g + (c / gs)];
            }
        }
        if (compute_distortion && lrq_rank <= 0) {
            art.distortion = compute_weighted_distortion(W_rot, W_hat, N, K, H_eff);
        }
    }

    // Optional native LRQ residual branch
    const int eff_rank = std::min({std::max(0, lrq_rank), N, K});
    if (eff_rank > 0) {
        std::vector<double> W_hat_unrot = W_hat;
        if (fwht_bs > 0 && signs_ptr != nullptr) {
            for (int r = 0; r < N; ++r) {
                fwht_unrotate_row_f64(W_hat_unrot.data() + static_cast<size_t>(r) * K, K, signs_ptr, fwht_bs);
            }
        }
        std::vector<double> E(static_cast<size_t>(N) * K);
        for (size_t i = 0; i < E.size(); ++i) E[i] = W_orig[i] - W_hat_unrot[i];
        std::vector<double> U_fac, V_fac;
        fit_low_rank_residual(E, N, K, eff_rank, fwht_seed, U_fac, V_fac);
        std::vector<double> U_hat, V_hat;
        if (lrq_bits == 16) {
            WeightTensor u_wt = make_f16_tensor_from_f64(U_fac, {N, eff_rank});
            WeightTensor v_wt = make_f16_tensor_from_f64(V_fac, {eff_rank, K});
            art.weight_bytes += u_wt.nbytes() + v_wt.nbytes();
            art.tensors.emplace("lrq_u", std::move(u_wt));
            art.tensors.emplace("lrq_v", std::move(v_wt));
            if (compute_distortion) { U_hat = std::move(U_fac); V_hat = std::move(V_fac); }
        } else {
            std::vector<int8_t> qu, qv;
            std::vector<double> su, sv;
            quantize_row_i8_f16(U_fac, N, eff_rank, qu, su, U_hat);
            quantize_row_i8_f16(V_fac, eff_rank, K, qv, sv, V_hat);
            WeightTensor u_wt = make_i8_tensor(qu, {N, eff_rank});
            WeightTensor us_wt = make_f16_tensor_from_f64(su, {N, 1});
            WeightTensor v_wt = make_i8_tensor(qv, {eff_rank, K});
            WeightTensor vs_wt = make_f16_tensor_from_f64(sv, {eff_rank, 1});
            art.weight_bytes += u_wt.nbytes() + us_wt.nbytes() + v_wt.nbytes() + vs_wt.nbytes();
            art.tensors.emplace("lrq_u", std::move(u_wt));
            art.tensors.emplace("lrq_u_scales", std::move(us_wt));
            art.tensors.emplace("lrq_v", std::move(v_wt));
            art.tensors.emplace("lrq_v_scales", std::move(vs_wt));
            art.int_attrs.emplace_back("lrq_group_size", 0);
        }
        if (compute_distortion) {
            fast_dgemm(false, false, N, K, eff_rank, 1.0, U_hat.data(), eff_rank, V_hat.data(), K, 1.0, W_hat_unrot.data(), K);
            art.distortion = compute_weighted_distortion(W_orig, W_hat_unrot, N, K, H);
        }
    }

    return art;
}

std::expected<QuantizedArtifact, std::string> quantize_for_mode_prepared(
    QuantMode mode,
    const std::vector<double>& W_orig,
    int N,
    int K,
    int group_size,
    bool use_obq,
    bool use_fwht,
    int fwht_bs,
    uint64_t seed,
    const std::vector<double>* H,
    int lrq_rank,
    int lrq_bits,
    double ecvq_lambda,
    std::string_view effort,
    bool compute_distortion,
    const PreparedLayer* prepared,
    bool use_u8_scales,
    int trellis_L = 12,
    int trellis_tile_n = 256,
    std::string_view trellis_codebook = "ih4",
    uint32_t trellis_seed = 0x5452454Cu
) {
    if (mode == QuantMode::W8) {
        return quantize_scalar_wn(W_orig, N, K, 8, group_size, use_obq, H, compute_distortion,
                                  (prepared && prepared->has_U_orig) ? &prepared->U_orig : nullptr);
    }
    if (mode == QuantMode::W4) {
        return quantize_scalar_wn(W_orig, N, K, 4, group_size, use_obq, H, compute_distortion,
                                  (prepared && prepared->has_U_orig) ? &prepared->U_orig : nullptr);
    }
    int tk = trellis_k_bits(mode);
    if (tk >= 2) {
        return quantize_trellis(W_orig, N, K, tk, group_size, use_obq, use_fwht, fwht_bs, seed, H,
                                lrq_rank, lrq_bits, compute_distortion, prepared, use_u8_scales,
                                trellis_L, trellis_tile_n, trellis_codebook, trellis_seed);
    }
    int k = e8_k_level(mode);
    if (k >= 2) {
        return quantize_e8(W_orig, N, K, k, group_size, use_obq, use_fwht, fwht_bs, seed, H,
                           lrq_rank, lrq_bits, ecvq_lambda, effort, compute_distortion, prepared, use_u8_scales);
    }
    return std::unexpected("unsupported quant mode");
}

std::expected<QuantizedArtifact, std::string> quantize_for_mode(
    QuantMode mode,
    const std::vector<double>& W_orig,
    int N,
    int K,
    int group_size,
    bool use_obq,
    bool use_fwht,
    int fwht_bs,
    uint64_t seed,
    const std::vector<double>* H,
    int lrq_rank,
    int lrq_bits,
    double ecvq_lambda,
    std::string_view effort,
    bool compute_distortion,
    bool use_u8_scales
) {
    return quantize_for_mode_prepared(
        mode, W_orig, N, K, group_size, use_obq, use_fwht, fwht_bs, seed, H,
        lrq_rank, lrq_bits, ecvq_lambda, effort, compute_distortion, nullptr, use_u8_scales
    );
}

struct QuantRule {
    std::string pattern;
    QuantMode mode = QuantMode::W8;
    int lrq_rank = -1; // -1 = inherit global lrq_rank
    size_t specificity = 0;
};

size_t pattern_specificity(std::string_view pat) {
    size_t lit = 0;
    for (char c : pat) if (c != '*' && c != '?') ++lit;
    return lit;
}

// Parse `pat1:mode1[:rank=<r>]|pat2:mode2[:rank=<r>]`
std::vector<QuantRule> parse_quant_rules(std::string_view raw) {
    std::vector<QuantRule> out;
    for (const auto& entry : split_list(raw, '|')) {
        auto parts = split_list(entry, ':');
        if (parts.size() < 2) continue;
        auto m = parse_quant_mode(parts[1]);
        if (!m) continue;
        QuantRule r;
        r.pattern = parts[0];
        r.mode = *m;
        r.specificity = pattern_specificity(r.pattern);
        for (size_t i = 2; i < parts.size(); ++i) {
            if (parts[i].starts_with("rank=")) {
                try { r.lrq_rank = std::stoi(parts[i].substr(5)); } catch (...) {}
            }
        }
        out.push_back(std::move(r));
    }
    return out;
}

const QuantRule* match_quant_rule(std::string_view wkey, const std::vector<QuantRule>& rules) {
    std::string_view mod_key = wkey;
    if (auto p = wkey.rfind(".weight"); p != std::string_view::npos) mod_key = wkey.substr(0, p);
    const QuantRule* best = nullptr;
    for (const auto& r : rules) {
        if (glob_match(r.pattern, wkey) || glob_match(r.pattern, mod_key)) {
            if (!best || r.specificity > best->specificity) best = &r;
        }
    }
    return best;
}

// Multi-Function Graph IR ModulePass: quantizes shared weights ONCE across all functions.
class GraphQuantizePass final : public ModulePass {
public:
    std::string_view name() const override { return "graph-quantize"; }

    std::expected<PreservedAnalyses, std::string> run(IRModule& mod, PassContext& ctx) override {
        if (!mod.weights) return PreservedAnalyses::all();
        auto mode_res = parse_quant_mode(ctx.get_opt("mode", "w8"));
        if (!mode_res) return std::unexpected(mode_res.error());
        const QuantMode base_mode = *mode_res;
        const int group_size = ctx.get_opt_int("group_size", 128);
        const bool use_obq = ctx.get_opt_bool("use_obq", true);
        const bool use_fwht = ctx.get_opt_bool("use_fwht", true);
        const bool shared_fwht = ctx.get_opt_bool("shared_fwht", true);
        const int fwht_bs = ctx.get_opt_int("fwht_block_size", 128);
        const int min_elems = std::max(1, ctx.get_opt_int("min_elements", 256));
        const int base_lrq_rank = std::max(0, ctx.get_opt_int("lrq_rank", 0));
        const int lrq_bits = (ctx.get_opt_int("lrq_bits", 8) == 16) ? 16 : 8;
        const double ecvq_lambda = std::max(0.0, ctx.get_opt_double("ecvq_lambda", 0.0));
        const std::string effort = ctx.get_opt("effort", "balanced");
        const std::string scale_quant = ctx.get_opt("scale_quant", "f16");
        const bool use_u8_scales = (scale_quant == "uint8_row" || scale_quant == "u8_row" || scale_quant == "u8");
        const int trellis_L = ctx.get_opt_int("trellis_L", 12);
        const int trellis_tile_n = ctx.get_opt_int("trellis_tile_n", 256);
        const std::string trellis_codebook = ctx.get_opt("trellis_codebook", "ih4");
        const uint32_t trellis_seed = static_cast<uint32_t>(ctx.get_opt_int("trellis_seed", 0x5452454C));
        const double budget_bytes = ctx.get_opt_double("budget_bytes", 0.0);
        const double budget_ratio = ctx.get_opt_double("budget_ratio", 0.0);
        const double budget_lat = ctx.get_opt_double("budget_latency_us", 0.0);
        const int req_threads = ctx.get_opt_int("threads", 0);
        if (req_threads > 0) kiri_cpu_quant_set_num_threads(req_threads);
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');
        const auto rules = parse_quant_rules(ctx.get_opt("rules", ""));

        struct LinearRef {
            size_t fn_idx = 0;
            OpId oid = INVALID_ID;
            TensorId input_tid = INVALID_ID;
            std::string wkey;
            QuantMode mode = QuantMode::W8;
            int lrq_rank = 0;
            int N = 0;
            int K = 0;
            const std::vector<double>* H = nullptr;
            uint64_t seed = 0x12345678ULL;
        };

        std::vector<LinearRef> refs;

        for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
            const IRFunction& fn = mod.functions[fi];
            for (OpId oid : fn.op_order) {
                const OpNode* op = fn.get_op(oid);
                if (!op || !op->alive || op->op != "linear") continue;
                if (op->inputs.empty() || op->outputs.empty()) continue;
                const auto* in0 = fn.get_tensor(op->inputs[0]);
                const auto* out0 = fn.get_tensor(op->outputs[0]);
                if (!in0 || !out0 || in0->dtype != out0->dtype || !is_floating_dtype(in0->dtype)) continue;
                auto wit = op->weights.find("weight");
                if (wit == op->weights.end()) continue;
                if (is_protected(wit->second, protect)) continue;
                const WeightTensor* wt = mod.weights->find(wit->second);
                if (!wt || wt->shape.size() != 2) continue;
                int N = static_cast<int>(wt->shape[0]);
                int K = static_cast<int>(wt->shape[1]);
                if (static_cast<int64_t>(N) * K < min_elems) continue;

                QuantMode eff_mode = base_mode;
                int eff_lrq = base_lrq_rank;
                if (const QuantRule* matched = match_quant_rule(wit->second, rules)) {
                    eff_mode = matched->mode;
                    if (matched->lrq_rank >= 0) eff_lrq = matched->lrq_rank;
                }
                if (eff_mode == QuantMode::Fp16) continue;

                const std::vector<double>* H = nullptr;
                if (mod.pgo) {
                    if (const auto* st = mod.pgo->find_for_op(*op, &fn); st && st->has_gram() && st->dim == K) {
                        H = &st->gram;
                    }
                }
                refs.push_back(LinearRef{fi, oid, op->inputs[0], wit->second, eff_mode, eff_lrq, N, K, H, 0});
            }
        }
        if (refs.empty()) return PreservedAnalyses::all();

        auto hash_key = [](std::string_view k) -> uint64_t {
            uint64_t seed = 0x9e3779b97f4a7c15ULL;
            for (char ch : k) seed = seed * 131ULL + static_cast<uint8_t>(ch);
            return seed;
        };

        // Shared-input FWHT seed coordination (Union-Find): sibling E8 linears sharing input_tid,
        // K, and fwht_block_size receive the exact same fwht_seed so `shared-fwht` hoists them!
        std::unordered_map<std::string, uint64_t> wkey_seed;
        if (use_fwht && shared_fwht) {
            std::unordered_map<std::string, std::string> uf_parent;
            auto uf_find = [&](auto&& self, const std::string& x) -> std::string {
                auto it = uf_parent.find(x);
                if (it == uf_parent.end()) { uf_parent[x] = x; return x; }
                if (it->second == x) return x;
                return it->second = self(self, it->second);
            };
            auto uf_union = [&](const std::string& a, const std::string& b) {
                std::string ra = uf_find(uf_find, a);
                std::string rb = uf_find(uf_find, b);
                if (ra == rb) return;
                if (ra < rb) uf_parent[rb] = ra;
                else uf_parent[ra] = rb;
            };
            std::unordered_map<std::string, std::string> group_rep;
            for (const auto& ref : refs) {
                bool is_rot_quant = (e8_k_level(ref.mode) >= 2) || (trellis_k_bits(ref.mode) >= 2) || (ref.mode == QuantMode::Auto);
                if (!is_rot_quant) continue;
                int eff_bs = choose_fwht_block_size(ref.K, fwht_bs);
                if (eff_bs <= 0) continue;
                uf_find(uf_find, ref.wkey);
                // Only share FWHT seeds for LRQ-free ops (SharedFwhtPass skips LRQ ops)
                if (ref.lrq_rank > 0) continue;
                std::string gk = std::to_string(ref.fn_idx) + "|" + std::to_string(ref.input_tid) +
                                 "|" + std::to_string(ref.K) + "|" + std::to_string(eff_bs);
                auto [it, inserted] = group_rep.emplace(std::move(gk), ref.wkey);
                if (!inserted) uf_union(it->second, ref.wkey);
            }
            for (const auto& ref : refs) {
                if (uf_parent.contains(ref.wkey)) {
                    wkey_seed[ref.wkey] = hash_key(uf_find(uf_find, ref.wkey));
                } else {
                    wkey_seed[ref.wkey] = hash_key(ref.wkey);
                }
            }
        } else {
            for (const auto& ref : refs) wkey_seed[ref.wkey] = hash_key(ref.wkey);
        }
        for (auto& ref : refs) ref.seed = wkey_seed[ref.wkey];

        struct StoredArtifact {
            std::string target_op;
            std::map<std::string, std::string> weight_keys;
            std::vector<std::pair<std::string, int64_t>> int_attrs;
            std::vector<std::pair<std::string, bool>> bool_attrs;
            std::vector<std::pair<std::string, std::string>> str_attrs;
            size_t weight_bytes = 0;
        };
        std::unordered_map<std::string, StoredArtifact> shared_cache;

        auto store_and_apply = [&](const LinearRef& ref, const std::string& cache_key, QuantizedArtifact* fresh) {
            auto sit = shared_cache.find(cache_key);
            if (sit == shared_cache.end() && fresh != nullptr) {
                StoredArtifact sa;
                sa.target_op = fresh->target_op;
                sa.int_attrs = fresh->int_attrs;
                sa.bool_attrs = fresh->bool_attrs;
                sa.str_attrs = fresh->str_attrs;
                sa.weight_bytes = fresh->weight_bytes;
                for (auto& [role, wt] : fresh->tensors) {
                    sa.weight_keys[role] = mod.weights->add_unique(ref.wkey + "." + role, std::move(wt));
                }
                sit = shared_cache.emplace(cache_key, std::move(sa)).first;
            }
            if (sit == shared_cache.end()) return;
            const StoredArtifact& sa = sit->second;
            IRFunction& fn = mod.functions[ref.fn_idx];
            OpNode* op = fn.get_op(ref.oid);
            if (!op) return;

            std::string bias_key;
            if (auto bit = op->weights.find("bias"); bit != op->weights.end()) bias_key = bit->second;
            size_t old_bytes = 0;
            if (const auto* ow = mod.weights->find(ref.wkey)) old_bytes = ow->nbytes();

            op->op = sa.target_op;
            op->weights = sa.weight_keys;
            if (!bias_key.empty()) {
                if (const auto* bt = mod.weights->find(bias_key)) {
                    if (bt->dtype != KIRI_DTYPE_F32) {
                        if (auto bv = bt->to_f64()) {
                            if (auto bf32 = WeightTensor::from_f64(*bv, bt->shape, KIRI_DTYPE_F32)) {
                                bias_key = mod.weights->add_unique(bias_key + ".f32", std::move(*bf32));
                            }
                        }
                    }
                    op->weights["bias"] = bias_key;
                }
            }
            for (const auto& [k, v] : sa.int_attrs) json_set(op->attrs, k, make_json_int(v));
            for (const auto& [k, v] : sa.bool_attrs) json_set(op->attrs, k, make_json_bool(v));
            for (const auto& [k, v] : sa.str_attrs) json_set(op->attrs, k, make_json_string(v));

            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "graph-quantize", fn.name, ref.oid, sa.target_op,
                "quantized linear " + std::to_string(ref.N) + "x" + std::to_string(ref.K) +
                    " -> " + sa.target_op + (ref.H && use_obq ? " (OBQ)" : "") +
                    (ref.lrq_rank > 0 ? " +LRQ(" + std::to_string(ref.lrq_rank) + ")" : ""),
                0.0, static_cast<int64_t>(sa.weight_bytes) - static_cast<int64_t>(old_bytes)
            });
        };

        bool any_auto = false;
        for (const auto& r : refs) if (r.mode == QuantMode::Auto) { any_auto = true; break; }

        bool changed = false;
        std::vector<LinearRef> auto_refs;
        // Stream fixed-mode layers one at a time without caching all FP64 weights in RAM.
        for (const auto& ref : refs) {
            if (ref.mode == QuantMode::Auto) {
                auto_refs.push_back(ref);
                continue;
            }
            std::string ckey = ref.wkey + "|" + std::string(quant_mode_name(ref.mode)) +
                               "|" + std::to_string(ref.lrq_rank) + "|" + std::to_string(lrq_bits);
            if (shared_cache.contains(ckey)) {
                store_and_apply(ref, ckey, nullptr);
                changed = true;
                continue;
            }
            const WeightTensor* wt = mod.weights->find(ref.wkey);
            if (!wt) continue;
            auto wf = wt->to_f64();
            if (!wf) continue;
            auto art = quantize_for_mode_prepared(
                ref.mode, *wf, ref.N, ref.K,
                group_size, use_obq, use_fwht, fwht_bs, ref.seed, ref.H,
                ref.lrq_rank, lrq_bits, ecvq_lambda, effort, /*compute_distortion=*/false, nullptr, use_u8_scales,
                trellis_L, trellis_tile_n, trellis_codebook, trellis_seed
            );
            if (!art) return std::unexpected(art.error());
            store_and_apply(ref, ckey, &(*art));
            changed = true;
        }

        if (any_auto && !auto_refs.empty()) {
            std::vector<LinearRef> unique_auto;
            std::unordered_map<std::string, size_t> wkey_to_site;
            for (const auto& r : auto_refs) {
                if (!wkey_to_site.contains(r.wkey)) {
                    wkey_to_site[r.wkey] = unique_auto.size();
                    unique_auto.push_back(r);
                }
            }
            const std::vector<QuantMode> pool = {
                QuantMode::E8_1p5, QuantMode::E8_2p0, QuantMode::E8_2p5,
                QuantMode::E8_3p0, QuantMode::W4, QuantMode::W8, QuantMode::Fp16
            };
            std::vector<std::unordered_map<std::string, QuantizedArtifact>> qcache(unique_auto.size());
            std::vector<SiteCandidates> rd_sites;
            double full_bytes = 0.0;

            for (size_t ci = 0; ci < unique_auto.size(); ++ci) {
                const auto& uref = unique_auto[ci];
                const WeightTensor* wt = mod.weights->find(uref.wkey);
                if (!wt) continue;
                auto wf = wt->to_f64();
                if (!wf) continue;

                // Compute FWHT + Cholesky factorization ONCE per unique layer for all 6 candidates!
                PreparedLayer pl = prepare_layer(*wf, uref.N, uref.K, use_obq, use_fwht, fwht_bs, uref.seed, uref.H);

                SiteCandidates sc;
                sc.site_name = "lin_" + std::to_string(ci);
                sc.weight = 1.0;

                double fp16_bytes = static_cast<double>(uref.N) * uref.K * 2.0;
                full_bytes += fp16_bytes;
                double fp16_lat = ctx.tti.spec().launch_overhead_us +
                                  (fp16_bytes / std::max(1.0, ctx.tti.spec().mem_bandwidth_bps)) * 1e6;
                sc.options.push_back(CandidateOption{"fp16", "fp16", fp16_lat, fp16_bytes, 0.0, "{}"});

                for (QuantMode m : pool) {
                    if (m == QuantMode::Fp16) continue;
                    auto art = quantize_for_mode_prepared(
                        m, *wf, uref.N, uref.K,
                        group_size, use_obq, use_fwht, fwht_bs, uref.seed, uref.H,
                        uref.lrq_rank, lrq_bits, ecvq_lambda, effort, /*compute_distortion=*/true, &pl, use_u8_scales
                    );
                    if (!art) continue;
                    std::string mname(quant_mode_name(m));
                    double wb = static_cast<double>(art->weight_bytes);
                    double lat = ctx.tti.spec().launch_overhead_us +
                                 (wb / std::max(1.0, ctx.tti.spec().mem_bandwidth_bps)) * 1e6;
                    sc.options.push_back(CandidateOption{mname, art->target_op, lat, wb, art->distortion, "{}"});
                    qcache[ci].emplace(std::move(mname), std::move(*art));
                }
                rd_sites.push_back(std::move(sc));
            }

            SolverConfig cfg;
            if (budget_lat > 0.0) {
                cfg.objective = OptObjective::Latency;
                cfg.budget_cost = budget_lat;
            } else {
                cfg.objective = OptObjective::Size;
                if (budget_bytes > 0.0) cfg.budget_cost = budget_bytes;
                else if (budget_ratio > 0.0) cfg.budget_cost = full_bytes * budget_ratio;
                else cfg.budget_cost = full_bytes * 0.35;
            }
            auto sol = solve_global_rd(rd_sites, cfg);
            if (!sol) return std::unexpected("graph-quantize auto RD failed: " + sol.error());

            for (const auto& ref : auto_refs) {
                size_t ci = wkey_to_site.at(ref.wkey);
                auto it = sol->selected_option_ids.find("lin_" + std::to_string(ci));
                if (it == sol->selected_option_ids.end() || it->second == "fp16") continue;
                std::string ckey = ref.wkey + "|" + it->second + "|" + std::to_string(ref.lrq_rank) + "|" + std::to_string(lrq_bits);
                auto ait = qcache[ci].find(it->second);
                if (ait != qcache[ci].end()) {
                    store_and_apply(ref, ckey, &ait->second);
                    qcache[ci].erase(ait);
                } else {
                    store_and_apply(ref, ckey, nullptr);
                }
                changed = true;
            }
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

} // namespace

void register_quant_and_pgo_passes(PassRegistry& pass_reg) {
    pass_reg.register_function_pass<GraphConstFoldPass>(
        {"graph-const-fold", {"pgo-const-fold"}, PassPhase::Algebraic,
         "PGO dead/near-constant channel folding into downstream bias", false, 2});
    pass_reg.register_function_pass<GraphWidthCarvePass>(
        {"graph-width-carve", {"pgo-width-carve"}, PassPhase::Structural,
         "PGO/weight-importance RD-guided FFN/MLP width carving", false, 2});
    pass_reg.register_module_pass<GraphQuantizePass>(
        {"graph-quantize", {"quantize-graph"}, PassPhase::Legalize,
         "Native W8/W4/E8/Col-Trellis+LRQ quantization with Cholesky OBQ, FWHT, glob rules & multi-fn sharing", true, 2});
}

namespace quant_detail {

bool glob_match(std::string_view pat, std::string_view text) {
    return ::kiri::compiler::glob_match(pat, text);
}
std::vector<std::string> split_list(std::string_view s, char sep) {
    return ::kiri::compiler::split_list(s, sep);
}
bool is_protected(std::string_view wkey, const std::vector<std::string>& globs) {
    return ::kiri::compiler::is_protected(wkey, globs);
}
std::expected<QuantMode, std::string> parse_quant_mode(std::string_view s) {
    auto r = ::kiri::compiler::parse_quant_mode(s);
    if (!r) return std::unexpected(r.error());
    return static_cast<QuantMode>(static_cast<int>(*r));
}
std::string_view quant_mode_name(QuantMode m) {
    return ::kiri::compiler::quant_mode_name(static_cast<::kiri::compiler::QuantMode>(static_cast<int>(m)));
}
std::vector<QuantRule> parse_quant_rules(std::string_view raw) {
    auto rs = ::kiri::compiler::parse_quant_rules(raw);
    std::vector<QuantRule> out;
    out.reserve(rs.size());
    for (auto& r : rs) {
        out.push_back(QuantRule{
            std::move(r.pattern),
            static_cast<QuantMode>(static_cast<int>(r.mode)),
            r.lrq_rank,
            r.specificity,
        });
    }
    return out;
}
const QuantRule* match_quant_rule(std::string_view wkey, const std::vector<QuantRule>& rules) {
    std::string_view mod_key = wkey;
    if (auto p = wkey.rfind(".weight"); p != std::string_view::npos) mod_key = wkey.substr(0, p);
    const QuantRule* best = nullptr;
    for (const auto& r : rules) {
        if (::kiri::compiler::glob_match(r.pattern, wkey) || ::kiri::compiler::glob_match(r.pattern, mod_key)) {
            if (!best || r.specificity > best->specificity) best = &r;
        }
    }
    return best;
}
bool compute_gptq_hinv_upper(const std::vector<double>& H, int K, double damp_ratio, std::vector<double>& U) {
    return ::kiri::compiler::compute_gptq_hinv_upper(H, K, damp_ratio, U);
}
WeightTensor make_f16_tensor_from_f64(const std::vector<double>& vals, std::vector<int64_t> shape) {
    return ::kiri::compiler::make_f16_tensor_from_f64(vals, std::move(shape));
}
std::expected<QuantizedArtifact, std::string> quantize_scalar_wn(
    const std::vector<double>& W_orig, int N, int K, int bits, int group_size,
    bool use_obq, const std::vector<double>* H, bool compute_distortion
) {
    auto r = ::kiri::compiler::quantize_scalar_wn(W_orig, N, K, bits, group_size, use_obq, H, compute_distortion, nullptr);
    if (!r) return std::unexpected(r.error());
    QuantizedArtifact out;
    out.target_op = std::move(r->target_op);
    out.tensors = std::move(r->tensors);
    out.int_attrs = std::move(r->int_attrs);
    out.bool_attrs = std::move(r->bool_attrs);
    out.str_attrs = std::move(r->str_attrs);
    out.distortion = r->distortion;
    out.weight_bytes = r->weight_bytes;
    return out;
}
std::expected<QuantizedArtifact, std::string> quantize_for_mode(
    QuantMode mode, const std::vector<double>& W_orig, int N, int K, int group_size,
    bool use_obq, bool use_fwht, int fwht_bs, uint64_t seed, const std::vector<double>* H,
    int lrq_rank, int lrq_bits, double ecvq_lambda, std::string_view effort, bool compute_distortion,
    bool use_u8_scales
) {
    auto r = ::kiri::compiler::quantize_for_mode(
        static_cast<::kiri::compiler::QuantMode>(static_cast<int>(mode)),
        W_orig, N, K, group_size, use_obq, use_fwht, fwht_bs, seed, H,
        lrq_rank, lrq_bits, ecvq_lambda, effort, compute_distortion, use_u8_scales
    );
    if (!r) return std::unexpected(r.error());
    QuantizedArtifact out;
    out.target_op = std::move(r->target_op);
    out.tensors = std::move(r->tensors);
    out.int_attrs = std::move(r->int_attrs);
    out.bool_attrs = std::move(r->bool_attrs);
    out.str_attrs = std::move(r->str_attrs);
    out.distortion = r->distortion;
    out.weight_bytes = r->weight_bytes;
    return out;
}
std::expected<WeightTensor, std::string> slice_weight_rows_cols(
    const WeightTensor& wt, const std::vector<int64_t>* keep_rows, const std::vector<int64_t>* keep_cols
) {
    return ::kiri::compiler::slice_weight_rows_cols(wt, keep_rows, keep_cols);
}

} // namespace quant_detail

} // namespace kiri::compiler
