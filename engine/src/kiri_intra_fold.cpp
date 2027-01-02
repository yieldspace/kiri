/*
 * kiri_intra_fold.cpp — C++23 Zero-Distillation Intra-Layer Structural Folding & Gauge Core.
 *
 * Uses Apple Accelerate / CBLAS / LAPACK when linked, with exact zero-dependency C++23
 * multithreaded fallbacks (Cholesky, Jacobi Eigendecomposition, Orthogonal Procrustes SVD).
 */

#include "kiri_intra_fold.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

#if defined(KIRI_USE_ACCELERATE)
#  include <Accelerate/Accelerate.h>
#elif defined(KIRI_USE_CBLAS) || defined(KIRI_USE_LAPACK)
extern "C" {
void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
            const double* beta, double* c, const int* ldc);
#  if defined(KIRI_USE_LAPACK)
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda, double* b, const int* ldb, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, double* a, const int* lda, double* s, double* u, const int* ldu, double* vt, const int* ldvt, double* work, const int* lwork, int* info);
#  endif
}
#endif

namespace kiri::compiler {

namespace {

static int worker_count(int work_items) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    if (hw > 16) hw = 16;
    return std::min(hw, std::max(1, work_items));
}

template <typename Fn>
static void parallel_for_rows(int total_rows, int min_per_thread, Fn&& fn) {
    if (total_rows <= 0) return;
    int nt = worker_count(total_rows / std::max(1, min_per_thread));
    if (nt <= 1) {
        fn(0, total_rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        int r0 = (t * total_rows) / nt;
        int r1 = ((t + 1) * total_rows) / nt;
        pool.emplace_back([r0, r1, &fn]() { fn(r0, r1); });
    }
    fn(0, total_rows / nt);
    for (auto& th : pool) th.join();
}

/* C = A * B (row-major FP64): A[M, K], B[K, N], C[M, N] */
static void dgemm_nn(int M, int N, int K, const double* A, const double* B, double* C) {
#if defined(KIRI_USE_ACCELERATE)
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0, A, K, B, N, 0.0, C, N);
#elif defined(KIRI_USE_CBLAS)
    char t = 'N';
    double one = 1.0, zero = 0.0;
    dgemm_(&t, &t, &N, &M, &K, &one, B, &N, A, &K, &zero, C, &N);
#else
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0);
    parallel_for_rows(M, 16, [&](int r0, int r1) {
        for (int i = r0; i < r1; ++i) {
            double* ci = C + static_cast<size_t>(i) * N;
            const double* ai = A + static_cast<size_t>(i) * K;
            for (int k = 0; k < K; ++k) {
                const double a = ai[k];
                const double* bk = B + static_cast<size_t>(k) * N;
                for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
            }
        }
    });
#endif
}

/* C = A^T * B (row-major FP64): A[K, M], B[K, N], C[M, N] */
static void dgemm_tn(int M, int N, int K, const double* A, const double* B, double* C) {
#if defined(KIRI_USE_ACCELERATE)
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, M, N, K, 1.0, A, M, B, N, 0.0, C, N);
#elif defined(KIRI_USE_CBLAS)
    char tn = 'N', tt = 'T';
    double one = 1.0, zero = 0.0;
    dgemm_(&tn, &tt, &N, &M, &K, &one, B, &N, A, &M, &zero, C, &N);
#else
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0);
    parallel_for_rows(M, 16, [&](int r0, int r1) {
        for (int k = 0; k < K; ++k) {
            const double* ak = A + static_cast<size_t>(k) * M;
            const double* bk = B + static_cast<size_t>(k) * N;
            for (int i = r0; i < r1; ++i) {
                const double a = ak[i];
                double* ci = C + static_cast<size_t>(i) * N;
                for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
            }
        }
    });
#endif
}

/* C = A * B^T (row-major FP64): A[M, K], B[N, K], C[M, N] */
static void dgemm_nt(int M, int N, int K, const double* A, const double* B, double* C) {
#if defined(KIRI_USE_ACCELERATE)
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0, A, K, B, K, 0.0, C, N);
#elif defined(KIRI_USE_CBLAS)
    char tt = 'T', tn = 'N';
    double one = 1.0, zero = 0.0;
    dgemm_(&tt, &tn, &N, &M, &K, &one, B, &K, A, &K, &zero, C, &N);
#else
    parallel_for_rows(M, 16, [&](int r0, int r1) {
        for (int i = r0; i < r1; ++i) {
            const double* ai = A + static_cast<size_t>(i) * K;
            double* ci = C + static_cast<size_t>(i) * N;
            for (int j = 0; j < N; ++j) {
                const double* bj = B + static_cast<size_t>(j) * K;
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += ai[k] * bj[k];
                ci[j] = acc;
            }
        }
    });
#endif
}

/* Portable in-place lower Cholesky: A = L * L^T (row-major, n x n). Returns true on SPD success. */
static bool cholesky_lower_f64(double* A, int n) {
#if defined(KIRI_USE_ACCELERATE) || (defined(KIRI_USE_CBLAS) && defined(KIRI_USE_LAPACK))
    // Row-major lower L == column-major upper U!
    char uplo = 'U';
    int nn = n;
    int info = 0;
    dpotrf_(&uplo, &nn, A, &nn, &info);
    if (info != 0) return false;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) A[static_cast<size_t>(i) * n + j] = 0.0;
    }
    return true;
#else
    // Right-looking parallel Cholesky (fast multi-core outer-product update)
    for (int k = 0; k < n; ++k) {
        double diag = A[static_cast<size_t>(k) * n + k];
        if (!(diag > 0.0) || !std::isfinite(diag)) return false;
        double lkk = std::sqrt(diag);
        A[static_cast<size_t>(k) * n + k] = lkk;
        double inv = 1.0 / lkk;
        for (int i = k + 1; i < n; ++i) {
            A[static_cast<size_t>(i) * n + k] *= inv;
        }
        int rem = n - (k + 1);
        if (rem > 0) {
            parallel_for_rows(rem, 32, [&](int r0, int r1) {
                for (int off = r0; off < r1; ++off) {
                    int i = k + 1 + off;
                    double* ai = A + static_cast<size_t>(i) * n;
                    double lik = ai[k];
                    for (int j = k + 1; j <= i; ++j) {
                        ai[j] -= lik * A[static_cast<size_t>(j) * n + k];
                    }
                }
            });
        }
        for (int j = k + 1; j < n; ++j) A[static_cast<size_t>(k) * n + j] = 0.0;
    }
    return true;
#endif
}

/* Solve (L * L^T) * X = B where L is lower-triangular [n, n] and B is [nrhs, n] (each row is a RHS!).
 * Output overwrites B in-place so each row `r` satisfies `(L L^T) out[r]^T = in[r]^T`. */
static void cholesky_solve_rows_f64(const double* L, int n, double* B_rows, int nrhs) {
#if defined(KIRI_USE_ACCELERATE) || (defined(KIRI_USE_CBLAS) && defined(KIRI_USE_LAPACK))
    // In column-major view, B_rows [nrhs, n] row-major is [n, nrhs] column-major, and lower L row-major is upper U col-major!
    char uplo = 'U';
    int nn = n;
    int nh = nrhs;
    int info = 0;
    dpotrs_(&uplo, &nn, &nh, const_cast<double*>(L), &nn, B_rows, &nn, &info);
#else
    parallel_for_rows(nrhs, 8, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            double* x = B_rows + static_cast<size_t>(r) * n;
            // Forward solve L y = x
            for (int i = 0; i < n; ++i) {
                const double* li = L + static_cast<size_t>(i) * n;
                double s = x[i];
                for (int k = 0; k < i; ++k) s -= li[k] * x[k];
                x[i] = s / li[i];
            }
            // Backward solve L^T z = y
            for (int i = n - 1; i >= 0; --i) {
                double s = x[i];
                for (int k = i + 1; k < n; ++k) s -= L[static_cast<size_t>(k) * n + i] * x[k];
                x[i] = s / L[static_cast<size_t>(i) * n + i];
            }
        }
    });
#endif
}

/* Symmetric eigendecomposition of row-major symmetric A[n, n]:
 * Returns eigenvalues sorted DESCENDING in `evals[n]` and corresponding eigenvectors as
 * ROWS of `evecs[n, n]` (i.e. `evecs[k, :]` is eigenvector k, `A @ v_k = evals[k] * v_k`). */
static bool sym_eigen_desc_f64(const double* A_in, int n, std::vector<double>& evals, std::vector<double>& evecs_rows) {
    evals.assign(static_cast<size_t>(n), 0.0);
    evecs_rows.assign(static_cast<size_t>(n) * n, 0.0);
    if (n <= 0) return false;

#if defined(KIRI_USE_ACCELERATE) || defined(KIRI_USE_LAPACK)
    // Symmetric matrix is identical in row-major and col-major!
    // dsyevd_ outputs eigenvectors in columns of A_col == ROWS of A_row, ascending!
    std::vector<double> a(A_in, A_in + static_cast<size_t>(n) * n);
    std::vector<double> w(static_cast<size_t>(n), 0.0);
    char jobz = 'V';
    char uplo = 'U';
    int nn = n;
    int lwork = -1;
    int liwork = -1;
    double wkopt = 0.0;
    int iwkopt = 0;
    int info = 0;
    dsyevd_(&jobz, &uplo, &nn, a.data(), &nn, w.data(), &wkopt, &lwork, &iwkopt, &liwork, &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(wkopt) + 1);
    liwork = std::max(1, iwkopt + 1);
    std::vector<double> work(static_cast<size_t>(lwork));
    std::vector<int> iwork(static_cast<size_t>(liwork));
    dsyevd_(&jobz, &uplo, &nn, a.data(), &nn, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) return false;
    // Reverse ascending -> descending; in col-major, col k is row k in row-major buffer `a`!
    for (int k = 0; k < n; ++k) {
        int src = n - 1 - k;
        evals[k] = w[src];
        std::memcpy(
            evecs_rows.data() + static_cast<size_t>(k) * n,
            a.data() + static_cast<size_t>(src) * n,
            static_cast<size_t>(n) * sizeof(double)
        );
    }
    return true;
#else
    // Portable cyclic Jacobi eigendecomposition (exact to machine precision, fast for n <= 2048)
    std::vector<double> a(A_in, A_in + static_cast<size_t>(n) * n);
    std::vector<double> v(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i) * n + i] = 1.0;

    const int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_max = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = a[static_cast<size_t>(p) * n + q];
                double abs_apq = std::abs(apq);
                if (abs_apq > off_max) off_max = abs_apq;
                if (abs_apq < 1e-14) continue;
                double app = a[static_cast<size_t>(p) * n + p];
                double aqq = a[static_cast<size_t>(q) * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                a[static_cast<size_t>(p) * n + p] = app - t * apq;
                a[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                a[static_cast<size_t>(p) * n + q] = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;
                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = a[static_cast<size_t>(k) * n + p];
                    double akq = a[static_cast<size_t>(k) * n + q];
                    double np = c * akp - s * akq;
                    double nq = s * akp + c * akq;
                    a[static_cast<size_t>(k) * n + p] = a[static_cast<size_t>(p) * n + k] = np;
                    a[static_cast<size_t>(k) * n + q] = a[static_cast<size_t>(q) * n + k] = nq;
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = v[static_cast<size_t>(k) * n + p];
                    double vkq = v[static_cast<size_t>(k) * n + q];
                    v[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    v[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if (off_max < 1e-13) break;
    }
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return a[static_cast<size_t>(i) * n + i] > a[static_cast<size_t>(j) * n + j];
    });
    for (int k = 0; k < n; ++k) {
        int idx = order[k];
        evals[k] = a[static_cast<size_t>(idx) * n + idx];
        for (int r = 0; r < n; ++r) {
            evecs_rows[static_cast<size_t>(k) * n + r] = v[static_cast<size_t>(r) * n + idx];
        }
    }
    return true;
#endif
}

/* Orthogonal Procrustes for row-vector activations A[T, d], B[T, d]:
 * Finds `R in O(d)` maximizing `<A, B @ R^T> = tr(R @ (B^T @ A))`.
 * Returns `(R[d, d] row-major, aligned_cosine)`. */
static double orthogonal_procrustes_f64(
    const double* cross_ab, // [d, d] = A^T @ B
    int d,
    double norm_a,
    double norm_b,
    std::vector<double>& out_R // [d, d] row-major
) {
    out_R.assign(static_cast<size_t>(d) * d, 0.0);
    double s_sum = 0.0;
#if defined(KIRI_USE_ACCELERATE) || defined(KIRI_USE_LAPACK)
    // Column-major view of row-major `cross_ab` is `cross_ab^T`!
    // SVD(cross_ab^T) = U_c * S * VT_c  =>  cross_ab = VT_c^T * S * U_c^T
    // So U_row = VT_c^T, VT_row = U_c^T, and R = U_row * VT_row = (U_c * VT_c)^T!
    std::vector<double> a_col(cross_ab, cross_ab + static_cast<size_t>(d) * d);
    std::vector<double> S(static_cast<size_t>(d), 0.0);
    std::vector<double> U_c(static_cast<size_t>(d) * d, 0.0);
    std::vector<double> VT_c(static_cast<size_t>(d) * d, 0.0);
    char job = 'A';
    int dd = d;
    int lwork = -1;
    double wkopt = 0.0;
    int info = 0;
    dgesvd_(&job, &job, &dd, &dd, a_col.data(), &dd, S.data(), U_c.data(), &dd, VT_c.data(), &dd, &wkopt, &lwork, &info);
    if (info == 0) {
        lwork = std::max(1, static_cast<int>(wkopt) + 1);
        std::vector<double> work(static_cast<size_t>(lwork));
        dgesvd_(&job, &job, &dd, &dd, a_col.data(), &dd, S.data(), U_c.data(), &dd, VT_c.data(), &dd, work.data(), &lwork, &info);
    }
    if (info == 0) {
        // Compute R_row = (U_c * VT_c)^T where U_c and VT_c are col-major [d, d]:
        // Note: in row-major memory, U_c stores U_c^T and VT_c stores VT_c^T.
        // We want R = U_row * VT_row = (VT_c^T) * (U_c^T) = (row-major VT_c) * (row-major U_c)!
        dgemm_nn(d, d, d, VT_c.data(), U_c.data(), out_R.data());
        for (int i = 0; i < d; ++i) s_sum += std::max(0.0, S[i]);
        double denom = std::max(norm_a * norm_b, 1e-12);
        return s_sum / denom;
    }
#endif
    // Fallback via symmetric eigendecomposition of M = cross^T @ cross (polar decomposition):
    // M = V S^2 V^T => R = cross @ V @ S^{-1} @ V^T (handles singular directions cleanly via Gram-Schmidt)
    std::vector<double> mtm(static_cast<size_t>(d) * d, 0.0);
    dgemm_tn(d, d, d, cross_ab, cross_ab, mtm.data());
    std::vector<double> evals, v_rows;
    sym_eigen_desc_f64(mtm.data(), d, evals, v_rows);
    // U_cols[k] = cross @ v_rows[k] / sqrt(evals[k])
    std::vector<double> u_rows(static_cast<size_t>(d) * d, 0.0);
    int rank = 0;
    for (int k = 0; k < d; ++k) {
        double ev = std::max(0.0, evals[k]);
        double sv = std::sqrt(ev);
        s_sum += sv;
        if (sv > 1e-10) {
            double inv_s = 1.0 / sv;
            for (int i = 0; i < d; ++i) {
                double acc = 0.0;
                const double* ci = cross_ab + static_cast<size_t>(i) * d;
                const double* vk = v_rows.data() + static_cast<size_t>(k) * d;
                for (int j = 0; j < d; ++j) acc += ci[j] * vk[j];
                u_rows[static_cast<size_t>(k) * d + i] = acc * inv_s;
            }
            ++rank;
        }
    }
    // Complete orthonormal basis for any zero singular values
    for (int k = rank; k < d; ++k) {
        double* uk = u_rows.data() + static_cast<size_t>(k) * d;
        for (int e = 0; e < d; ++e) {
            std::fill(uk, uk + d, 0.0);
            uk[e] = 1.0;
            for (int prev = 0; prev < k; ++prev) {
                const double* up = u_rows.data() + static_cast<size_t>(prev) * d;
                double dot = 0.0;
                for (int i = 0; i < d; ++i) dot += uk[i] * up[i];
                for (int i = 0; i < d; ++i) uk[i] -= dot * up[i];
            }
            double n2 = 0.0;
            for (int i = 0; i < d; ++i) n2 += uk[i] * uk[i];
            if (n2 > 1e-8) {
                double inv = 1.0 / std::sqrt(n2);
                for (int i = 0; i < d; ++i) uk[i] *= inv;
                break;
            }
        }
    }
    // R = sum_k u_k * v_k^T = U_rows^T @ V_rows
    dgemm_tn(d, d, d, u_rows.data(), v_rows.data(), out_R.data());
    double denom = std::max(norm_a * norm_b, 1e-12);
    return s_sum / denom;
}

static std::vector<std::vector<int>> balanced_cluster_assignment(const double* sim, int n, int target_groups) {
    int m = n / target_groups;
    std::vector<std::vector<int>> clusters;
    if (m == 1) {
        for (int i = 0; i < n; ++i) clusters.push_back({i});
        return clusters;
    }
    if (m == 2 && n <= 16) {
        const int full = (1 << n) - 1;
        std::vector<double> dp(static_cast<size_t>(1 << n), -1e18);
        std::vector<std::pair<int, int>> choice(static_cast<size_t>(1 << n), {-1, -1});
        dp[0] = 0.0;
        for (int mask = 1; mask <= full; ++mask) {
            if (__builtin_popcount(static_cast<unsigned>(mask)) & 1) continue;
            int lsb = mask & -mask;
            int i = __builtin_ctz(static_cast<unsigned>(lsb));
            int rem = mask ^ lsb;
            double best_v = -1e18;
            int best_j = -1;
            for (int sub = rem; sub; sub &= (sub - 1)) {
                int lb = sub & -sub;
                int j = __builtin_ctz(static_cast<unsigned>(lb));
                double cand = dp[static_cast<size_t>(rem ^ lb)] + sim[static_cast<size_t>(i) * n + j];
                if (cand > best_v) {
                    best_v = cand;
                    best_j = j;
                }
            }
            dp[static_cast<size_t>(mask)] = best_v;
            choice[static_cast<size_t>(mask)] = {i, best_j};
        }
        int cur = full;
        while (cur) {
            auto [i, j] = choice[static_cast<size_t>(cur)];
            clusters.push_back({i, j});
            cur ^= (1 << i) | (1 << j);
        }
        std::sort(clusters.begin(), clusters.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
        return clusters;
    }

    std::vector<uint8_t> used(static_cast<size_t>(n), 0);
    int used_cnt = 0;
    while (used_cnt < n) {
        std::vector<int> rem;
        for (int i = 0; i < n; ++i) if (!used[i]) rem.push_back(i);
        if (static_cast<int>(rem.size()) <= m) {
            clusters.push_back(rem);
            break;
        }
        int best_a = rem[0], best_b = rem[1];
        double best_s = -1e18;
        for (size_t ia = 0; ia < rem.size(); ++ia) {
            for (size_t ib = ia + 1; ib < rem.size(); ++ib) {
                double sv = sim[static_cast<size_t>(rem[ia]) * n + rem[ib]];
                if (sv > best_s) { best_s = sv; best_a = rem[ia]; best_b = rem[ib]; }
            }
        }
        std::vector<int> cl = {best_a, best_b};
        used[best_a] = 1; used[best_b] = 1; used_cnt += 2;
        while (static_cast<int>(cl.size()) < m) {
            int best_c = -1;
            double best_sc = -1e18;
            for (int c = 0; c < n; ++c) {
                if (used[c]) continue;
                double sc = 0.0;
                for (int u : cl) sc += sim[static_cast<size_t>(c) * n + u];
                sc /= static_cast<double>(cl.size());
                if (sc > best_sc) { best_sc = sc; best_c = c; }
            }
            cl.push_back(best_c);
            used[best_c] = 1;
            ++used_cnt;
        }
        std::sort(cl.begin(), cl.end());
        clusters.push_back(std::move(cl));
    }
    std::sort(clusters.begin(), clusters.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
    return clusters;
}

static double median_of(std::vector<double> vals) {
    if (vals.empty()) return 1.0;
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    return vals[mid];
}

} // namespace

/* =========================================================================
 * 1. Smooth-SwiGLU Lossless Gauge Smoothing
 * ========================================================================= */

SmoothSwiGLUResult smooth_swiglu_gauge_f32(
    const float* rms_in,
    const float* w_down,
    int d_out,
    int d_ff,
    float alpha,
    int group_size,
    float clamp_min,
    float clamp_max
) {
    SmoothSwiGLUResult res;
    if (!rms_in || !w_down || d_out <= 0 || d_ff <= 0) return res;
    res.scales.assign(static_cast<size_t>(d_ff), 1.0f);

    std::vector<double> rms(static_cast<size_t>(d_ff), 0.0);
    std::vector<double> w_col(static_cast<size_t>(d_ff), 1e-6);
    for (int k = 0; k < d_ff; ++k) rms[k] = std::max(static_cast<double>(rms_in[k]), 1e-6);

    for (int i = 0; i < d_out; ++i) {
        const float* row = w_down + static_cast<size_t>(i) * d_ff;
        for (int k = 0; k < d_ff; ++k) {
            double v = std::abs(static_cast<double>(row[k]));
            if (v > w_col[k]) w_col[k] = v;
        }
    }

    int gs = std::clamp(group_size, 1, d_ff);
    std::vector<double> ref_r(static_cast<size_t>(d_ff), 1.0);
    std::vector<double> ref_w(static_cast<size_t>(d_ff), 1.0);
    if (d_ff % gs == 0) {
        for (int g0 = 0; g0 < d_ff; g0 += gs) {
            std::vector<double> rv(rms.begin() + g0, rms.begin() + g0 + gs);
            std::vector<double> wv(w_col.begin() + g0, w_col.begin() + g0 + gs);
            double mr = std::max(median_of(std::move(rv)), 1e-6);
            double mw = std::max(median_of(std::move(wv)), 1e-6);
            for (int k = g0; k < g0 + gs; ++k) {
                ref_r[k] = mr;
                ref_w[k] = mw;
            }
        }
    } else {
        double mr = std::max(median_of(rms), 1e-6);
        double mw = std::max(median_of(w_col), 1e-6);
        std::fill(ref_r.begin(), ref_r.end(), mr);
        std::fill(ref_w.begin(), ref_w.end(), mw);
    }

    double a = static_cast<double>(alpha);
    double b = std::max(0.0, 1.0 - a);
    double lo = static_cast<double>(clamp_min);
    double hi = static_cast<double>(clamp_max);

    std::vector<double> rms_after(static_cast<size_t>(d_ff), 0.0);
    double max_before = 0.0, max_after = 0.0;
    for (int k = 0; k < d_ff; ++k) {
        double s = std::pow(rms[k] / ref_r[k], a) / std::pow(w_col[k] / ref_w[k], b);
        s = std::clamp(s, lo, hi);
        res.scales[k] = static_cast<float>(s);
        rms_after[k] = rms[k] / s;
        if (rms[k] > max_before) max_before = rms[k];
        if (rms_after[k] > max_after) max_after = rms_after[k];
    }
    res.spike_ratio_before = max_before / std::max(median_of(rms), 1e-8);
    res.spike_ratio_after = max_after / std::max(median_of(rms_after), 1e-8);
    return res;
}

/* =========================================================================
 * 2. Tikhonov-Anchored Closed-Form FP64 Ridge Solver
 * ========================================================================= */

bool anchored_ridge_solve_f64(
    const double* xtx,
    const double* ytx,
    const double* w_init,
    int n_out,
    int n_in,
    double damp_rel,
    double* out_w
) {
    if (!xtx || !ytx || !w_init || !out_w || n_out <= 0 || n_in <= 0) return false;
    const size_t nn = static_cast<size_t>(n_in) * n_in;
    std::vector<double> H(nn, 0.0);
    double diag_sum = 0.0;
    for (int i = 0; i < n_in; ++i) {
        for (int j = 0; j < n_in; ++j) {
            H[static_cast<size_t>(i) * n_in + j] = 0.5 * (
                xtx[static_cast<size_t>(i) * n_in + j] + xtx[static_cast<size_t>(j) * n_in + i]
            );
        }
        diag_sum += std::max(0.0, H[static_cast<size_t>(i) * n_in + i]);
    }
    double mean_d = std::max(diag_sum / static_cast<double>(n_in), 1e-12);
    double lam = std::max(damp_rel * mean_d, 1e-8);

    std::vector<double> L(nn, 0.0);
    bool ok = false;
    double cur_lam = lam;
    for (int attempt = 0; attempt < 6; ++attempt) {
        L = H;
        for (int i = 0; i < n_in; ++i) L[static_cast<size_t>(i) * n_in + i] += cur_lam;
        if (cholesky_lower_f64(L.data(), n_in)) {
            ok = true;
            break;
        }
        cur_lam *= 10.0;
    }
    if (!ok) return false;

    const size_t mn = static_cast<size_t>(n_out) * n_in;
    for (size_t idx = 0; idx < mn; ++idx) {
        out_w[idx] = ytx[idx] + cur_lam * w_init[idx];
    }
    cholesky_solve_rows_f64(L.data(), n_in, out_w, n_out);
    return true;
}

/* =========================================================================
 * 3. Intra-Layer GQA / MHA KV-Head Folding
 * ========================================================================= */

FoldKVHeadsResult fold_kv_heads_f32(
    const float* k_act,
    const float* v_act,
    int T,
    const float* w_q,
    const float* b_q,
    const float* w_k,
    const float* b_k,
    const float* w_v,
    const float* b_v,
    const float* w_o,
    int n_q,
    int n_kv,
    int keep_kv,
    int dh,
    int d_in,
    int d_out,
    float k_weight,
    float v_weight,
    bool align_v_procrustes,
    float* out_w_q,
    float* out_b_q,
    float* out_w_k,
    float* out_b_k,
    float* out_w_v,
    float* out_b_v,
    float* out_w_o
) {
    FoldKVHeadsResult res;
    if (!k_act || !v_act || !w_q || !w_k || !w_v || !w_o || !out_w_q || !out_w_k || !out_w_v || !out_w_o) return res;
    if (T <= 0 || n_kv <= keep_kv || keep_kv <= 0 || n_kv % keep_kv != 0 || n_q % keep_kv != 0) return res;

    // Extract per-head contiguous [T, dh] FP64 matrices & energies
    std::vector<std::vector<double>> K_h(static_cast<size_t>(n_kv), std::vector<double>(static_cast<size_t>(T) * dh));
    std::vector<std::vector<double>> V_h(static_cast<size_t>(n_kv), std::vector<double>(static_cast<size_t>(T) * dh));
    std::vector<double> k_energy(static_cast<size_t>(n_kv), 1e-8);
    std::vector<double> v_energy(static_cast<size_t>(n_kv), 1e-8);
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < n_kv; ++g) {
            const float* ks = k_act + (static_cast<size_t>(t) * n_kv + g) * dh;
            const float* vs = v_act + (static_cast<size_t>(t) * n_kv + g) * dh;
            double* kd = K_h[g].data() + static_cast<size_t>(t) * dh;
            double* vd = V_h[g].data() + static_cast<size_t>(t) * dh;
            double ke = 0.0, ve = 0.0;
            for (int c = 0; c < dh; ++c) {
                double kv = static_cast<double>(ks[c]);
                double vv = static_cast<double>(vs[c]);
                kd[c] = kv;
                vd[c] = vv;
                ke += kv * kv;
                ve += vv * vv;
            }
            k_energy[g] += ke;
            v_energy[g] += ve;
        }
    }

    // 1. Pairwise KV-head similarity matrix + cached Procrustes rotations
    std::vector<double> sim(static_cast<size_t>(n_kv) * n_kv, 1.0);
    std::vector<std::vector<double>> rots(static_cast<size_t>(n_kv) * n_kv);
    std::vector<double> cross(static_cast<size_t>(dh) * dh);
    for (int a = 0; a < n_kv; ++a) {
        double na_k = std::sqrt(k_energy[a]);
        double na_v = std::sqrt(v_energy[a]);
        for (int b = a + 1; b < n_kv; ++b) {
            double nb_k = std::sqrt(k_energy[b]);
            double nb_v = std::sqrt(v_energy[b]);
            double dot_k = 0.0;
            const size_t tdh = static_cast<size_t>(T) * dh;
            for (size_t i = 0; i < tdh; ++i) dot_k += K_h[a][i] * K_h[b][i];
            double cos_k = dot_k / std::max(na_k * nb_k, 1e-12);

            double cos_v = 0.0;
            if (align_v_procrustes) {
                dgemm_tn(dh, dh, T, V_h[a].data(), V_h[b].data(), cross.data());
                cos_v = orthogonal_procrustes_f64(cross.data(), dh, na_v, nb_v, rots[static_cast<size_t>(a) * n_kv + b]);
            } else {
                double dot_v = 0.0;
                for (size_t i = 0; i < tdh; ++i) dot_v += V_h[a][i] * V_h[b][i];
                cos_v = dot_v / std::max(na_v * nb_v, 1e-12);
            }
            double sc = static_cast<double>(k_weight) * cos_k + static_cast<double>(v_weight) * cos_v;
            sim[static_cast<size_t>(a) * n_kv + b] = sc;
            sim[static_cast<size_t>(b) * n_kv + a] = sc;
        }
    }

    auto clusters = balanced_cluster_assignment(sim.data(), n_kv, keep_kv);
    res.clusters.reserve(static_cast<size_t>(n_kv));
    double sim_sum = 0.0;
    int sim_cnt = 0;
    for (const auto& cl : clusters) {
        for (int u : cl) res.clusters.push_back(u);
        for (size_t ia = 0; ia < cl.size(); ++ia) {
            for (size_t ib = ia + 1; ib < cl.size(); ++ib) {
                sim_sum += sim[static_cast<size_t>(cl[ia]) * n_kv + cl[ib]];
                ++sim_cnt;
            }
        }
    }
    res.mean_pair_similarity = sim_cnt > 0 ? (sim_sum / sim_cnt) : 1.0;

    // 2. Permute Q rows & O columns losslessly to match new KV cluster order
    const int old_g = n_q / n_kv;
    const int new_g = n_q / keep_kv;
    std::vector<int> q_perm;
    q_perm.reserve(static_cast<size_t>(n_q));
    for (const auto& cl : clusters) {
        for (int kv_idx : cl) {
            for (int q_off = 0; q_off < old_g; ++q_off) {
                q_perm.push_back(kv_idx * old_g + q_off);
            }
        }
    }

    for (int dst_q = 0; dst_q < n_q; ++dst_q) {
        int src_q = q_perm[dst_q];
        std::memcpy(
            out_w_q + static_cast<size_t>(dst_q) * dh * d_in,
            w_q + static_cast<size_t>(src_q) * dh * d_in,
            static_cast<size_t>(dh) * d_in * sizeof(float)
        );
        if (b_q && out_b_q) {
            std::memcpy(
                out_b_q + static_cast<size_t>(dst_q) * dh,
                b_q + static_cast<size_t>(src_q) * dh,
                static_cast<size_t>(dh) * sizeof(float)
            );
        }
    }

    // Permute O columns: out_w_o[r, dst_q*dh : (dst_q+1)*dh] = w_o[r, src_q*dh : (src_q+1)*dh]
    const int q_dim = n_q * dh;
    parallel_for_rows(d_out, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* src_row = w_o + static_cast<size_t>(r) * q_dim;
            float* dst_row = out_w_o + static_cast<size_t>(r) * q_dim;
            for (int dst_q = 0; dst_q < n_q; ++dst_q) {
                int src_q = q_perm[dst_q];
                std::memcpy(dst_row + static_cast<size_t>(dst_q) * dh, src_row + static_cast<size_t>(src_q) * dh, static_cast<size_t>(dh) * sizeof(float));
            }
        }
    });

    // 3. Merge KV clusters with Procrustes rotation on V & inverse R^T on matching O heads
    const size_t head_w_elems = static_cast<size_t>(dh) * d_in;
    std::vector<double> wk_acc(head_w_elems), wv_acc(head_w_elems);
    std::vector<double> bk_acc(static_cast<size_t>(dh)), bv_acc(static_cast<size_t>(dh));
    std::vector<double> wv_src(head_w_elems), wv_rot(head_w_elems);

    for (int c_idx = 0; c_idx < keep_kv; ++c_idx) {
        const auto& cl = clusters[c_idx];
        int leader = cl[0];
        std::fill(wk_acc.begin(), wk_acc.end(), 0.0);
        std::fill(wv_acc.begin(), wv_acc.end(), 0.0);
        std::fill(bk_acc.begin(), bk_acc.end(), 0.0);
        std::fill(bv_acc.begin(), bv_acc.end(), 0.0);
        double ek_tot = 0.0, ev_tot = 0.0;

        for (int j_pos = 0; j_pos < static_cast<int>(cl.size()); ++j_pos) {
            int g_idx = cl[j_pos];
            double ek = k_energy[g_idx];
            double ev = v_energy[g_idx];
            const float* kw_g = w_k + static_cast<size_t>(g_idx) * head_w_elems;
            const float* vw_g = w_v + static_cast<size_t>(g_idx) * head_w_elems;
            for (size_t i = 0; i < head_w_elems; ++i) wk_acc[i] += ek * static_cast<double>(kw_g[i]);
            if (b_k && out_b_k) {
                for (int c = 0; c < dh; ++c) bk_acc[c] += ek * static_cast<double>(b_k[static_cast<size_t>(g_idx) * dh + c]);
            }
            ek_tot += ek;

            if (align_v_procrustes && g_idx != leader) {
                const auto& R = rots[static_cast<size_t>(leader) * n_kv + g_idx];
                for (size_t i = 0; i < head_w_elems; ++i) wv_src[i] = static_cast<double>(vw_g[i]);
                dgemm_nn(dh, d_in, dh, R.data(), wv_src.data(), wv_rot.data());
                for (size_t i = 0; i < head_w_elems; ++i) wv_acc[i] += ev * wv_rot[i];
                if (b_v && out_b_v) {
                    const float* bv_g = b_v + static_cast<size_t>(g_idx) * dh;
                    for (int i = 0; i < dh; ++i) {
                        double s = 0.0;
                        for (int j = 0; j < dh; ++j) s += R[static_cast<size_t>(i) * dh + j] * static_cast<double>(bv_g[j]);
                        bv_acc[i] += ev * s;
                    }
                }
                // Apply exact inverse rotation R^T to matching O-proj Q-heads (lossless!):
                // O_head_new[r, :] = O_head[r, :] @ R^T
                int q_start = c_idx * new_g + j_pos * old_g;
                parallel_for_rows(d_out, 32, [&](int r0, int r1) {
                    std::vector<double> tmp(static_cast<size_t>(dh));
                    for (int r = r0; r < r1; ++r) {
                        float* row = out_w_o + static_cast<size_t>(r) * q_dim;
                        for (int qh = q_start; qh < q_start + old_g; ++qh) {
                            float* oh = row + static_cast<size_t>(qh) * dh;
                            for (int i = 0; i < dh; ++i) {
                                double acc = 0.0;
                                const double* Ri = R.data() + static_cast<size_t>(i) * dh;
                                for (int j = 0; j < dh; ++j) acc += static_cast<double>(oh[j]) * Ri[j];
                                tmp[i] = acc;
                            }
                            for (int i = 0; i < dh; ++i) oh[i] = static_cast<float>(tmp[i]);
                        }
                    }
                });
            } else {
                for (size_t i = 0; i < head_w_elems; ++i) wv_acc[i] += ev * static_cast<double>(vw_g[i]);
                if (b_v && out_b_v) {
                    for (int c = 0; c < dh; ++c) bv_acc[c] += ev * static_cast<double>(b_v[static_cast<size_t>(g_idx) * dh + c]);
                }
            }
            ev_tot += ev;
        }

        double inv_ek = 1.0 / std::max(ek_tot, 1e-12);
        double inv_ev = 1.0 / std::max(ev_tot, 1e-12);
        float* kw_dst = out_w_k + static_cast<size_t>(c_idx) * head_w_elems;
        float* vw_dst = out_w_v + static_cast<size_t>(c_idx) * head_w_elems;
        for (size_t i = 0; i < head_w_elems; ++i) {
            kw_dst[i] = static_cast<float>(wk_acc[i] * inv_ek);
            vw_dst[i] = static_cast<float>(wv_acc[i] * inv_ev);
        }
        if (b_k && out_b_k) {
            for (int c = 0; c < dh; ++c) out_b_k[static_cast<size_t>(c_idx) * dh + c] = static_cast<float>(bk_acc[c] * inv_ek);
        }
        if (b_v && out_b_v) {
            for (int c = 0; c < dh; ++c) out_b_v[static_cast<size_t>(c_idx) * dh + c] = static_cast<float>(bv_acc[c] * inv_ev);
        }
    }

    return res;
}

/* =========================================================================
 * 4. Intra-Layer SwiGLU / GeGLU Neuron Folding + Anchored Ridge Refit
 * ========================================================================= */

FoldMLPNeuronsResult fold_mlp_neurons_f32(
    const float* act,
    int T,
    const float* w_gate,
    const float* b_gate,
    const float* w_up,
    const float* b_up,
    const float* w_down,
    int d_in,
    int d_ff,
    int d_out,
    int keep_k,
    bool merge_similar,
    float merge_min_cosine,
    bool refit_down_proj,
    double damp_rel,
    float* out_w_gate,
    float* out_b_gate,
    float* out_w_up,
    float* out_b_up,
    float* out_w_down
) {
    FoldMLPNeuronsResult res;
    if (!act || !w_gate || !w_up || !w_down || !out_w_gate || !out_w_up || !out_w_down) return res;
    if (T <= 0 || d_ff <= 0 || keep_k <= 0 || keep_k >= d_ff) return res;

    // 1. Compute neuron output-energy importance: RMS(a_k) * ||W_down[:, k]||_2
    std::vector<double> act_sq(static_cast<size_t>(d_ff), 0.0);
    for (int t = 0; t < T; ++t) {
        const float* row = act + static_cast<size_t>(t) * d_ff;
        for (int k = 0; k < d_ff; ++k) {
            double v = static_cast<double>(row[k]);
            act_sq[k] += v * v;
        }
    }
    std::vector<double> col_sq(static_cast<size_t>(d_ff), 0.0);
    for (int i = 0; i < d_out; ++i) {
        const float* row = w_down + static_cast<size_t>(i) * d_ff;
        for (int k = 0; k < d_ff; ++k) {
            double v = static_cast<double>(row[k]);
            col_sq[k] += v * v;
        }
    }
    std::vector<double> imp(static_cast<size_t>(d_ff), 0.0);
    for (int k = 0; k < d_ff; ++k) {
        imp[k] = std::sqrt(std::max(act_sq[k] / static_cast<double>(T), 1e-12)) * std::sqrt(col_sq[k]);
    }

    std::vector<int32_t> order(static_cast<size_t>(d_ff));
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + keep_k, order.end(), [&](int32_t a, int32_t b) {
        return imp[a] > imp[b];
    });
    res.keep_idx.assign(order.begin(), order.begin() + keep_k);
    std::sort(res.keep_idx.begin(), res.keep_idx.end());
    std::vector<int32_t> drop_idx(order.begin() + keep_k, order.end());
    const int d_drop = static_cast<int>(drop_idx.size());

    // Build contiguous A_kept[T, keep_k] (FP64) and initial wd_kept[d_out, keep_k] (FP64)
    std::vector<double> A_kept(static_cast<size_t>(T) * keep_k);
    for (int t = 0; t < T; ++t) {
        const float* src = act + static_cast<size_t>(t) * d_ff;
        double* dst = A_kept.data() + static_cast<size_t>(t) * keep_k;
        for (int k = 0; k < keep_k; ++k) dst[k] = static_cast<double>(src[res.keep_idx[k]]);
    }
    std::vector<double> wd_kept(static_cast<size_t>(d_out) * keep_k);
    for (int i = 0; i < d_out; ++i) {
        const float* src = w_down + static_cast<size_t>(i) * d_ff;
        double* dst = wd_kept.data() + static_cast<size_t>(i) * keep_k;
        for (int k = 0; k < keep_k; ++k) dst[k] = static_cast<double>(src[res.keep_idx[k]]);
    }

    // 2. Intra-layer neuron merging (project correlated dropped neurons onto kept neurons)
    if (merge_similar && d_drop > 0) {
        std::vector<double> A_drop(static_cast<size_t>(T) * d_drop);
        for (int t = 0; t < T; ++t) {
            const float* src = act + static_cast<size_t>(t) * d_ff;
            double* dst = A_drop.data() + static_cast<size_t>(t) * d_drop;
            for (int j = 0; j < d_drop; ++j) dst[j] = static_cast<double>(src[drop_idx[j]]);
        }
        // dot_dk[d_drop, keep_k] = A_drop^T @ A_kept
        std::vector<double> dot_dk(static_cast<size_t>(d_drop) * keep_k);
        dgemm_tn(d_drop, keep_k, T, A_drop.data(), A_kept.data(), dot_dk.data());

        std::vector<double> norm_k(static_cast<size_t>(keep_k));
        for (int k = 0; k < keep_k; ++k) norm_k[k] = std::sqrt(std::max(act_sq[res.keep_idx[k]], 1e-12));

        for (int j = 0; j < d_drop; ++j) {
            double norm_d = std::sqrt(std::max(act_sq[drop_idx[j]], 1e-12));
            const double* row_dot = dot_dk.data() + static_cast<size_t>(j) * keep_k;
            int best_k = -1;
            double best_abs = -1.0;
            for (int k = 0; k < keep_k; ++k) {
                double c = std::abs(row_dot[k]) / (norm_d * norm_k[k]);
                if (c > best_abs) {
                    best_abs = c;
                    best_k = k;
                }
            }
            if (best_k >= 0 && best_abs >= static_cast<double>(merge_min_cosine)) {
                double proj_c = row_dot[best_k] / std::max(act_sq[res.keep_idx[best_k]], 1e-12);
                int orig_j = drop_idx[j];
                for (int i = 0; i < d_out; ++i) {
                    wd_kept[static_cast<size_t>(i) * keep_k + best_k] +=
                        proj_c * static_cast<double>(w_down[static_cast<size_t>(i) * d_ff + orig_j]);
                }
                ++res.merged_count;
            }
        }
    }

    // 3. Closed-form Tikhonov-anchored ridge refit of W_down
    std::vector<double> wd_final(static_cast<size_t>(d_out) * keep_k);
    if (refit_down_proj) {
        std::vector<double> A_full(static_cast<size_t>(T) * d_ff);
        for (size_t i = 0; i < A_full.size(); ++i) A_full[i] = static_cast<double>(act[i]);
        std::vector<double> wd_full(static_cast<size_t>(d_out) * d_ff);
        for (size_t i = 0; i < wd_full.size(); ++i) wd_full[i] = static_cast<double>(w_down[i]);

        std::vector<double> xtx(static_cast<size_t>(keep_k) * keep_k);
        dgemm_tn(keep_k, keep_k, T, A_kept.data(), A_kept.data(), xtx.data());

        // Y_teacher[T, d_out] = A_full[T, d_ff] @ W_down_full[d_out, d_ff]^T
        // ytx[d_out, keep_k]  = Y_teacher^T @ A_kept  (2-4x fewer FLOPs than W @ (A_full^T @ A_kept)!)
        std::vector<double> Y_teacher(static_cast<size_t>(T) * d_out);
        dgemm_nt(T, d_out, d_ff, A_full.data(), wd_full.data(), Y_teacher.data());
        std::vector<double> ytx(static_cast<size_t>(d_out) * keep_k);
        dgemm_tn(d_out, keep_k, T, Y_teacher.data(), A_kept.data(), ytx.data());

        if (!anchored_ridge_solve_f64(xtx.data(), ytx.data(), wd_kept.data(), d_out, keep_k, damp_rel, wd_final.data())) {
            wd_final = wd_kept;
        }
    } else {
        wd_final = wd_kept;
    }

    // 4. Write compacted gate, up, and refit down matrices
    for (int k = 0; k < keep_k; ++k) {
        int src_k = res.keep_idx[k];
        std::memcpy(
            out_w_gate + static_cast<size_t>(k) * d_in,
            w_gate + static_cast<size_t>(src_k) * d_in,
            static_cast<size_t>(d_in) * sizeof(float)
        );
        std::memcpy(
            out_w_up + static_cast<size_t>(k) * d_in,
            w_up + static_cast<size_t>(src_k) * d_in,
            static_cast<size_t>(d_in) * sizeof(float)
        );
        if (b_gate && out_b_gate) out_b_gate[k] = b_gate[src_k];
        if (b_up && out_b_up) out_b_up[k] = b_up[src_k];
    }
    for (size_t i = 0; i < wd_final.size(); ++i) out_w_down[i] = static_cast<float>(wd_final[i]);
    return res;
}

/* =========================================================================
 * 5. Gram-Weighted Joint `[W_gate; W_up]` SVD Bottleneck Factorization
 * ========================================================================= */

bool factorize_joint_gated_mlp_f32(
    const float* w_gate,
    const float* w_up,
    const double* gram_in,
    int d_ff,
    int d_in,
    int rank,
    double damp_rel,
    float* out_v,
    float* out_u_gate,
    float* out_u_up
) {
    if (!w_gate || !w_up || !gram_in || !out_v || !out_u_gate || !out_u_up) return false;
    if (d_ff <= 0 || d_in <= 0 || rank <= 0 || rank >= d_in) return false;

    // 1. Regularized Cholesky factor L of G = L L^T
    const size_t dd = static_cast<size_t>(d_in) * d_in;
    std::vector<double> G(dd, 0.0);
    double diag_sum = 0.0;
    for (int i = 0; i < d_in; ++i) {
        for (int j = 0; j < d_in; ++j) {
            G[static_cast<size_t>(i) * d_in + j] = 0.5 * (
                gram_in[static_cast<size_t>(i) * d_in + j] + gram_in[static_cast<size_t>(j) * d_in + i]
            );
        }
        diag_sum += std::max(0.0, G[static_cast<size_t>(i) * d_in + i]);
    }
    double mean_d = std::max(diag_sum / static_cast<double>(d_in), 1e-12);
    double lam = std::max(damp_rel * mean_d, 1e-8);
    std::vector<double> L(dd, 0.0);
    bool ok = false;
    for (int att = 0; att < 6; ++att) {
        L = G;
        for (int i = 0; i < d_in; ++i) L[static_cast<size_t>(i) * d_in + i] += lam;
        if (cholesky_lower_f64(L.data(), d_in)) { ok = true; break; }
        lam *= 10.0;
    }
    if (!ok) return false;

    // 2. Stack W_joint = [W_gate; W_up] [2*d_ff, d_in] and form M = W_joint @ L [2*d_ff, d_in]
    const int n_rows = 2 * d_ff;
    std::vector<double> Wj(static_cast<size_t>(n_rows) * d_in);
    for (size_t i = 0; i < static_cast<size_t>(d_ff) * d_in; ++i) {
        Wj[i] = static_cast<double>(w_gate[i]);
        Wj[static_cast<size_t>(d_ff) * d_in + i] = static_cast<double>(w_up[i]);
    }
    std::vector<double> M(static_cast<size_t>(n_rows) * d_in);
    dgemm_nn(n_rows, d_in, d_in, Wj.data(), L.data(), M.data());

    // 3. Exact thin SVD via symmetric eigendecomposition of M^T M [d_in, d_in]:
    //    M^T M = V_e * S^2 * V_e^T  =>  U_r = M @ V_r * S_r^{-1}
    //    Balanced factors: U_bal = U_r * sqrt(S_r), V_bal = sqrt(S_r) * V_r^T @ L^{-1}
    std::vector<double> mtm(dd, 0.0);
    dgemm_tn(d_in, d_in, n_rows, M.data(), M.data(), mtm.data());
    std::vector<double> evals, v_rows;
    if (!sym_eigen_desc_f64(mtm.data(), d_in, evals, v_rows)) return false;

    // Solve V_bal[r, :] * L = sqrt(S_r) * v_rows[r, :]  <=>  L^T * V_bal^T = (sqrt(S_r) * v_rows)^T
    // Note: solving row-wise back-substitution `L^T x = rhs` for each rank r in 0..rank-1
    std::vector<double> V_bal(static_cast<size_t>(rank) * d_in, 0.0);
    std::vector<double> V_scaled_for_U(static_cast<size_t>(d_in) * rank, 0.0);
    for (int r = 0; r < rank; ++r) {
        double sv = std::sqrt(std::max(0.0, evals[r]));
        double sq = std::sqrt(sv);
        double inv_sq = (sv > 1e-12) ? (1.0 / sq) : 0.0;
        const double* vr = v_rows.data() + static_cast<size_t>(r) * d_in;
        double* x = V_bal.data() + static_cast<size_t>(r) * d_in;
        for (int j = 0; j < d_in; ++j) {
            x[j] = vr[j] * sq;
            V_scaled_for_U[static_cast<size_t>(j) * rank + r] = vr[j] * inv_sq;
        }
        // Backward solve L^T x = rhs (L is lower-triangular -> L^T is upper-triangular)
        for (int i = d_in - 1; i >= 0; --i) {
            double s = x[i];
            for (int k = i + 1; k < d_in; ++k) s -= L[static_cast<size_t>(k) * d_in + i] * x[k];
            x[i] = s / L[static_cast<size_t>(i) * d_in + i];
        }
    }

    // U_bal[2*d_ff, rank] = M[2*d_ff, d_in] @ V_scaled_for_U[d_in, rank]
    std::vector<double> U_bal(static_cast<size_t>(n_rows) * rank);
    dgemm_nn(n_rows, rank, d_in, M.data(), V_scaled_for_U.data(), U_bal.data());

    for (size_t i = 0; i < V_bal.size(); ++i) out_v[i] = static_cast<float>(V_bal[i]);
    const size_t u_half = static_cast<size_t>(d_ff) * rank;
    for (size_t i = 0; i < u_half; ++i) {
        out_u_gate[i] = static_cast<float>(U_bal[i]);
        out_u_up[i] = static_cast<float>(U_bal[u_half + i]);
    }
    return true;
}

/* =========================================================================
 * 6. Gram-Weighted Linear / `lm_head` Low-Rank SVD Bottleneck Factorization
 * ========================================================================= */

bool factorize_linear_gram_svd_f32(
    const float* weight,
    const double* gram_in,
    int d_out,
    int d_in,
    int rank,
    double damp_rel,
    float* out_v,
    float* out_u
) {
    if (!weight || !out_v || !out_u) return false;
    if (d_out <= 0 || d_in <= 0 || rank <= 0 || rank >= d_in || rank >= d_out) return false;

    const size_t dd = static_cast<size_t>(d_in) * d_in;
    std::vector<double> L(dd, 0.0);
    bool has_gram = (gram_in != nullptr);
    if (has_gram) {
        std::vector<double> G(dd, 0.0);
        double diag_sum = 0.0;
        for (int i = 0; i < d_in; ++i) {
            for (int j = 0; j < d_in; ++j) {
                G[static_cast<size_t>(i) * d_in + j] = 0.5 * (
                    gram_in[static_cast<size_t>(i) * d_in + j] + gram_in[static_cast<size_t>(j) * d_in + i]
                );
            }
            diag_sum += std::max(0.0, G[static_cast<size_t>(i) * d_in + i]);
        }
        double mean_d = std::max(diag_sum / static_cast<double>(d_in), 1e-12);
        double lam = std::max(damp_rel * mean_d, 1e-8);
        bool ok = false;
        for (int att = 0; att < 6; ++att) {
            L = G;
            for (int i = 0; i < d_in; ++i) L[static_cast<size_t>(i) * d_in + i] += lam;
            if (cholesky_lower_f64(L.data(), d_in)) { ok = true; break; }
            lam *= 10.0;
        }
        if (!ok) return false;
    } else {
        for (int i = 0; i < d_in; ++i) L[static_cast<size_t>(i) * d_in + i] = 1.0;
    }

    // Form W_f64[d_out, d_in] and M = W_f64 @ L (or M = W_f64 when unweighted)
    const size_t wd_sz = static_cast<size_t>(d_out) * d_in;
    std::vector<double> W(wd_sz);
    for (size_t i = 0; i < wd_sz; ++i) W[i] = static_cast<double>(weight[i]);
    std::vector<double> M;
    const double* M_ptr = W.data();
    if (has_gram) {
        M.resize(wd_sz);
        dgemm_nn(d_out, d_in, d_in, W.data(), L.data(), M.data());
        M_ptr = M.data();
    }

    // Exact thin SVD via tiny [d_in, d_in] symmetric eigendecomposition of M^T M!
    std::vector<double> mtm(dd, 0.0);
    dgemm_tn(d_in, d_in, d_out, M_ptr, M_ptr, mtm.data());
    std::vector<double> evals, v_rows;
    if (!sym_eigen_desc_f64(mtm.data(), d_in, evals, v_rows)) return false;

    std::vector<double> V_bal(static_cast<size_t>(rank) * d_in, 0.0);
    std::vector<double> V_scaled_for_U(static_cast<size_t>(d_in) * rank, 0.0);
    for (int r = 0; r < rank; ++r) {
        double sv = std::sqrt(std::max(0.0, evals[r]));
        double sq = std::sqrt(sv);
        double inv_sq = (sv > 1e-12) ? (1.0 / sq) : 0.0;
        const double* vr = v_rows.data() + static_cast<size_t>(r) * d_in;
        double* x = V_bal.data() + static_cast<size_t>(r) * d_in;
        for (int j = 0; j < d_in; ++j) {
            x[j] = vr[j] * sq;
            V_scaled_for_U[static_cast<size_t>(j) * rank + r] = vr[j] * inv_sq;
        }
        if (has_gram) {
            for (int i = d_in - 1; i >= 0; --i) {
                double s = x[i];
                for (int k = i + 1; k < d_in; ++k) s -= L[static_cast<size_t>(k) * d_in + i] * x[k];
                x[i] = s / L[static_cast<size_t>(i) * d_in + i];
            }
        }
    }

    std::vector<double> U_bal(static_cast<size_t>(d_out) * rank);
    dgemm_nn(d_out, rank, d_in, M_ptr, V_scaled_for_U.data(), U_bal.data());

    for (size_t i = 0; i < V_bal.size(); ++i) out_v[i] = static_cast<float>(V_bal[i]);
    for (size_t i = 0; i < U_bal.size(); ++i) out_u[i] = static_cast<float>(U_bal[i]);
    return true;
}

} // namespace kiri::compiler
