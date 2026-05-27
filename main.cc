#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define HAS_AVX2 1
#else
#define HAS_AVX2 0
#endif

using std::string;
using std::vector;

static inline int owner_block(int row, int n, int size) {
    int base = n / size;
    int rem = n % size;
    if (row < (base + 1) * rem) return row / (base + 1);
    if (base == 0) return rem + (row - (base + 1) * rem);
    return rem + (row - (base + 1) * rem) / base;
}

static inline int owner_row(int row, int n, int size, const string &mode) {
    if (mode == "cyclic") return row % size;
    return owner_block(row, n, size);
}

static vector<int> make_local_rows(int n, int size, int rank, const string &mode) {
    vector<int> rows;
    rows.reserve((n + size - 1) / size + 2);
    for (int i = 0; i < n; ++i) {
        if (owner_row(i, n, size, mode) == rank) rows.push_back(i);
    }
    return rows;
}

// 生成稳定矩阵：先构造上三角主对角线非零矩阵，再做若干行线性组合，避免高斯消去中出现 nan/inf。
static void init_matrix(vector<float> &a, int n) {
    std::fill(a.begin(), a.end(), 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            float v = static_cast<float>(((i * 17 + j * 13 + 7) % 100) + 1) / 100.0f;
            a[i * n + j] = v;
        }
        a[i * n + i] += 10.0f;
    }
    // 用上面的行加到下面的行，保持矩阵可消元，同时增加下三角元素。
    int rounds = std::min(n, 32);
    for (int r = 0; r < rounds; ++r) {
        for (int i = 1; i < n; ++i) {
            int src = (i + r) % i;
            float factor = 0.01f * static_cast<float>((i + r) % 5 + 1);
            for (int j = 0; j < n; ++j) {
                a[i * n + j] += factor * a[src * n + j];
            }
        }
    }
}

static inline void simd_update(float *row, const float *pivot, int k, int n, float factor) {
    int j = k + 1;
#if HAS_NEON
    float32x4_t vf = vdupq_n_f32(factor);
    for (; j + 4 <= n; j += 4) {
        float32x4_t vr = vld1q_f32(row + j);
        float32x4_t vp = vld1q_f32(pivot + j);
        vr = vsubq_f32(vr, vmulq_f32(vf, vp));
        vst1q_f32(row + j, vr);
    }
#elif HAS_AVX2
    __m256 vf = _mm256_set1_ps(factor);
    for (; j + 8 <= n; j += 8) {
        __m256 vr = _mm256_loadu_ps(row + j);
        __m256 vp = _mm256_loadu_ps(pivot + j);
        vr = _mm256_sub_ps(vr, _mm256_mul_ps(vf, vp));
        _mm256_storeu_ps(row + j, vr);
    }
#endif
    for (; j < n; ++j) row[j] -= factor * pivot[j];
}

static void serial_gauss(vector<float> &a, int n) {
    for (int k = 0; k < n; ++k) {
        float pivot = a[k * n + k];
        for (int j = k + 1; j < n; ++j) a[k * n + j] /= pivot;
        a[k * n + k] = 1.0f;
        for (int i = k + 1; i < n; ++i) {
            float factor = a[i * n + k];
            simd_update(a.data() + i * n, a.data() + k * n, k, n, factor);
            a[i * n + k] = 0.0f;
        }
    }
}

static double mpi_gauss(vector<float> &a, int n, int size, int rank, const string &mode, const vector<int> &local_rows) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int k = 0; k < n; ++k) {
        int owner = owner_row(k, n, size, mode);
        float *pivot_row = a.data() + k * n;

        if (rank == owner) {
            float pivot = pivot_row[k];
            for (int j = k + 1; j < n; ++j) pivot_row[j] /= pivot;
            pivot_row[k] = 1.0f;
        }

        MPI_Bcast(pivot_row, n, MPI_FLOAT, owner, MPI_COMM_WORLD);

        int m = static_cast<int>(local_rows.size());
#pragma omp parallel for schedule(static)
        for (int idx = 0; idx < m; ++idx) {
            int i = local_rows[idx];
            if (i <= k) continue;
            float *row = a.data() + i * n;
            float factor = row[k];
            simd_update(row, pivot_row, k, n, factor);
            row[k] = 0.0f;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    return t1 - t0;
}

static void gather_result(const vector<float> &work, vector<float> &result, int n, int size, int rank, const string &mode, const vector<int> &local_rows) {
    if (rank == 0) {
        result.assign(static_cast<size_t>(n) * n, 0.0f);
        for (int i = 0; i < n; ++i) {
            int owner = owner_row(i, n, size, mode);
            if (owner == 0) {
                std::memcpy(result.data() + static_cast<size_t>(i) * n, work.data() + static_cast<size_t>(i) * n, n * sizeof(float));
            } else {
                MPI_Recv(result.data() + static_cast<size_t>(i) * n, n, MPI_FLOAT, owner, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }
    } else {
        for (int row : local_rows) {
            MPI_Send(work.data() + static_cast<size_t>(row) * n, n, MPI_FLOAT, 0, row, MPI_COMM_WORLD);
        }
    }
}

static double max_abs_error(const vector<float> &a, const vector<float> &b) {
    double err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return err;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int size = 1, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int n = 1024;
    string mode = "block";   // block 或 cyclic
    int repeat = 3;
    int do_check = 1;         // 1 表示 0 号进程运行串行算法并校验正确性

    if (argc >= 2) n = std::atoi(argv[1]);
    if (argc >= 3) mode = argv[2];
    if (argc >= 4) repeat = std::max(1, std::atoi(argv[3]));
    if (argc >= 5) do_check = std::atoi(argv[4]);
    if (mode != "block" && mode != "cyclic") mode = "block";

    vector<int> local_rows = make_local_rows(n, size, rank, mode);
    vector<float> base(static_cast<size_t>(n) * n);

    if (rank == 0) init_matrix(base, n);
    MPI_Bcast(base.data(), static_cast<int>(base.size()), MPI_FLOAT, 0, MPI_COMM_WORLD);

    double serial_avg = 0.0;
    vector<float> serial_result;
    if (rank == 0 && do_check) {
        serial_result.resize(base.size());
        for (int r = 0; r < repeat; ++r) {
            serial_result = base;
            double t0 = MPI_Wtime();
            serial_gauss(serial_result, n);
            double t1 = MPI_Wtime();
            serial_avg += (t1 - t0);
        }
        serial_avg /= repeat;
    }

    double mpi_avg = 0.0;
    vector<float> work;
    for (int r = 0; r < repeat; ++r) {
        work = base;
        mpi_avg += mpi_gauss(work, n, size, rank, mode, local_rows);
    }
    mpi_avg /= repeat;

    vector<float> mpi_result;
    gather_result(work, mpi_result, n, size, rank, mode, local_rows);

    if (rank == 0) {
        double err = -1.0;
        if (do_check) err = max_abs_error(mpi_result, serial_result);
#ifdef _OPENMP
        int threads = omp_get_max_threads();
#else
        int threads = 1;
#endif
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "N=" << n
                  << ", mode=" << mode
                  << ", proc=" << size
                  << ", omp_threads=" << threads
                  << ", serial_avg=" << serial_avg
                  << ", mpi_avg=" << mpi_avg;
        if (do_check && mpi_avg > 0) std::cout << ", speedup=" << serial_avg / mpi_avg;
        if (do_check) std::cout << ", max_error=" << err;
        std::cout << std::endl;
    }

    MPI_Finalize();
    return 0;
}
