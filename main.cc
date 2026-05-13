#include <iostream>
#include <iomanip>
#include <cmath>
#include <ctime>
#include <cstring>
#include <pthread.h>
#include <omp.h>

using namespace std;

const int MAXN = 2048;
const int MAX_THREADS = 16;

int n;
int thread_num;

float A_serial[MAXN][MAXN];
float A_pthread[MAXN][MAXN];
float A_omp[MAXN][MAXN];
float A_backup[MAXN][MAXN];

pthread_barrier_t barrier_division;
pthread_barrier_t barrier_elimination;

struct ThreadParam {
    int tid;
};

void init_matrix(float A[MAXN][MAXN], int n) {
    // 先构造一个比较稳定的矩阵，避免出现除以 0、nan、inf
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j) A[i][j] = 1.0f;
            else if (j > i) A[i][j] = (float)((i + j) % 10 + 1);
            else A[i][j] = 0.0f;
        }
    }

    // 通过行之间相加，让矩阵不只是简单上三角
    for (int k = 0; k < n; k++) {
        for (int i = k + 1; i < n; i++) {
            float factor = (float)((i + k) % 5 + 1) / 10.0f;
            for (int j = k; j < n; j++) {
                A[i][j] += factor * A[k][j];
            }
        }
    }
}

void copy_matrix(float dst[MAXN][MAXN], float src[MAXN][MAXN], int n) {
    for (int i = 0; i < n; i++) {
        memcpy(dst[i], src[i], sizeof(float) * n);
    }
}

void gauss_serial(float A[MAXN][MAXN], int n) {
    for (int k = 0; k < n; k++) {
        float pivot = A[k][k];

        for (int j = k + 1; j < n; j++) {
            A[k][j] = A[k][j] / pivot;
        }
        A[k][k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            float factor = A[i][k];
            for (int j = k + 1; j < n; j++) {
                A[i][j] = A[i][j] - factor * A[k][j];
            }
            A[i][k] = 0.0f;
        }
    }
}

void* pthread_worker(void* arg) {
    ThreadParam* param = (ThreadParam*)arg;
    int tid = param->tid;

    for (int k = 0; k < n; k++) {
        // 0号线程负责除法部分
        if (tid == 0) {
            float pivot = A_pthread[k][k];

            for (int j = k + 1; j < n; j++) {
                A_pthread[k][j] = A_pthread[k][j] / pivot;
            }
            A_pthread[k][k] = 1.0f;
        }

        // 等待除法完成
        pthread_barrier_wait(&barrier_division);

        // 多线程并行消去，按照行循环划分
        for (int i = k + 1 + tid; i < n; i += thread_num) {
            float factor = A_pthread[i][k];

            for (int j = k + 1; j < n; j++) {
                A_pthread[i][j] = A_pthread[i][j] - factor * A_pthread[k][j];
            }

            A_pthread[i][k] = 0.0f;
        }

        // 等待本轮消去完成
        pthread_barrier_wait(&barrier_elimination);
    }

    pthread_exit(NULL);
}

void gauss_pthread(int tn) {
    thread_num = tn;

    pthread_t handles[MAX_THREADS];
    ThreadParam params[MAX_THREADS];

    pthread_barrier_init(&barrier_division, NULL, thread_num);
    pthread_barrier_init(&barrier_elimination, NULL, thread_num);

    for (int t = 0; t < thread_num; t++) {
        params[t].tid = t;
        pthread_create(&handles[t], NULL, pthread_worker, &params[t]);
    }

    for (int t = 0; t < thread_num; t++) {
        pthread_join(handles[t], NULL);
    }

    pthread_barrier_destroy(&barrier_division);
    pthread_barrier_destroy(&barrier_elimination);
}

void gauss_openmp(float A[MAXN][MAXN], int n, int tn) {
    omp_set_num_threads(tn);

    for (int k = 0; k < n; k++) {
        float pivot = A[k][k];

        // 除法部分先串行完成
        for (int j = k + 1; j < n; j++) {
            A[k][j] = A[k][j] / pivot;
        }
        A[k][k] = 1.0f;

        // 消去部分用 OpenMP 并行
        #pragma omp parallel for schedule(static)
        for (int i = k + 1; i < n; i++) {
            float factor = A[i][k];

            for (int j = k + 1; j < n; j++) {
                A[i][j] = A[i][j] - factor * A[k][j];
            }

            A[i][k] = 0.0f;
        }
    }
}

double max_error(float A[MAXN][MAXN], float B[MAXN][MAXN], int n) {
    double err = 0.0;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double diff = fabs(A[i][j] - B[i][j]);
            if (diff > err) err = diff;
        }
    }

    return err;
}

double run_serial() {
    copy_matrix(A_serial, A_backup, n);

    clock_t start = clock();
    gauss_serial(A_serial, n);
    clock_t end = clock();

    return (double)(end - start) / CLOCKS_PER_SEC;
}

double run_pthread(int tn) {
    copy_matrix(A_pthread, A_backup, n);

    clock_t start = clock();
    gauss_pthread(tn);
    clock_t end = clock();

    return (double)(end - start) / CLOCKS_PER_SEC;
}

double run_openmp(int tn) {
    copy_matrix(A_omp, A_backup, n);

    clock_t start = clock();
    gauss_openmp(A_omp, n, tn);
    clock_t end = clock();

    return (double)(end - start) / CLOCKS_PER_SEC;
}
void gauss_openmp_schedule(float A[MAXN][MAXN], int n, int tn, int mode) {
    omp_set_num_threads(tn);

    for (int k = 0; k < n; k++) {
        float pivot = A[k][k];

        for (int j = k + 1; j < n; j++) {
            A[k][j] = A[k][j] / pivot;
        }
        A[k][k] = 1.0f;

        if (mode == 0) {
            #pragma omp parallel for schedule(static)
            for (int i = k + 1; i < n; i++) {
                float factor = A[i][k];
                for (int j = k + 1; j < n; j++) {
                    A[i][j] = A[i][j] - factor * A[k][j];
                }
                A[i][k] = 0.0f;
            }
        }
        else if (mode == 1) {
            #pragma omp parallel for schedule(dynamic, 8)
            for (int i = k + 1; i < n; i++) {
                float factor = A[i][k];
                for (int j = k + 1; j < n; j++) {
                    A[i][j] = A[i][j] - factor * A[k][j];
                }
                A[i][k] = 0.0f;
            }
        }
        else {
            #pragma omp parallel for schedule(guided, 8)
            for (int i = k + 1; i < n; i++) {
                float factor = A[i][k];
                for (int j = k + 1; j < n; j++) {
                    A[i][j] = A[i][j] - factor * A[k][j];
                }
                A[i][k] = 0.0f;
            }
        }
    }
}
double run_openmp_schedule(int tn, int mode) {
    copy_matrix(A_omp, A_backup, n);

    clock_t start = clock();
    gauss_openmp_schedule(A_omp, n, tn, mode);
    clock_t end = clock();

    return (double)(end - start) / CLOCKS_PER_SEC;
}
int main() {
    cout << "Input n: ";
    cin >> n;

    if (n <= 0 || n > MAXN) {
        cout << "n must be between 1 and " << MAXN << endl;
        return 0;
    }

    init_matrix(A_backup, n);

    cout << fixed << setprecision(6);

    double serial_time = run_serial();

    cout << endl;
    cout << "========== Gaussian Elimination Lab3 ==========" << endl;
    cout << "Matrix size n = " << n << endl;
    cout << "Serial time: " << serial_time << " s" << endl;

    cout << endl;
    cout << "Threads\tPthread(s)\tSpeedup\t\tError\t\tOpenMP(s)\tSpeedup\t\tError" << endl;

    int test_threads[] = {1, 2, 4, 8};

    for (int idx = 0; idx < 4; idx++) {
        int tn = test_threads[idx];

        double pthread_time = run_pthread(tn);
        double pthread_err = max_error(A_serial, A_pthread, n);
        double pthread_speedup = serial_time / pthread_time;

        double omp_time = run_openmp(tn);
        double omp_err = max_error(A_serial, A_omp, n);
        double omp_speedup = serial_time / omp_time;

        cout << tn << "\t"
             << pthread_time << "\t"
             << pthread_speedup << "\t\t"
             << pthread_err << "\t\t"
             << omp_time << "\t"
             << omp_speedup << "\t\t"
             << omp_err << endl;
    }
        cout << endl;
    cout << "========== OpenMP Schedule Test, Threads = 8 ==========" << endl;
    cout << "Schedule\tTime(s)\t\tSpeedup\t\tError" << endl;

    double omp_static_time = run_openmp_schedule(8, 0);
    double omp_static_err = max_error(A_serial, A_omp, n);
    cout << "static\t\t"
         << omp_static_time << "\t"
         << serial_time / omp_static_time << "\t\t"
         << omp_static_err << endl;

    double omp_dynamic_time = run_openmp_schedule(8, 1);
    double omp_dynamic_err = max_error(A_serial, A_omp, n);
    cout << "dynamic,8\t"
         << omp_dynamic_time << "\t"
         << serial_time / omp_dynamic_time << "\t\t"
         << omp_dynamic_err << endl;

    double omp_guided_time = run_openmp_schedule(8, 2);
    double omp_guided_err = max_error(A_serial, A_omp, n);
    cout << "guided,8\t"
         << omp_guided_time << "\t"
         << serial_time / omp_guided_time << "\t\t"
         << omp_guided_err << endl;
    return 0;
}