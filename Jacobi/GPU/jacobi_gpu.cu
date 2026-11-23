#define JACOBI_NO_MAIN
#include "../CPU/jacobi_cpu.c"

#define THREADS 256

__device__ static inline void pair_of(int n, int step, int k, int* p, int* q)
{
    int a = (k == 0) ? 0 : ((k - 1 + step) % (n - 1)) + 1;
    int pos = n - 1 - k;
    int b = ((pos - 1 + step) % (n - 1)) + 1;
    *p = (a < b) ? a : b;
    *q = (a < b) ? b : a;
}

__global__ void k_angles(const double* A, int n, int step, double* cs)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n / 2) return;
    int p, q;
    pair_of(n, step, k, &p, &q);
    double c, s;
    jacobi_angle(A[(size_t)p * n + p], A[(size_t)q * n + q],
        A[(size_t)p * n + q], &c, &s);
    cs[2 * k] = c;
    cs[2 * k + 1] = s;
}

__global__ void k_cols(double* A, int n, int step, const double* cs)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n * (n / 2);
    if (tid >= total) return;
    int i = (int)(tid % n);
    int k = (int)(tid / n);
    int p, q;
    pair_of(n, step, k, &p, &q);
    double c = cs[2 * k], s = cs[2 * k + 1];
    double aip = A[(size_t)i * n + p], aiq = A[(size_t)i * n + q];
    A[(size_t)i * n + p] = c * aip - s * aiq;
    A[(size_t)i * n + q] = s * aip + c * aiq;
}

__global__ void k_rows(double* A, int n, int step, const double* cs)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n * (n / 2);
    if (tid >= total) return;
    int j = (int)(tid % n);
    int k = (int)(tid / n);
    int p, q;
    pair_of(n, step, k, &p, &q);
    double c = cs[2 * k], s = cs[2 * k + 1];
    double apj = A[(size_t)p * n + j], aqj = A[(size_t)q * n + j];
    double np = c * apj - s * aqj;
    double nq = s * apj + c * aqj;
    if (j == q) np = 0.0;
    if (j == p) nq = 0.0;
    A[(size_t)p * n + j] = np;
    A[(size_t)q * n + j] = nq;
}

__global__ void k_offdiag(const double* A, int n, double* sum)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t total = (size_t)n * n;
    double local = 0.0;
    for (size_t e = tid; e < total; e += stride) {
        size_t i = e / n, j = e % n;
        if (i != j) local += A[e] * A[e];
    }
    if (local != 0.0) atomicAdd(sum, local);
}

typedef struct {
    double total_ms;
    double kernel_ms;
} GpuTime;

static int jacobi_gpu(const double* A0, int n, double* eig, GpuTime* T)
{
    const size_t bytes = (size_t)n * n * sizeof(double);
    const int pairs = n / 2;
    const int blocks_pairs = (pairs + THREADS - 1) / THREADS;
    const size_t rot_threads = (size_t)n * pairs;
    const int blocks_rot = (int)((rot_threads + THREADS - 1) / THREADS);
    const int blocks_norm = 256;
    const double fro2 = frobenius2(A0, n);

    double t0 = now_ms();

    double* dA = NULL, * dcs = NULL, * dsum = NULL;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dcs, (size_t)pairs * 2 * sizeof(double));
    cudaMalloc(&dsum, sizeof(double));
    cudaMemcpy(dA, A0, bytes, cudaMemcpyHostToDevice);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);

    int sweeps = 0;
    for (;;) {
        cudaMemset(dsum, 0, sizeof(double));
        k_offdiag << <blocks_norm, THREADS >> > (dA, n, dsum);
        double off2 = 0.0;
        cudaMemcpy(&off2, dsum, sizeof(double), cudaMemcpyDeviceToHost);
        if (off2 <= EPS * EPS * fro2 || sweeps >= MAX_SWEEPS) break;

        for (int step = 0; step < n - 1; step++) {
            k_angles << <blocks_pairs, THREADS >> > (dA, n, step, dcs);
            k_cols << <blocks_rot, THREADS >> > (dA, n, step, dcs);
            k_rows << <blocks_rot, THREADS >> > (dA, n, step, dcs);
        }
        sweeps++;
    }

    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);

    double* A = (double*)malloc(bytes);
    cudaMemcpy(A, dA, bytes, cudaMemcpyDeviceToHost);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(dA);
    cudaFree(dcs);
    cudaFree(dsum);

    sorted_diagonal(A, n, eig);
    free(A);

    if (T) { T->total_ms = now_ms() - t0; T->kernel_ms = ms; }
    return sweeps;
}

static int gpu_test(void)
{
    int ok = 1;

    int sizes[3] = { 8, 64, 128 };
    for (int si = 0; si < 3; si++) {
        int n = sizes[si];
        size_t bytes = (size_t)n * n * sizeof(double);
        double* A = (double*)malloc(bytes);
        double* Ac = (double*)malloc(bytes);
        double* ec = (double*)malloc((size_t)n * sizeof(double));
        double* eg = (double*)malloc((size_t)n * sizeof(double));
        double* exact = (double*)malloc((size_t)n * sizeof(double));
        make_tridiagonal(n, A);
        memcpy(Ac, A, bytes);
        tridiagonal_eigenvalues(n, exact);
        int sc = jacobi_cpu(Ac, n, ec);
        GpuTime gt;
        int sg = jacobi_gpu(A, n, eg, &gt);
        double dc = max_abs_diff(ec, exact, n);
        double dg = max_abs_diff(eg, exact, n);
        int good = dc < 1e-9 && dg < 1e-9;
        printf("tridiagonal n=%-4d  err=%.2e  sweeps %d/%d  %s\n", n, dg, sc, sg, good ? "OK" : "FAIL");
        ok = ok && good;
        free(A); free(Ac); free(ec); free(eg); free(exact);
    }

    int rsizes[3] = { 16, 100, 256 };
    for (int si = 0; si < 3; si++) {
        int n = rsizes[si];
        size_t bytes = (size_t)n * n * sizeof(double);
        double* A = make_random_symmetric(n, 12345 + n);
        double* Ac = (double*)malloc(bytes);
        memcpy(Ac, A, bytes);
        double* ec = (double*)malloc((size_t)n * sizeof(double));
        double* eg = (double*)malloc((size_t)n * sizeof(double));
        int sc = jacobi_cpu(Ac, n, ec);
        GpuTime gt;
        int sg = jacobi_gpu(A, n, eg, &gt);
        double d = max_abs_diff(ec, eg, n);
        double tr = trace_of(A, n);
        double te = fabs(sum_of(eg, n) - tr);
        double fe = fabs(sum_sq_of(eg, n) - frobenius2(A, n)) / frobenius2(A, n);
        int good = d < 1e-8 && te < 1e-8 * n && fe < 1e-9;
        printf("random      n=%-4d  diff=%.2e  sweeps %d/%d  %s\n", n, d, sc, sg, good ? "OK" : "FAIL");
        ok = ok && good;
        free(A); free(Ac); free(ec); free(eg);
    }

    printf("TEST %s\n", ok ? "PASSED" : "FAILED");
    return ok;
}

static void gpu_bench(int maxn)
{
    {
        double* A = make_random_symmetric(8, 1);
        double e[8]; GpuTime t;
        jacobi_gpu(A, 8, e, &t);
        free(A);
    }

    printf("\nCPU vs GPU Jacobi\n");
    printf("%6s %10s %10s %12s %9s %8s %8s\n", "n", "cpu_ms", "gpu_ms", "gpu_kern_ms", "speedup", "sw_cpu", "sw_gpu");
    for (int n = 64; n <= maxn; n *= 2) {
        size_t bytes = (size_t)n * n * sizeof(double);
        double* A = make_random_symmetric(n, 777 + n);
        double* Ac = (double*)malloc(bytes);
        memcpy(Ac, A, bytes);
        double* ec = (double*)malloc((size_t)n * sizeof(double));
        double* eg = (double*)malloc((size_t)n * sizeof(double));

        double t0 = now_ms();
        int sc = jacobi_cpu(Ac, n, ec);
        double cpu_ms = now_ms() - t0;

        GpuTime gt;
        int sg = jacobi_gpu(A, n, eg, &gt);

        printf("%6d %10.1f %10.1f %12.1f %8.1fx %8d %8d\n",
            n, cpu_ms, gt.total_ms, gt.kernel_ms,
            cpu_ms / gt.kernel_ms, sc, sg);
        fflush(stdout);
        free(A); free(Ac); free(ec); free(eg);
    }
}

int main(int argc, char** argv)
{
    int maxn = (argc > 1) ? atoi(argv[1]) : 1024;
    if (maxn < 64) maxn = 1024;

    gpu_test();
    gpu_bench(maxn);
    return 0;
}