#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifndef HD
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
#endif

static const double EPS = 1e-12;
static const int MAX_SWEEPS = 40;

static double now_ms(void)
{
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
}

static double rng_uniform(uint64_t *s)
{
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    uint64_t r = (*s) * 2685821657736338717ULL;
    return ((r >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static double *make_random_symmetric(int n, uint64_t seed)
{
    double *A = (double *)malloc((size_t)n * n * sizeof(double));
    uint64_t s = seed ? seed : 1;
    for (int i = 0; i < n; i++)
        for (int j = i; j < n; j++) {
            double x = rng_uniform(&s);
            A[(size_t)i * n + j] = x;
            A[(size_t)j * n + i] = x;
        }
    return A;
}

static void make_tridiagonal(int n, double *A)
{
    memset(A, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; i++) {
        A[(size_t)i * n + i] = 2.0;
        if (i + 1 < n) {
            A[(size_t)i * n + i + 1] = -1.0;
            A[(size_t)(i + 1) * n + i] = -1.0;
        }
    }
}

static void tridiagonal_eigenvalues(int n, double *e)
{
    for (int k = 1; k <= n; k++)
        e[k - 1] = 2.0 - 2.0 * cos(k * 3.14159265358979323846 / (n + 1));
}

static double frobenius2(const double *A, int n)
{
    double s = 0.0;
    size_t total = (size_t)n * n;
    for (size_t i = 0; i < total; i++) s += A[i] * A[i];
    return s;
}

static double offdiag2(const double *A, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (i != j) s += A[(size_t)i * n + j] * A[(size_t)i * n + j];
    return s;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void sorted_diagonal(const double *A, int n, double *eig)
{
    for (int i = 0; i < n; i++) eig[i] = A[(size_t)i * n + i];
    qsort(eig, n, sizeof(double), cmp_double);
}

HD static inline void jacobi_angle(double app, double aqq, double apq, double *c, double *s)
{
    *c = 1.0;
    *s = 0.0;
    if (apq != 0.0) {
        double theta = (aqq - app) / (2.0 * apq);
        double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
        *c = 1.0 / sqrt(t * t + 1.0);
        *s = t * (*c);
    }
}

static int jacobi_cpu(double *A, int n, double *eig)
{
    const double fro2 = frobenius2(A, n);
    int sweeps = 0;
    while (sweeps < MAX_SWEEPS && offdiag2(A, n) > EPS * EPS * fro2) {
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                double c, s;
                jacobi_angle(A[(size_t)p * n + p], A[(size_t)q * n + q],
                             A[(size_t)p * n + q], &c, &s);
                if (s == 0.0) continue;
                for (int i = 0; i < n; i++) {
                    double aip = A[(size_t)i * n + p], aiq = A[(size_t)i * n + q];
                    A[(size_t)i * n + p] = c * aip - s * aiq;
                    A[(size_t)i * n + q] = s * aip + c * aiq;
                }
                for (int j = 0; j < n; j++) {
                    double apj = A[(size_t)p * n + j], aqj = A[(size_t)q * n + j];
                    A[(size_t)p * n + j] = c * apj - s * aqj;
                    A[(size_t)q * n + j] = s * apj + c * aqj;
                }
                A[(size_t)p * n + q] = 0.0;
                A[(size_t)q * n + p] = 0.0;
            }
        }
        sweeps++;
    }
    sorted_diagonal(A, n, eig);
    return sweeps;
}

static double max_abs_diff(const double *a, const double *b, int n)
{
    double d = 0.0;
    for (int i = 0; i < n; i++) {
        double x = fabs(a[i] - b[i]);
        if (x > d) d = x;
    }
    return d;
}

static double trace_of(const double *A, int n)
{
    double t = 0.0;
    for (int i = 0; i < n; i++) t += A[(size_t)i * n + i];
    return t;
}

static double sum_of(const double *e, int n)
{
    double t = 0.0;
    for (int i = 0; i < n; i++) t += e[i];
    return t;
}

static double sum_sq_of(const double *e, int n)
{
    double t = 0.0;
    for (int i = 0; i < n; i++) t += e[i] * e[i];
    return t;
}

static void print_matrix(const double* A, int n, const char* title)
{
    printf("%s (n=%d):\n", title, n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double v = A[(size_t)i * n + j];
            if (v <= 1e-7) v = fabs(v);
            printf("%8.3f", v);
        }
        printf("\n");
    }
    printf("\n");
}

static int cpu_test(void)
{
    int ok = 1;

    int sizes[3] = {8, 64, 128};
    for (int si = 0; si < 3; si++) {
        int n = sizes[si];
        double *A = (double *)malloc((size_t)n * n * sizeof(double));
        double *e = (double *)malloc((size_t)n * sizeof(double));
        double *exact = (double *)malloc((size_t)n * sizeof(double));
        make_tridiagonal(n, A);
        tridiagonal_eigenvalues(n, exact);
        if (si == 0)
            print_matrix(A, n, "Matrix BEFORE Jacobi rotations");
        int sc = jacobi_cpu(A, n, e);
        if (si == 0)
            print_matrix(A, n, "Matrix AFTER Jacobi rotations");
        double dc = max_abs_diff(e, exact, n);
        int good = dc < 1e-9;
        printf("tridiagonal n=%-4d  err=%.2e  sweeps=%d  %s\n",
               n, dc, sc, good ? "OK" : "FAIL");
        ok = ok && good;
        free(A); free(e); free(exact);
    }

    int rsizes[3] = {16, 100, 256};
    for (int si = 0; si < 3; si++) {
        int n = rsizes[si];
        double *A = make_random_symmetric(n, 12345 + n);
        double *e = (double *)malloc((size_t)n * sizeof(double));
        int sc = jacobi_cpu(A, n, e);
        double te = fabs(sum_of(e, n) - trace_of(A, n));
        double fe = fabs(sum_sq_of(e, n) - frobenius2(A, n)) / frobenius2(A, n);
        int good = te < 1e-8 * n && fe < 1e-9;
        printf("random     n=%-4d  trace_err=%.1e  fro2_err=%.1e  sweeps=%d  %s\n", n, te, fe, sc, good ? "OK" : "FAIL");
        ok = ok && good;
        free(A); free(e);
    }

    printf("TEST %s\n", ok ? "PASSED" : "FAILED");
    return ok;
}

static void cpu_bench(int maxn)
{
    printf("\nCPU Jacobi, n x n symmetric random matrix\n");
    printf("%6s %12s %8s\n", "n", "cpu_ms", "sweeps");
    for (int n = 64; n <= maxn; n *= 2) {
        double *A = make_random_symmetric(n, 777 + n);
        double *e = (double *)malloc((size_t)n * sizeof(double));
        double t0 = now_ms();
        int sc = jacobi_cpu(A, n, e);
        double ms = now_ms() - t0;
        printf("%6d %12.1f %8d\n", n, ms, sc);
        fflush(stdout);
        free(A); free(e);
    }
}

#ifndef JACOBI_NO_MAIN
int main(int argc, char **argv)
{
    int maxn = (argc > 1) ? atoi(argv[1]) : 1024;
    if (maxn < 64) maxn = 1024;
    cpu_test();
    cpu_bench(maxn);
    return 0;
}
#endif