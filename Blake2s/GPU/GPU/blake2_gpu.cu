#define BLAKE2_NO_MAIN
#include "../../CPU/CPU/blake2_cpu.c"

__global__ void brute_kernel(BruteParams P, unsigned long long start, unsigned long long count, unsigned long long *found)
{
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    unsigned long long idx = start + tid;
    if (matches(&P, idx)) atomicMin(found, idx);
}

typedef struct {
    double total_ms;
    double kernel_ms;
} GpuTime;

static unsigned long long brute_gpu(const BruteParams *P, unsigned long long N, GpuTime *t)
{
    const int THREADS = 256;
    const unsigned long long CHUNK = 1ULL << 22;
    unsigned long long *d_found = NULL;
    unsigned long long h_found = NOT_FOUND;

    double t0 = now_ms();
    cudaMalloc(&d_found, sizeof(unsigned long long));
    cudaMemcpy(d_found, &h_found, sizeof h_found, cudaMemcpyHostToDevice);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);

    for (unsigned long long start = 0; start < N; start += CHUNK) {
        unsigned long long count = (N - start < CHUNK) ? (N - start) : CHUNK;
        unsigned blocks = (unsigned)((count + THREADS - 1) / THREADS);
        brute_kernel<<<blocks, THREADS>>>(*P, start, count, d_found);
        cudaMemcpy(&h_found, d_found, sizeof h_found, cudaMemcpyDeviceToHost);
        if (h_found != NOT_FOUND) break;
    }

    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_found);

    if (t) { t->total_ms = now_ms() - t0; t->kernel_ms = ms; }
    return h_found;
}

static int gpu_test(void)
{
    int ok = check_vectors();

    const char *names[3] = {"digits", "lower", "alnum"};
    const int lens[2] = {3, 4};
    uint64_t seed = 88172645463325252ULL;
    for (int ai = 0; ai < 3; ai++) {
        Alphabet a; make_alphabet(names[ai], &a);
        for (int li = 0; li < 2; li++) {
            int len = lens[li];
            unsigned long long N = total_candidates(&a, len);
            for (int rep = 0; rep < 2; rep++) {
                unsigned long long want = rng_next(&seed) % N;
                char plain[16];
                index_to_cstr(&a, len, want, plain);
                BruteParams P; make_params(&a, len, plain, &P);
                unsigned long long rc = brute_cpu(&P, N);
                unsigned long long rg = brute_gpu(&P, N, NULL);
                int good = (rc == want) && (rg == want);
                printf("%-6s len=%d N=%-9llu \"%s\"  cpu=%llu gpu=%llu  %s\n", names[ai], len, N, plain, rc, rg, good ? "OK" : "FAIL");
                ok = ok && good;
            }
        }
    }

    {
        Alphabet a; make_alphabet("digits", &a);
        BruteParams P; make_params(&a, 4, "abcd", &P);
        unsigned long long N = total_candidates(&a, 4);
        int good = (brute_cpu(&P, N) == NOT_FOUND) && (brute_gpu(&P, N, NULL) == NOT_FOUND);
        printf("hash outside space: %s\n", good ? "OK" : "FAIL");
        ok = ok && good;
    }

    printf("TEST %s\n", ok ? "PASSED" : "FAILED");
    return ok;
}

static void gpu_bench(int maxlen)
{
    Alphabet a; make_alphabet("digits", &a);
    {
        BruteParams P; make_params(&a, 4, "9999", &P);
        brute_gpu(&P, total_candidates(&a, 4), NULL);
    }

    printf("\nCPU vs GPU BLAKE2s brute force, digits, target = hash of LAST candidate\n");
    printf("%4s %14s %12s %12s %12s %10s %4s\n", "len", "N", "cpu_ms", "gpu_ms", "gpu_kern_ms", "speedup", "ok");
    for (int len = 4; len <= maxlen; len++) {
        unsigned long long N = total_candidates(&a, len);
        char plain[16];
        memset(plain, '9', (size_t)len);
        plain[len] = '\0';
        BruteParams P; make_params(&a, len, plain, &P);

        double t0 = now_ms();
        unsigned long long rc = brute_cpu(&P, N);
        double cpu_ms = now_ms() - t0;

        GpuTime gt;
        unsigned long long rg = brute_gpu(&P, N, &gt);

        int ok = (rc == N - 1) && (rg == N - 1);
        printf("%4d %14llu %12.2f %12.2f %12.2f %9.1fx %4s\n", len, N, cpu_ms, gt.total_ms, gt.kernel_ms, cpu_ms / gt.kernel_ms, ok ? "OK" : "FAIL");
        fflush(stdout);
    }
}

int main(int argc, char **argv)
{
    Alphabet a;
    make_alphabet("lower", &a);

    const char* my_word = "ibks";
    int len = strlen(my_word);

    if (len > 64) {
        printf("Error >64 bytes\n");
        return 1;
    }

    BruteParams P;
    make_params(&a, len, my_word, &P);
    char hex[65];
    blake2s_to_hex(P.target, hex);
    printf("Based word: \"%s\"\n", my_word);
    printf("Hash BLAKE2s:  %s\n", hex);
    printf("Find: %llu variants\n", total_candidates(&a, len));

    GpuTime gt;
    unsigned long long idx = brute_gpu(&P, total_candidates(&a, len), &gt);

    if (idx != NOT_FOUND) {
        char found_str[65];
        index_to_cstr(&a, len, idx, found_str);
        printf("Line: \"%s\"\n", found_str);
        printf("Index: %llu\n\n", idx);
    }
    else {
        printf("Not found\n");
    }
    int maxlen = (argc > 1) ? atoi(argv[1]) : 8;
    if (maxlen < 4) maxlen = 8;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    gpu_test();
    gpu_bench(maxlen);
    return 0;
}