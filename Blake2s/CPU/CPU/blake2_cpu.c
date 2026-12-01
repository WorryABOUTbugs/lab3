#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "../../blake2s.h"

static const unsigned long long NOT_FOUND = ~0ULL;

typedef struct {
    char ch[64];
    uint32_t size;
} Alphabet;

typedef struct {
    uint32_t target[8];
    Alphabet alpha;
    int len;
} BruteParams;

static int make_alphabet(const char *name, Alphabet *a)
{
    const char *chars;
    if (strcmp(name, "digits") == 0)     chars = "0123456789";
    else if (strcmp(name, "lower") == 0) chars = "abcdefghijklmnopqrstuvwxyz";
    else if (strcmp(name, "alnum") == 0) chars = "abcdefghijklmnopqrstuvwxyz0123456789";
    else return 0;
    memset(a, 0, sizeof *a);
    a->size = (uint32_t)strlen(chars);
    memcpy(a->ch, chars, a->size);
    return 1;
}

static unsigned long long total_candidates(const Alphabet *a, int len)
{
    unsigned long long n = 1;
    for (int i = 0; i < len; i++) n *= a->size;
    return n;
}

HD static inline void index_to_string(unsigned long long idx, const Alphabet *a,
                                      int len, uint8_t *msg)
{
    int pos = len - 1;
    int low_n = len < 4 ? len : 4;
    uint32_t pw = 1;
    for (int i = 0; i < low_n; i++) pw *= a->size;
    unsigned long long hi = idx / pw;
    uint32_t lo = (uint32_t)(idx - hi * pw);
    for (int i = 0; i < low_n; i++) { msg[pos--] = (uint8_t)a->ch[lo % a->size]; lo /= a->size; }
    while (pos >= 0) { msg[pos--] = (uint8_t)a->ch[(uint32_t)(hi % a->size)]; hi /= a->size; }
}

HD static inline int matches(const BruteParams *P, unsigned long long idx)
{
    uint8_t msg[64];
    index_to_string(idx, &P->alpha, P->len, msg);
    uint32_t h[8];
    blake2s_oneblock(msg, P->len, h);
    for (int i = 0; i < 8; i++) if (h[i] != P->target[i]) return 0;
    return 1;
}

static unsigned long long brute_cpu(const BruteParams *P, unsigned long long N)
{
    for (unsigned long long idx = 0; idx < N; idx++)
        if (matches(P, idx)) return idx;
    return NOT_FOUND;
}

static void make_params(const Alphabet *a, int len, const char *plain, BruteParams *P)
{
    memset(P, 0, sizeof *P);
    P->alpha = *a;
    P->len = len;
    uint32_t h[8];
    blake2s_oneblock((const uint8_t *)plain, (int)strlen(plain), h);
    for (int i = 0; i < 8; i++) P->target[i] = h[i];
}

static void index_to_cstr(const Alphabet *a, int len, unsigned long long idx, char *out)
{
    uint8_t msg[65];
    index_to_string(idx, a, len, msg);
    memcpy(out, msg, (size_t)len);
    out[len] = '\0';
}

static uint64_t rng_next(uint64_t *s)
{
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return (*s) * 2685821657736338717ULL;
}

static double now_ms(void)
{
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
}

static int check_vectors(void)
{
    int ok = 1;
    struct { const char *msg; const char *hex; } vec[2] = {
        {"abc", "508c5e8c327c14e2e1a72ba34eeb452f37458b209ed63a294d999b4c86675982"},
        {"",    "69217a3079908094e11121d042354a7c1f55b6482ca1a51e1b250dfd1ed0eef9"},
    };
    for (int i = 0; i < 2; i++) {
        uint32_t w[8]; char hex[65];
        blake2s_oneblock((const uint8_t *)vec[i].msg, (int)strlen(vec[i].msg), w);
        blake2s_to_hex(w, hex);
        int good = strcmp(hex, vec[i].hex) == 0;
        printf("BLAKE2s(\"%s\") %s\n", vec[i].msg, good ? "OK" : "MISMATCH");
        ok = ok && good;
    }
    return ok;
}

static int cpu_test(void)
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
                int good = (rc == want);
                printf("%-6s len=%d N=%-9llu \"%s\"  cpu=%llu  %s\n", names[ai], len, N, plain, rc, good ? "OK" : "FAIL");
                ok = ok && good;
            }
        }
    }

    {
        Alphabet a; make_alphabet("digits", &a);
        BruteParams P; make_params(&a, 4, "abcd", &P);
        int good = brute_cpu(&P, total_candidates(&a, 4)) == NOT_FOUND;
        printf("hash outside space: %s\n", good ? "OK" : "FAIL");
        ok = ok && good;
    }

    printf("TEST %s\n", ok ? "PASSED" : "FAILED");
    return ok;
}

static void cpu_bench(int maxlen)
{
    Alphabet a; make_alphabet("digits", &a);
    printf("\nCPU BLAKE2s brute force, digits, target = hash of LAST candidate\n");
    printf("%4s %14s %12s %4s\n", "len", "N", "cpu_ms", "ok");
    for (int len = 4; len <= maxlen; len++) {
        unsigned long long N = total_candidates(&a, len);
        char plain[16];
        memset(plain, '9', (size_t)len);
        plain[len] = '\0';
        BruteParams P; make_params(&a, len, plain, &P);
        double t0 = now_ms();
        unsigned long long rc = brute_cpu(&P, N);
        double ms = now_ms() - t0;
        int ok = (rc == N - 1);
        printf("%4d %14llu %12.2f %4s\n", len, N, ms, ok ? "OK" : "FAIL");
        fflush(stdout);
    }
}

#ifndef BLAKE2_NO_MAIN
int main(int argc, char** argv)
{
    Alphabet a;
    make_alphabet("alnum", &a);

    const char* my_word = "ibksea";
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
    unsigned long long idx = brute_cpu(&P, total_candidates(&a, len));

    if (idx != NOT_FOUND) {
        char found_str[65];
        index_to_cstr(&a, len, idx, found_str);
        printf("Line: \"%s\"\n", found_str);
        printf("Index: %llu\n", idx);
    }
    else {
        printf("Error.\n");
    }

    int maxlen = (argc > 1) ? atoi(argv[1]) : 8;
    if (maxlen < 4) maxlen = 8;
    cpu_test();
    cpu_bench(maxlen);
    return 0;
}
#endif