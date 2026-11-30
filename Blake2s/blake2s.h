#ifndef BLAKE2S_H
#define BLAKE2S_H

#include <stdint.h>
#include <string.h>

#ifndef HD
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
#endif

HD static inline uint32_t rotr32(uint32_t x, int n)
{
    return (x >> n) | (x << (32 - n));
}

#define B2S_G(a, b, c, d, x, y)                              \
    v[a] = v[a] + v[b] + (x); v[d] = rotr32(v[d] ^ v[a], 16); \
    v[c] = v[c] + v[d];       v[b] = rotr32(v[b] ^ v[c], 12); \
    v[a] = v[a] + v[b] + (y); v[d] = rotr32(v[d] ^ v[a], 8);  \
    v[c] = v[c] + v[d];       v[b] = rotr32(v[b] ^ v[c], 7);

HD static inline void blake2s_oneblock(const uint8_t *msg, int len, uint32_t out[8])
{
    const uint32_t IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    const uint8_t SIGMA[10][16] = {
        { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
        {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3},
        {11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4},
        { 7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8},
        { 9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13},
        { 2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9},
        {12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11},
        {13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10},
        { 6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5},
        {10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0}};

    uint32_t h[8], m[16], v[16];

    for (int i = 0; i < 8; i++) h[i] = IV[i];
    h[0] ^= 0x01010020u;

    for (int i = 0; i < 16; i++) m[i] = 0;
    for (int i = 0; i < len; i++) m[i >> 2] |= (uint32_t)msg[i] << (8 * (i & 3));

    for (int i = 0; i < 8; i++) { v[i] = h[i]; v[i + 8] = IV[i]; }
    v[12] ^= (uint32_t)len;
    v[14] ^= 0xFFFFFFFFu;

#ifdef __CUDACC__
#pragma unroll
#endif
    for (int r = 0; r < 10; r++) {
        B2S_G(0, 4,  8, 12, m[SIGMA[r][ 0]], m[SIGMA[r][ 1]])
        B2S_G(1, 5,  9, 13, m[SIGMA[r][ 2]], m[SIGMA[r][ 3]])
        B2S_G(2, 6, 10, 14, m[SIGMA[r][ 4]], m[SIGMA[r][ 5]])
        B2S_G(3, 7, 11, 15, m[SIGMA[r][ 6]], m[SIGMA[r][ 7]])
        B2S_G(0, 5, 10, 15, m[SIGMA[r][ 8]], m[SIGMA[r][ 9]])
        B2S_G(1, 6, 11, 12, m[SIGMA[r][10]], m[SIGMA[r][11]])
        B2S_G(2, 7,  8, 13, m[SIGMA[r][12]], m[SIGMA[r][13]])
        B2S_G(3, 4,  9, 14, m[SIGMA[r][14]], m[SIGMA[r][15]])
    }

    for (int i = 0; i < 8; i++) out[i] = h[i] ^ v[i] ^ v[i + 8];
}

static inline void blake2s_to_hex(const uint32_t w[8], char hex[65])
{
    static const char D[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++)
        for (int b = 0; b < 4; b++) {
            unsigned byte = (w[i] >> (8 * b)) & 0xFFu;
            hex[i * 8 + b * 2]     = D[byte >> 4];
            hex[i * 8 + b * 2 + 1] = D[byte & 15];
        }
    hex[64] = '\0';
}

static inline int blake2s_from_hex(const char *hex, uint32_t w[8])
{
    if (strlen(hex) != 64) return 0;
    for (int i = 0; i < 8; i++) w[i] = 0;
    for (int k = 0; k < 64; k++) {
        char c = hex[k];
        unsigned d;
        if (c >= '0' && c <= '9') d = (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (unsigned)(c - 'A' + 10);
        else return 0;
        int byte = k / 2;
        int shift = 8 * (byte & 3) + ((k & 1) ? 0 : 4);
        w[byte >> 2] |= d << shift;
    }
    return 1;
}

#endif