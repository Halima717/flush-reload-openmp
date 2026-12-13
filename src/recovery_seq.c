// src/recovery_seq.c
// Sequential synthetic key-recovery — baseline for OpenMP/MPI speedup.
//
// SYNTHETIC SCORING: for each of 16 key bytes and each of 256 candidates,
// count how many of NUM_TRACES observations equal the candidate. Correct
// candidate has a slight statistical advantage because ~7.5% of traces
// carry the true byte; the rest are uniform noise. A real correlation attack
// would compare Hamming-weight models against power traces; here we only
// demonstrate the parallel computation structure, not a cryptographic break.
//
// Ops: 16 * 256 * 100000 = 409.6M scoring comparisons.
//
// Build:  gcc -O2 -o recovery_seq src/recovery_seq.c
// Run:    ./recovery_seq [traces] [seed]   (defaults: 100000, 12345)

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define NUM_KEY_BYTES   16
#define NUM_CANDIDATES  256
#define DEFAULT_TRACES  100000
#define DEFAULT_SEED    12345

// Deterministic xorshift32 — same generator in seq/omp/mpi so results match.
static uint32_t rng_state;
static inline uint32_t xorshift32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

// Generate a known key from the seed (identical across all three implementations).
static void derive_key(uint8_t key[NUM_KEY_BYTES], uint32_t seed) {
    rng_state = seed;
    for (int b = 0; b < NUM_KEY_BYTES; b++)
        key[b] = (uint8_t)(xorshift32() & 0xFF);
}

// Fill obs[b * NUM_TRACES + t] with synthetic leakage.
// ~7.5% of traces (t % 4 == 0 with 30% probability) equal key[b]; rest random.
static void generate_traces(uint8_t *obs, int traces,
                             const uint8_t key[NUM_KEY_BYTES], uint32_t seed) {
    rng_state = seed ^ 0xA5A5A5A5u;
    for (int b = 0; b < NUM_KEY_BYTES; b++) {
        for (int t = 0; t < traces; t++) {
            uint32_t r = xorshift32();
            uint8_t v;
            if ((t & 3) == 0 && (r & 0xFF) < 77) {   // ~30% of t%4==0 → ~7.5% overall
                v = key[b];
            } else {
                v = (uint8_t)(r & 0xFF);
            }
            obs[b * traces + t] = v;
        }
    }
}

int main(int argc, char **argv) {
    int traces = (argc > 1) ? atoi(argv[1]) : DEFAULT_TRACES;
    uint32_t seed = (argc > 2) ? (uint32_t)strtoul(argv[2], NULL, 10) : DEFAULT_SEED;
    if (traces <= 0) { fprintf(stderr, "traces must be > 0\n"); return 1; }

    uint8_t *key = malloc(NUM_KEY_BYTES);
    uint8_t *obs = malloc((size_t)NUM_KEY_BYTES * traces);
    long    *scores = malloc(NUM_KEY_BYTES * NUM_CANDIDATES * sizeof(long));
    if (!key || !obs || !scores) { perror("malloc"); return 1; }

    derive_key(key, seed);
    generate_traces(obs, traces, key, seed);
    memset(scores, 0, NUM_KEY_BYTES * NUM_CANDIDATES * sizeof(long));

    printf("[recovery_seq] traces=%d  bytes=%d  candidates=%d  ops=%lld\n",
           traces, NUM_KEY_BYTES, NUM_CANDIDATES,
           (long long)NUM_KEY_BYTES * NUM_CANDIDATES * traces);
    fflush(stdout);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int b = 0; b < NUM_KEY_BYTES; b++) {
        const uint8_t *ob = obs + (size_t)b * traces;
        for (int c = 0; c < NUM_CANDIDATES; c++) {
            long count = 0;
            for (int t = 0; t < traces; t++)
                if (ob[t] == c) count++;
            scores[b * NUM_CANDIDATES + c] = count;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    // Recover: argmax per byte
    uint8_t recovered[NUM_KEY_BYTES];
    int correct = 0;
    for (int b = 0; b < NUM_KEY_BYTES; b++) {
        long best = -1; int best_c = 0;
        for (int c = 0; c < NUM_CANDIDATES; c++) {
            if (scores[b * NUM_CANDIDATES + c] > best) {
                best = scores[b * NUM_CANDIDATES + c];
                best_c = c;
            }
        }
        recovered[b] = (uint8_t)best_c;
        if (recovered[b] == key[b]) correct++;
    }

    printf("[recovery_seq] time=%.4fs  throughput=%.0f comparisons/s\n",
           elapsed, (double)NUM_KEY_BYTES * NUM_CANDIDATES * traces / elapsed);
    printf("[recovery_seq] bytes recovered correctly: %d/%d\n",
           correct, NUM_KEY_BYTES);
    printf("[recovery_seq] key: ");
    for (int b = 0; b < NUM_KEY_BYTES; b++) printf("%02x", key[b]);
    printf("\n[recovery_seq] rec: ");
    for (int b = 0; b < NUM_KEY_BYTES; b++) printf("%02x", recovered[b]);
    printf("\n");

    // CSV
    char csvpath[256];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm *tm = localtime(&ts.tv_sec);
    char buf[128];
    strftime(buf, sizeof(buf), "data/recovery_seq_%Y%m%d_%H%M%S", tm);
    snprintf(csvpath, sizeof(csvpath), "%s_%09ld_%d.csv",
             buf, ts.tv_nsec, (int)getpid());
    FILE *f = fopen(csvpath, "w");
    if (!f) { perror("fopen"); return 1; }
    fprintf(f, "# mode=seq traces=%d time_s=%.6f correct=%d\n",
            traces, elapsed, correct);
    fprintf(f, "byte,true_val,recovered\n");
    for (int b = 0; b < NUM_KEY_BYTES; b++)
        fprintf(f, "%d,%d,%d\n", b, key[b], recovered[b]);
    fclose(f);
    printf("[recovery_seq] wrote %s\n", csvpath);

    free(key); free(obs); free(scores);
    return 0;
}
