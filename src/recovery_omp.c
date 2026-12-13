// src/recovery_omp.c
// Parallel synthetic key-recovery with OpenMP.
// Parallelized with #pragma omp parallel for collapse(2) over 4096 (byte,candidate)
// pairs. Each pair's inner loop is over traces (100k iterations), so each task
// is substantial enough that the parallel region amortizes its startup cost.
//
// Build: gcc -O2 -fopenmp -o recovery_omp src/recovery_omp.c
// Run:   ./recovery_omp [traces] [threads] [seed]

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <omp.h>

#define NUM_KEY_BYTES   16
#define NUM_CANDIDATES  256
#define DEFAULT_TRACES  100000
#define DEFAULT_SEED    12345

static uint32_t rng_state;
static inline uint32_t xorshift32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static void derive_key(uint8_t key[NUM_KEY_BYTES], uint32_t seed) {
    rng_state = seed;
    for (int b = 0; b < NUM_KEY_BYTES; b++)
        key[b] = (uint8_t)(xorshift32() & 0xFF);
}

static void generate_traces(uint8_t *obs, int traces,
                             const uint8_t key[NUM_KEY_BYTES], uint32_t seed) {
    rng_state = seed ^ 0xA5A5A5A5u;
    for (int b = 0; b < NUM_KEY_BYTES; b++) {
        for (int t = 0; t < traces; t++) {
            uint32_t r = xorshift32();
            uint8_t v;
            if ((t & 3) == 0 && (r & 0xFF) < 77) v = key[b];
            else                                 v = (uint8_t)(r & 0xFF);
            obs[b * traces + t] = v;
        }
    }
}

int main(int argc, char **argv) {
    int traces   = (argc > 1) ? atoi(argv[1]) : DEFAULT_TRACES;
    int nthreads = (argc > 2) ? atoi(argv[2]) : 0;
    uint32_t seed = (argc > 3) ? (uint32_t)strtoul(argv[3], NULL, 10) : DEFAULT_SEED;
    if (traces <= 0) { fprintf(stderr, "traces must be > 0\n"); return 1; }
    if (nthreads > 0) omp_set_num_threads(nthreads);

    uint8_t *key    = malloc(NUM_KEY_BYTES);
    uint8_t *obs    = malloc((size_t)NUM_KEY_BYTES * traces);
    long    *scores = malloc(NUM_KEY_BYTES * NUM_CANDIDATES * sizeof(long));
    if (!key || !obs || !scores) { perror("malloc"); return 1; }

    derive_key(key, seed);
    generate_traces(obs, traces, key, seed);
    memset(scores, 0, NUM_KEY_BYTES * NUM_CANDIDATES * sizeof(long));

    int actual_threads = omp_get_max_threads();
    printf("[recovery_omp] traces=%d  threads=%d  ops=%lld\n",
           traces, actual_threads,
           (long long)NUM_KEY_BYTES * NUM_CANDIDATES * traces);
    fflush(stdout);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < NUM_KEY_BYTES; b++) {
        for (int c = 0; c < NUM_CANDIDATES; c++) {
            const uint8_t *ob = obs + (size_t)b * traces;
            long count = 0;
            for (int t = 0; t < traces; t++)
                if (ob[t] == c) count++;
            scores[b * NUM_CANDIDATES + c] = count;   // unique slot per task, no race
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) / 1e9;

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

    printf("[recovery_omp] time=%.4fs  throughput=%.0f comparisons/s\n",
           elapsed, (double)NUM_KEY_BYTES * NUM_CANDIDATES * traces / elapsed);
    printf("[recovery_omp] bytes recovered correctly: %d/%d\n",
           correct, NUM_KEY_BYTES);
    printf("[recovery_omp] key: ");
    for (int b = 0; b < NUM_KEY_BYTES; b++) printf("%02x", key[b]);
    printf("\n[recovery_omp] rec: ");
    for (int b = 0; b < NUM_KEY_BYTES; b++) printf("%02x", recovered[b]);
    printf("\n");

    char csvpath[256];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm *tm = localtime(&ts.tv_sec);
    char buf[128];
    strftime(buf, sizeof(buf), "data/recovery_omp_%Y%m%d_%H%M%S", tm);
    snprintf(csvpath, sizeof(csvpath), "%s_%09ld_%d.csv",
             buf, ts.tv_nsec, (int)getpid());
    FILE *f = fopen(csvpath, "w");
    if (!f) { perror("fopen"); return 1; }
    fprintf(f, "# mode=omp traces=%d threads=%d time_s=%.6f correct=%d\n",
            traces, actual_threads, elapsed, correct);
    fprintf(f, "byte,true_val,recovered\n");
    for (int b = 0; b < NUM_KEY_BYTES; b++)
        fprintf(f, "%d,%d,%d\n", b, key[b], recovered[b]);
    fclose(f);
    printf("[recovery_omp] wrote %s\n", csvpath);

    free(key); free(obs); free(scores);
    return 0;
}
