// src/recovery_mpi.c
// MPI synthetic key-recovery — the second parallel paradigm.
// 4096 (byte,candidate) pairs are split across MPI ranks. Each rank fills a
// local score array (zeros outside its slice), then MPI_Reduce sums them on
// rank 0, which recovers the key and prints results.
//
// Build: mpicc -O2 -o recovery_mpi src/recovery_mpi.c
// Run:   mpirun -np N ./recovery_mpi [traces] [seed]
//        default N must be 1, 2, 4, 8, or 16 (4096 divisible nicely; others OK too).

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <mpi.h>

#define NUM_KEY_BYTES   16
#define NUM_CANDIDATES  256
#define TOTAL_PAIRS     (NUM_KEY_BYTES * NUM_CANDIDATES)   // 4096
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
    int rank, nranks;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    int traces    = (argc > 1) ? atoi(argv[1]) : DEFAULT_TRACES;
    uint32_t seed = (argc > 2) ? (uint32_t)strtoul(argv[2], NULL, 10) : DEFAULT_SEED;
    if (traces <= 0) { if (rank==0) fprintf(stderr,"traces must be > 0\n"); MPI_Finalize(); return 1; }

    // Every rank generates the SAME data (needed because they all compute locally).
    uint8_t *key = malloc(NUM_KEY_BYTES);
    uint8_t *obs = malloc((size_t)NUM_KEY_BYTES * traces);
    long    *local_scores  = calloc(TOTAL_PAIRS, sizeof(long));
    long    *global_scores = (rank == 0) ? calloc(TOTAL_PAIRS, sizeof(long)) : NULL;
    if (!key || !obs || !local_scores || (rank == 0 && !global_scores)) {
        fprintf(stderr, "rank %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    derive_key(key, seed);
    generate_traces(obs, traces, key, seed);

    // Each rank handles pairs [pair_start, pair_end) in flat order.
    int pair_start = (int)((long)rank       * TOTAL_PAIRS / nranks);
    int pair_end   = (int)((long)(rank + 1) * TOTAL_PAIRS / nranks);

    if (rank == 0) {
        printf("[recovery_mpi] ranks=%d  traces=%d  total_ops=%lld\n",
               nranks, traces,
               (long long)NUM_KEY_BYTES * NUM_CANDIDATES * traces);
        fflush(stdout);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int pair = pair_start; pair < pair_end; pair++) {
        int b = pair / NUM_CANDIDATES;
        int c = pair % NUM_CANDIDATES;
        const uint8_t *ob = obs + (size_t)b * traces;
        long count = 0;
        for (int t = 0; t < traces; t++)
            if (ob[t] == c) count++;
        local_scores[pair] = count;
    }

    MPI_Reduce(local_scores, global_scores, TOTAL_PAIRS,
               MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    if (rank == 0) {
        uint8_t recovered[NUM_KEY_BYTES];
        int correct = 0;
        for (int b = 0; b < NUM_KEY_BYTES; b++) {
            long best = -1; int best_c = 0;
            for (int c = 0; c < NUM_CANDIDATES; c++) {
                long v = global_scores[b * NUM_CANDIDATES + c];
                if (v > best) { best = v; best_c = c; }
            }
            recovered[b] = (uint8_t)best_c;
            if (recovered[b] == key[b]) correct++;
        }

        printf("[recovery_mpi] time=%.4fs  throughput=%.0f comparisons/s\n",
               elapsed, (double)NUM_KEY_BYTES * NUM_CANDIDATES * traces / elapsed);
        printf("[recovery_mpi] bytes recovered correctly: %d/%d\n", correct, NUM_KEY_BYTES);
        printf("[recovery_mpi] key: ");
        for (int b = 0; b < NUM_KEY_BYTES; b++) printf("%02x", key[b]);
        printf("\n[recovery_mpi] rec: ");
        for (int b = 0; b < NUM_KEY_BYTES; b++) printf("%02x", recovered[b]);
        printf("\n");

        char csvpath[256];
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
        struct tm *tm = localtime(&ts.tv_sec);
        char buf[128];
        strftime(buf, sizeof(buf), "data/recovery_mpi_%Y%m%d_%H%M%S", tm);
        snprintf(csvpath, sizeof(csvpath), "%s_%09ld_%d.csv",
                 buf, ts.tv_nsec, (int)getpid());
        FILE *f = fopen(csvpath, "w");
        if (!f) { perror("fopen"); }
        else {
            fprintf(f, "# mode=mpi traces=%d ranks=%d time_s=%.6f correct=%d\n",
                    traces, nranks, elapsed, correct);
            fprintf(f, "byte,true_val,recovered\n");
            for (int b = 0; b < NUM_KEY_BYTES; b++)
                fprintf(f, "%d,%d,%d\n", b, key[b], recovered[b]);
            fclose(f);
            printf("[recovery_mpi] wrote %s\n", csvpath);
        }
    }

    free(key); free(obs); free(local_scores);
    if (rank == 0) free(global_scores);
    MPI_Finalize();
    return 0;
}
