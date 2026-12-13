// src/campaign_seq.c
// Sequential Flush+Reload campaign — baseline for parallel speedup.
// Same measurement loop as observer_synth.c; timed end-to-end; CSV output.
//
// Build:  gcc -O2 -o campaign_seq src/campaign_seq.c
// Run:    ./campaign_seq [trials] [secret]   (defaults: 1000000, 42)

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <immintrin.h>

#define SHM_NAME        "/pdc_shared"
#define ARRAY_SIZE      4096
#define CACHE_LINE      64
#define NUM_LINES       (ARRAY_SIZE / CACHE_LINE)
#define PIN_CPU         0
#define CALIB_SAMPLES   10000
#define DEFAULT_TRIALS  1000000
#define BUSY_WAIT_ITERS 200

static inline uint64_t timed_load(volatile char *p) {
    uint64_t t0, t1;
    _mm_lfence();
    t0 = __rdtsc();
    (void)*p;
    _mm_lfence();
    t1 = __rdtsc();
    return t1 - t0;
}

static void pin(int cpu) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity"); exit(1);
    }
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int cmp_pair_desc(const void *a, const void *b) {
    const long *pa = a, *pb = b;
    return (pb[1] > pa[1]) - (pb[1] < pa[1]);
}

static uint64_t calibrate(volatile char *base, int secret_line) {
    uint64_t *miss_s = malloc(CALIB_SAMPLES * sizeof(uint64_t));
    uint64_t *hit_s  = malloc(CALIB_SAMPLES * sizeof(uint64_t));
    volatile char *ml = base;
    volatile char *hl = base + secret_line * CACHE_LINE;
    for (int i = 0; i < CALIB_SAMPLES; i++) {
        _mm_clflush((void *)ml); _mm_mfence();
        miss_s[i] = timed_load(ml);
    }
    for (int i = 0; i < CALIB_SAMPLES; i++) {
        _mm_clflush((void *)hl); _mm_mfence();
        for (volatile int w = 0; w < BUSY_WAIT_ITERS; w++);
        hit_s[i] = timed_load(hl);
    }
    qsort(miss_s, CALIB_SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(hit_s,  CALIB_SAMPLES, sizeof(uint64_t), cmp_u64);
    uint64_t hm = hit_s[CALIB_SAMPLES / 2];
    uint64_t mm = miss_s[CALIB_SAMPLES / 2];
    uint64_t thr = (hm + mm) / 2;
    printf("[calib] hit_med=%llu  miss_med=%llu  thr=%llu  sep=%lld\n",
           (unsigned long long)hm, (unsigned long long)mm,
           (unsigned long long)thr, (long long)(mm - hm));
    free(miss_s); free(hit_s);
    return thr;
}

int main(int argc, char **argv) {
    int trials   = (argc > 1) ? atoi(argv[1]) : DEFAULT_TRIALS;
    int expected = (argc > 2) ? atoi(argv[2]) : 42;
    if (trials <= 0) { fprintf(stderr, "trials must be > 0\n"); return 1; }

    pin(PIN_CPU);

    int fd = shm_open(SHM_NAME, O_RDONLY, 0);
    if (fd < 0) {
        fprintf(stderr, "[campaign_seq] shm_open failed; is the victim running?\n");
        return 1;
    }
    char *shared = mmap(NULL, ARRAY_SIZE, PROT_READ, MAP_SHARED, fd, 0);
    if (shared == MAP_FAILED) { perror("mmap"); return 1; }
    close(fd);
    volatile char *base = (volatile char *)shared;

    printf("[campaign_seq] pid=%d cpu=%d trials=%d lines=%d\n",
           getpid(), sched_getcpu(), trials, NUM_LINES);
    fflush(stdout);

    uint64_t threshold = calibrate(base, expected);

    long *hit_counts = calloc(NUM_LINES, sizeof(long));
    if (!hit_counts) { perror("calloc"); return 1; }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int trial = 0; trial < trials; trial++) {
        for (int line = 0; line < NUM_LINES; line++) {
            volatile char *p = base + line * CACHE_LINE;
            _mm_clflush((void *)p);
            _mm_mfence();
            for (volatile int w = 0; w < BUSY_WAIT_ITERS; w++);
            uint64_t t = timed_load(p);
            if (t < threshold) hit_counts[line]++;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("[campaign_seq] time=%.4fs  throughput=%.0f measurements/s\n",
           elapsed, (double)trials * NUM_LINES / elapsed);

    long *pairs = malloc(NUM_LINES * 2 * sizeof(long));
    for (int i = 0; i < NUM_LINES; i++) { pairs[2*i] = i; pairs[2*i+1] = hit_counts[i]; }
    qsort(pairs, NUM_LINES, 2 * sizeof(long), cmp_pair_desc);
    printf("[campaign_seq] top line=%ld (%ld hits, %.2f%%)\n",
           pairs[0], pairs[1], 100.0 * pairs[1] / trials);
    printf("[campaign_seq] line %d hits: %ld (%.2f%%)\n",
           expected, hit_counts[expected],
           100.0 * hit_counts[expected] / trials);

    char csvpath[256];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm *tm = localtime(&ts.tv_sec);
    char buf[128];
    strftime(buf, sizeof(buf), "data/campaign_seq_%Y%m%d_%H%M%S", tm);
    snprintf(csvpath, sizeof(csvpath), "%s_%09ld_%d.csv",
             buf, ts.tv_nsec, (int)getpid());

    FILE *f = fopen(csvpath, "w");
    if (!f) { perror("fopen"); return 1; }
    fprintf(f, "# mode=seq trials=%d time_s=%.6f threshold=%llu\n",
            trials, elapsed, (unsigned long long)threshold);
    fprintf(f, "line,hit_count,total_trials\n");
    for (int i = 0; i < NUM_LINES; i++)
        fprintf(f, "%d,%ld,%d\n", i, hit_counts[i], trials);
    fclose(f);
    printf("[campaign_seq] wrote %s\n", csvpath);

    free(hit_counts); free(pairs);
    munmap(shared, ARRAY_SIZE);
    return 0;
}
