// src/timing_test.c
// Sanity check: does clflush + rdtsc give a clean hit/miss separation
// on THIS machine, right now? Run before building the observer.
//
// Build: gcc -O2 -o timing_test src/timing_test.c -lm
// Run:   ./timing_test

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <sched.h>
#include <unistd.h>
#include <immintrin.h>

#define CACHE_LINE 64
#define SAMPLES    200000
#define PIN_CPU    0

// Timed load of one byte at p, with fences around the TSC reads so
// the load cannot be reordered outside the measurement window.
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
    cpu_set_t set;
    CPU_ZERO(&set); CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity"); exit(1);
    }
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void stats(const char *label, uint64_t *v, int n) {
    qsort(v, n, sizeof(uint64_t), cmp_u64);
    uint64_t sum = 0;
    for (int i = 0; i < n; i++) sum += v[i];
    double mean = (double)sum / n;
    double var = 0;
    for (int i = 0; i < n; i++) {
        double d = (double)v[i] - mean;
        var += d * d;
    }
    var /= n;
    printf("\n[%s]  n=%d\n", label, n);
    printf("  min=%llu  p25=%llu  median=%llu  p75=%llu  p99=%llu  max=%llu\n",
           (unsigned long long)v[0],
           (unsigned long long)v[n / 4],
           (unsigned long long)v[n / 2],
           (unsigned long long)v[3 * n / 4],
           (unsigned long long)v[99 * n / 100],
           (unsigned long long)v[n - 1]);
    printf("  mean=%.2f cycles  stddev=%.2f\n", mean, sqrt(var));
}

static void histogram(const char *label, uint64_t *v, int n,
                      uint64_t bin, uint64_t maxv) {
    int nbins = (int)(maxv / bin) + 1;
    int *counts = calloc(nbins, sizeof(int));
    if (!counts) return;
    for (int i = 0; i < n; i++) {
        int b = (int)(v[i] / bin);
        if (b >= nbins) b = nbins - 1;
        counts[b]++;
    }
    int peak = 1;
    for (int i = 0; i < nbins; i++) if (counts[i] > peak) peak = counts[i];
    printf("\n[%s] histogram (bin = %llu cycles, max shown = %llu)\n",
           label, (unsigned long long)bin, (unsigned long long)maxv);
    for (int i = 0; i < nbins; i++) {
        if (counts[i] == 0) continue;
        int bar = (int)(50.0 * counts[i] / peak);
        printf("  %4llu-%4llu | %6d | ",
               (unsigned long long)(i * bin),
               (unsigned long long)((i + 1) * bin - 1),
               counts[i]);
        for (int j = 0; j < bar; j++) putchar('#');
        putchar('\n');
    }
    free(counts);
}

int main(void) {
    pin(PIN_CPU);
    printf("[timing_test] pid=%d  cpu=%d  samples=%d  cache_line=%d\n",
           getpid(), sched_getcpu(), SAMPLES, CACHE_LINE);

    // One cache line, aligned, non-zero
    char *buf = NULL;
    if (posix_memalign((void **)&buf, CACHE_LINE, CACHE_LINE) != 0) {
        perror("posix_memalign"); return 1;
    }
    memset(buf, 0xA5, CACHE_LINE);
    volatile char *p = (volatile char *)buf;

    uint64_t *hits   = malloc(SAMPLES * sizeof(uint64_t));
    uint64_t *misses = malloc(SAMPLES * sizeof(uint64_t));
    if (!hits || !misses) { perror("malloc"); return 1; }

    // Warm up: get the line into L1
    for (int i = 0; i < 10000; i++) (void)*p;

    // --- HIT: line is hot, reload should be quick ---
    for (int i = 0; i < SAMPLES; i++) {
        (void)*p;                       // ensure in L1
        hits[i] = timed_load(p);
    }

    // --- MISS: flush (evicts from ALL levels), then time the reload ---
    for (int i = 0; i < SAMPLES; i++) {
        _mm_clflush((void *)p);
        _mm_mfence();                   // wait for the flush to land
        misses[i] = timed_load(p);
    }

    stats("HIT",  hits,   SAMPLES);
    stats("MISS", misses, SAMPLES);

    histogram("HIT",  hits,   SAMPLES, 10, 300);
    histogram("MISS", misses, SAMPLES, 20, 600);

    // Midpoint threshold and separation
    qsort(hits,   SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(misses, SAMPLES, sizeof(uint64_t), cmp_u64);
    uint64_t hit_med  = hits[SAMPLES / 2];
    uint64_t miss_med = misses[SAMPLES / 2];
    uint64_t thr      = (hit_med + miss_med) / 2;

    printf("\n=== SUMMARY ===\n");
    printf("  hit  median = %llu cycles\n", (unsigned long long)hit_med);
    printf("  miss median = %llu cycles\n", (unsigned long long)miss_med);
    printf("  threshold   = %llu cycles  (midpoint)\n", (unsigned long long)thr);
    printf("  separation  = %llu cycles\n",
           (unsigned long long)(miss_med - hit_med));

    int hit_below = 0, miss_above = 0;
    for (int i = 0; i < SAMPLES; i++) {
        if (hits[i]   <  thr) hit_below++;
        if (misses[i] >= thr) miss_above++;
    }
    printf("  HIT  < threshold: %.2f%%\n", 100.0 * hit_below  / SAMPLES);
    printf("  MISS >= threshold: %.2f%%\n", 100.0 * miss_above / SAMPLES);

    free(hits); free(misses); free(buf);
    return 0;
}
