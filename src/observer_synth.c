// src/observer_synth.c
// Flush+Reload observer.
//
// Attaches to the victim's shared memory /pdc_shared (Step 1 created it),
// calibrates a hit/miss threshold on the actual shared lines, then runs a
// measurement campaign: for each trial, for each of the 64 cache lines,
// flush -> wait -> timed reload -> classify as hit or miss.
// Counts hits per line. Writes data/observer_<timestamp>.csv, prints summary.
//
// Expected result: line 42 dominates (the victim's secret).
//
// Build:  gcc -O2 -o observer_synth src/observer_synth.c
// Run:    ./observer_synth [trials]     (default 100000)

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
#define NUM_LINES       (ARRAY_SIZE / CACHE_LINE)   // 64
#define PIN_CPU         0
#define CALIB_SAMPLES   10000
#define DEFAULT_TRIALS  100000
#define BUSY_WAIT_ITERS 200

// ---- Same measurement primitive as timing_test ----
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

// Comparator for (line,count) pairs, sorted by count descending
static int cmp_pair_desc(const void *a, const void *b) {
    const long *pa = (const long *)a;
    const long *pb = (const long *)b;
    return (pb[1] > pa[1]) - (pb[1] < pa[1]);
}

int main(int argc, char **argv) {
    int trials = (argc > 1) ? atoi(argv[1]) : DEFAULT_TRIALS;
    if (trials <= 0) { fprintf(stderr, "trials must be > 0\n"); return 1; }

    // 1. Pin to CPU 0 (the other P-core, opposite the victim on CPU 2)
    pin(PIN_CPU);

    // 2. Attach to the victim's shared segment.
    //    O_RDONLY (no O_CREAT): the victim owns creation; we only read.
    int fd = shm_open(SHM_NAME, O_RDONLY, 0);
    if (fd < 0) {
        fprintf(stderr,
                "[observer] shm_open(%s) failed. Is the victim running?\n",
                SHM_NAME);
        perror("shm_open");
        return 1;
    }

    char *shared = mmap(NULL, ARRAY_SIZE, PROT_READ, MAP_SHARED, fd, 0);
    if (shared == MAP_FAILED) { perror("mmap"); return 1; }
    close(fd);

    volatile char *base = (volatile char *)shared;

    printf("[observer] pid=%d  cpu=%d  trials=%d  lines=%d\n",
           getpid(), sched_getcpu(), trials, NUM_LINES);
    fflush(stdout);

    // 3. Calibration: measure actual hit and miss times on the real lines.
    //    Miss: line 0 — victim never touches it. After clflush it MUST come from DRAM.
    //    Hit : line 42 — victim hammers it. After clflush it comes back fast.
    uint64_t *miss_samples = malloc(CALIB_SAMPLES * sizeof(uint64_t));
    uint64_t *hit_samples  = malloc(CALIB_SAMPLES * sizeof(uint64_t));
    if (!miss_samples || !hit_samples) { perror("malloc"); return 1; }

    volatile char *miss_line = base + 0;
    volatile char *hit_line  = base + 42 * CACHE_LINE;

    for (int i = 0; i < CALIB_SAMPLES; i++) {
        _mm_clflush((void *)miss_line);
        _mm_mfence();
        miss_samples[i] = timed_load(miss_line);
    }

    for (int i = 0; i < CALIB_SAMPLES; i++) {
        _mm_clflush((void *)hit_line);
        _mm_mfence();
        for (volatile int w = 0; w < BUSY_WAIT_ITERS; w++);
        hit_samples[i] = timed_load(hit_line);
    }

    qsort(miss_samples, CALIB_SAMPLES, sizeof(uint64_t), cmp_u64);
    qsort(hit_samples,  CALIB_SAMPLES, sizeof(uint64_t), cmp_u64);
    uint64_t miss_med  = miss_samples[CALIB_SAMPLES / 2];
    uint64_t hit_med   = hit_samples[CALIB_SAMPLES / 2];
    uint64_t threshold = (hit_med + miss_med) / 2;

    printf("[observer] calibration: hit_med=%llu  miss_med=%llu  threshold=%llu\n",
           (unsigned long long)hit_med,
           (unsigned long long)miss_med,
           (unsigned long long)threshold);

    if (hit_med >= miss_med) {
        fprintf(stderr,
            "[observer] WARNING: hit_med >= miss_med. "
            "Is the victim running and touching line 42?\n");
    } else if (miss_med - hit_med < 30) {
        fprintf(stderr,
            "[observer] WARNING: separation only %llu cycles. Results will be noisy.\n",
            (unsigned long long)(miss_med - hit_med));
    }
    fflush(stdout);

    // 4. Measurement campaign.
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
    double elapsed = (t1.tv_sec  - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("[observer] campaign finished in %.2fs (%.0f trials/sec)\n",
           elapsed, trials / elapsed);

    // 5. Summary: top 10 hit-count lines.
    long *pairs = malloc(NUM_LINES * 2 * sizeof(long));
    if (!pairs) { perror("malloc"); return 1; }
    for (int i = 0; i < NUM_LINES; i++) {
        pairs[2*i]   = i;
        pairs[2*i+1] = hit_counts[i];
    }
    qsort(pairs, NUM_LINES, 2 * sizeof(long), cmp_pair_desc);

    printf("\n[observer] top hit lines:\n");
    for (int i = 0; i < 10 && i < NUM_LINES; i++) {
        printf("  line %2ld : %8ld hits (%.2f%%)\n",
               pairs[2*i], pairs[2*i+1],
               100.0 * pairs[2*i+1] / trials);
    }

    printf("\n[observer] expected secret: line 42\n");
    if (pairs[0] == 42) {
        printf("[observer] *** SUCCESS: line 42 is the top-hit line! ***\n");
    } else {
        printf("[observer] *** WARNING: top-hit line is %ld, not 42 ***\n",
               pairs[0]);
    }
    printf("[observer] line 42 hit count: %ld (%.2f%%)\n",
           hit_counts[42], 100.0 * hit_counts[42] / trials);

    // 6. Write CSV (one row per line) for Step 9's analysis.
    char csvpath[256];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm *tm = localtime(&ts.tv_sec);
    char buf[128];
    strftime(buf, sizeof(buf), "data/observer_%Y%m%d_%H%M%S", tm);
    snprintf(csvpath, sizeof(csvpath), "%s_%09ld_%d.csv",
             buf, ts.tv_nsec, (int)getpid());

    FILE *f = fopen(csvpath, "w");
    if (!f) { perror("fopen (does data/ exist?)"); return 1; }
    fprintf(f, "line,hit_count,total_trials\n");
    for (int i = 0; i < NUM_LINES; i++) {
        fprintf(f, "%d,%ld,%d\n", i, hit_counts[i], trials);
    }
    fclose(f);
    printf("[observer] wrote %s\n", csvpath);

    free(miss_samples); free(hit_samples); free(hit_counts); free(pairs);
    munmap(shared, ARRAY_SIZE);
    return 0;
}
