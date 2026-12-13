// src/campaign_omp.c
// Parallel Flush+Reload campaign with OpenMP.
//
// Parallelized OVER LINES (each thread owns a contiguous slice of the 64
// cache lines and runs all trials on them). Threads measure disjoint cache
// sets, so there is zero cross-thread flush contention and no reduction
// needed — each thread writes its own hit_counts[line] slots.
//
// Note: trial-parallelism (the naive #pragma omp parallel for over trials)
// was tried first and failed catastrophically — every thread flushed every
// line, swamping the victim's signal with cache-coherence noise. At 8
// threads line-42 accuracy dropped to 4.81%. See the report for details.
//
// Affinity: main thread is temporarily pinned to CPU 0 for calibration
// (clean P-core), then the saved taskset mask is restored BEFORE the
// parallel region so OpenMP workers spread across cores.
//
// Build:  gcc -O2 -fopenmp -o campaign_omp src/campaign_omp.c
// Run:    ./campaign_omp [trials] [threads] [secret]
//         defaults: trials=1000000, threads=OMP_NUM_THREADS, secret=42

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
#include <omp.h>

#define SHM_NAME        "/pdc_shared"
#define ARRAY_SIZE      4096
#define CACHE_LINE      64
#define NUM_LINES       (ARRAY_SIZE / CACHE_LINE)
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

// --- Affinity helpers ---
static void save_affinity(cpu_set_t *saved) {
    CPU_ZERO(saved);
    if (sched_getaffinity(0, sizeof(*saved), saved) != 0) {
        perror("sched_getaffinity"); exit(1);
    }
}
static void pin_to(int cpu) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity"); exit(1);
    }
}
static void restore_affinity(const cpu_set_t *saved) {
    if (sched_setaffinity(0, sizeof(*saved), saved) != 0) {
        perror("sched_setaffinity (restore)"); exit(1);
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
    int nthreads = (argc > 2) ? atoi(argv[2]) : 0;
    int expected = (argc > 3) ? atoi(argv[3]) : 42;
    if (trials <= 0) { fprintf(stderr, "trials must be > 0\n"); return 1; }
    if (nthreads > 0) omp_set_num_threads(nthreads);

    // 1. Save the taskset mask we were launched with.
    cpu_set_t saved_mask;
    save_affinity(&saved_mask);

    // 2. Pin main thread to CPU 0 for calibration only.
    pin_to(4);  // calibrate on E-core to match E-core worker placement

    int fd = shm_open(SHM_NAME, O_RDONLY, 0);
    if (fd < 0) {
        fprintf(stderr, "[campaign_omp] shm_open failed; is the victim running?\n");
        return 1;
    }
    char *shared = mmap(NULL, ARRAY_SIZE, PROT_READ, MAP_SHARED, fd, 0);
    if (shared == MAP_FAILED) { perror("mmap"); return 1; }
    close(fd);
    volatile char *base = (volatile char *)shared;

    int actual_threads = omp_get_max_threads();
    printf("[campaign_omp] pid=%d trials=%d threads=%d\n",
           getpid(), trials, actual_threads);
    fflush(stdout);

    uint64_t threshold = calibrate(base, expected);

    // 3. Restore the taskset mask BEFORE spawning OpenMP workers.
    //    Workers inherit this mask, so they can spread across cores.
    restore_affinity(&saved_mask);

    long *hit_counts = calloc(NUM_LINES, sizeof(long));
    if (!hit_counts) { perror("calloc"); return 1; }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    // Split parallel/for so each thread can print its CPU once.
    #pragma omp parallel
    {
        #pragma omp critical
        printf("[thread %d] running on CPU %d\n",
               omp_get_thread_num(), sched_getcpu());
        fflush(stdout);

        #pragma omp for schedule(static)
        for (int line = 0; line < NUM_LINES; line++) {
            long local = 0;
            volatile char *p = base + line * CACHE_LINE;
            for (int trial = 0; trial < trials; trial++) {
                _mm_clflush((void *)p);
                _mm_mfence();
                for (volatile int w = 0; w < BUSY_WAIT_ITERS; w++);
                uint64_t t = timed_load(p);
                if (t < threshold) local++;
            }
            hit_counts[line] = local;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("[campaign_omp] time=%.4fs  throughput=%.0f measurements/s\n",
           elapsed, (double)trials * NUM_LINES / elapsed);

    long *pairs = malloc(NUM_LINES * 2 * sizeof(long));
    for (int i = 0; i < NUM_LINES; i++) { pairs[2*i] = i; pairs[2*i+1] = hit_counts[i]; }
    qsort(pairs, NUM_LINES, 2 * sizeof(long), cmp_pair_desc);
    printf("[campaign_omp] top line=%ld (%ld hits, %.2f%%)\n",
           pairs[0], pairs[1], 100.0 * pairs[1] / trials);
    printf("[campaign_omp] line %d hits: %ld (%.2f%%)\n",
           expected, hit_counts[expected],
           100.0 * hit_counts[expected] / trials);

    char csvpath[256];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm *tm = localtime(&ts.tv_sec);
    char buf[128];
    strftime(buf, sizeof(buf), "data/campaign_omp_%Y%m%d_%H%M%S", tm);
    snprintf(csvpath, sizeof(csvpath), "%s_%09ld_%d.csv",
             buf, ts.tv_nsec, (int)getpid());

    FILE *f = fopen(csvpath, "w");
    if (!f) { perror("fopen"); return 1; }
    fprintf(f, "# mode=omp trials=%d threads=%d time_s=%.6f threshold=%llu\n",
            trials, actual_threads, elapsed, (unsigned long long)threshold);
    fprintf(f, "line,hit_count,total_trials\n");
    for (int i = 0; i < NUM_LINES; i++)
        fprintf(f, "%d,%ld,%d\n", i, hit_counts[i], trials);
    fclose(f);
    printf("[campaign_omp] wrote %s\n", csvpath);

    free(hit_counts); free(pairs);
    munmap(shared, ARRAY_SIZE);
    return 0;
}
