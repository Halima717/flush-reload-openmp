// src/noise.c
// OpenMP noise generator: saturates N CPUs with floating-point heavy work
// for a fixed duration. Used to study the impact of concurrent workloads on
// Flush+Reload accuracy.
//
// Build: gcc -O2 -fopenmp -o noise src/noise.c -lm
// Run:   taskset -c 8-11 ./noise 4 30     # 4 threads, 30 s, on CPUs 8-11

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <omp.h>

int main(int argc, char **argv) {
    int threads = (argc > 1) ? atoi(argv[1]) : 4;
    double dur  = (argc > 2) ? atof(argv[2]) : 30.0;
    if (threads <= 0 || dur <= 0) {
        fprintf(stderr, "usage: %s [threads] [duration_s]\n", argv[0]);
        return 1;
    }

    omp_set_num_threads(threads);
    struct timespec t0, tn;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    printf("[noise] pid=%d threads=%d duration=%.0fs\n",
           getpid(), threads, dur);
    fflush(stdout);

    #pragma omp parallel
    {
        double x = 1.0 + omp_get_thread_num() * 0.001;
        volatile double sink = 0;   // prevent -O2 from deleting the loop
        unsigned long iter = 0;

        for (;;) {
            // Dependency chain forces serial FP execution: sin + cos + sqrt
            x = sin(x) + cos(x * 1.0001) + sqrt(x + 1.0);
            if (x > 100.0) x = 1.0;
            sink += x;
            iter++;
            // Check clock every ~1M iterations
            if ((iter & 0xFFFFF) == 0) {
                clock_gettime(CLOCK_MONOTONIC, &tn);
                if ((tn.tv_sec - t0.tv_sec) >= dur) break;
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &tn);
    double elapsed = (tn.tv_sec - t0.tv_sec)
                   + (tn.tv_nsec - t0.tv_nsec) / 1e9;
    printf("[noise] ran %.1fs, exiting\n", elapsed);
    return 0;
}
