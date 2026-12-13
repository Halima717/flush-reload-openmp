// src/victim_synth.c
// Synthetic Flush+Reload victim.
//
// Creates a shared memory segment /pdc_shared of 4096 bytes (= 64 cache
// lines), repeatedly accesses the line containing the "secret" index, and
// is pinned to one specific CPU core. The observer process (Step 2) maps
// the same segment and detects which line the victim is touching.
//
// Runs for a fixed DURATION (seconds) so the observer can overlap it.
// (Iteration-count runs finish in <1s at -O2 on this CPU.)
//
// Build:  gcc -O2 -o victim_synth src/victim_synth.c
// Run:    ./victim_synth                 (secret=42, cpu=2, 30s)
//         ./victim_synth 42 2 60         (secret, cpu, seconds)

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <signal.h>
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define SHM_NAME   "/pdc_shared"
#define ARRAY_SIZE 4096          // 64 cache lines of 64 bytes
#define CACHE_LINE 64

static char *shared = NULL;

// ---- Signal handler: unmap + unlink so no stale /dev/shm file lingers ----
static void cleanup(int sig) {
    (void)sig;
    if (shared) {
        munmap(shared, ARRAY_SIZE);
        shared = NULL;
    }
    shm_unlink(SHM_NAME);
    fprintf(stderr, "\n[victim] cleaned up /dev/shm%s, exiting.\n", SHM_NAME);
    _exit(0);
}

// ---- Pin the calling thread to a specific logical CPU ----
static int pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    int    secret      = (argc > 1) ? atoi(argv[1]) : 42;
    int    cpu         = (argc > 2) ? atoi(argv[2]) : 2;
    double duration_s  = (argc > 3) ? atof(argv[3]) : 30.0;

    if (secret < 0 || secret >= ARRAY_SIZE / CACHE_LINE) {
        fprintf(stderr, "secret must be in [0, %d]\n",
                ARRAY_SIZE / CACHE_LINE - 1);
        return 1;
    }
    if (duration_s <= 0) {
        fprintf(stderr, "duration must be > 0 seconds\n");
        return 1;
    }

    // 1. Pin FIRST, before touching shared memory, so all our cache
    //    activity is attributed to the right core from the very start.
    if (pin_to_cpu(cpu) != 0) return 1;

    // 2. Create + map the shared segment.
    int fd = shm_open(SHM_NAME, O_CREAT | O_RDWR, 0666);
    if (fd < 0) { perror("shm_open"); return 1; }
    if (ftruncate(fd, ARRAY_SIZE) != 0) { perror("ftruncate"); return 1; }

    shared = mmap(NULL, ARRAY_SIZE, PROT_READ | PROT_WRITE,
                  MAP_SHARED, fd, 0);
    if (shared == MAP_FAILED) { perror("mmap"); return 1; }
    close(fd);

    // 3. Zero it so the observer starts from a known state.
    memset(shared, 0, ARRAY_SIZE);

    // 4. Catch Ctrl-C / SIGTERM so we always clean up /dev/shm/pdc_shared.
    signal(SIGINT,  cleanup);
    signal(SIGTERM, cleanup);

    int my_cpu = sched_getcpu();   // read back what we actually got pinned to
    printf("[victim] pid=%d  cpu=%d  secret_line=%d (byte offset %d)  duration=%.0fs\n",
           getpid(), my_cpu, secret, secret * CACHE_LINE, duration_s);
    printf("[victim] shm=%s  size=%d  -> Ctrl-C to stop\n",
           SHM_NAME, ARRAY_SIZE);
    fflush(stdout);

    // 5. The core of the victim: hammer the secret line for duration_s.
    //    volatile forces a real load every iteration at -O2.
    volatile char *line = (volatile char *)(shared + secret * CACHE_LINE);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    unsigned long long n = 0;
    for (;;) {
        (void)*line;
        n++;
        // Check the clock every 131072 iterations (cheap; vDSO call ~30ns).
        if ((n & 0x1FFFFULL) == 0) {
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double elapsed = (t1.tv_sec  - t0.tv_sec)
                           + (t1.tv_nsec - t0.tv_nsec) / 1e9;
            if (elapsed >= duration_s) break;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec  - t0.tv_sec)
                   + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("[victim] ran %.1fs, %llu iterations, exiting\n", elapsed, n);

    cleanup(0);
    return 0;
}
