#!/bin/bash
# scripts/run_experiments.sh
# Automate the 5 core experiments. Each writes to results/expN_*/.
# Usage: bash scripts/run_experiments.sh [exp numbers...]
#   bash scripts/run_experiments.sh       # all
#   bash scripts/run_experiments.sh 1 5   # only 1 and 5

set -u
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate 2>/dev/null || true
mkdir -p results

# --- Verify binaries exist ---
for b in victim_synth observer_synth campaign_seq campaign_omp \
         noise recovery_seq recovery_omp; do
    [ -x "./$b" ] || { echo "MISSING: ./$b — build it first"; exit 1; }
done

# --- Helpers ---
start_victim() {
    ./victim_synth 42 2 "${1:-120}" > /tmp/victim.log 2>&1 &
    echo $!
    sleep 2
}
stop_victim() {
    kill -TERM "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
    sleep 0.5
}

want() { # want <num>  -> returns 0 if that experiment was requested
    [ $# -eq 0 ] && return 0   # no args = run all
    for n in "$@"; do [ "$n" = "$EXP" ] && return 0; done
    return 1
}

# --- Exp 1: baseline 5-run reproducibility ---
exp1() {
    echo "=== EXP 1: baseline reproducibility (5 runs, no noise) ==="
    mkdir -p results/exp1_baseline
    local vpid=$(start_victim 90)
    for i in 1 2 3 4 5; do
        echo "  -- run $i --"
        ./observer_synth 50000 2>&1 | tee "results/exp1_baseline/run_${i}.log" | tail -3
    done
    stop_victim "$vpid"
    mv data/observer_*.csv results/exp1_baseline/ 2>/dev/null || true
}

# --- Exp 2: noise impact on observer accuracy ---
exp2() {
    echo "=== EXP 2: noise impact (0/2/4/8 noise threads) ==="
    for n in 0 2 4 8; do
        local dir="results/exp2_noise_${n}"
        mkdir -p "$dir"
        echo "  -- noise=$n threads --"
        local vpid=$(start_victim 60)
        local npid=""
        if [ "$n" -gt 0 ]; then
            taskset -c 8-11 ./noise "$n" 30 > "$dir/noise.log" 2>&1 &
            npid=$!
            sleep 1
        fi
        ./observer_synth 200000 2>&1 | tee "$dir/observer.log" | tail -3
        [ -n "$npid" ] && { kill -TERM "$npid" 2>/dev/null || true; wait "$npid" 2>/dev/null || true; }
        stop_victim "$vpid"
        # Move only the most recent observer CSV
        ls -t data/observer_*.csv 2>/dev/null | head -1 | xargs -r mv -t "$dir/" 2>/dev/null || true
    done
}

# --- Exp 4: strong scaling campaign (single E-cluster) ---
exp4() {
    echo "=== EXP 4: strong-scaling campaign (E-cluster 4-7) ==="
    local dir="results/exp4_campaign_scaling"
    mkdir -p "$dir"
    local vpid=$(start_victim 120)
    echo "  -- OMP 1 thread --"
    taskset -c 4-7 ./campaign_omp 1000000 1 2>&1 | tee "$dir/omp_1.log" | grep "time="
    for t in 2 4; do
        echo "  -- OMP $t threads --"
        taskset -c 4-7 ./campaign_omp 1000000 $t 2>&1 | tee "$dir/omp_${t}.log" | grep "time=\|line 42 hits:"
    done
    stop_victim "$vpid"
    ls -t data/campaign_omp_*.csv 2>/dev/null | head -3 | xargs -r mv -t "$dir/" 2>/dev/null || true
}

# --- Exp 5: strong scaling recovery (OMP + MPI) ---
exp5() {
    echo "=== EXP 5: strong-scaling recovery (OMP + MPI) ==="
    local dir="results/exp5_recovery_scaling"
    mkdir -p "$dir"
    echo "  -- OMP 1/2/4/8 --"
    for t in 1 2 4 8; do
        ./recovery_omp 1000000 $t 2>&1 | tee "$dir/omp_${t}.log" | grep "time=\|correct"
    done
    echo "  -- MPI 1/2/4/8 --"
    for n in 1 2 4 8; do
        mpirun -np $n --allow-run-as-root --oversubscribe \
            ./recovery_mpi 1000000 12345 2>&1 \
            | tee "$dir/mpi_${n}.log" | grep "time=\|correct"
    done
    ls -t data/recovery_omp_*.csv data/recovery_mpi_*.csv 2>/dev/null | head -8 \
        | xargs -r mv -t "$dir/" 2>/dev/null || true
}

# --- Exp 6: noise + parallel campaign (conflicting requirements) ---
exp6() {
    echo "=== EXP 6: noise + parallel campaign (combined) ==="
    local dir="results/exp6_combined"
    mkdir -p "$dir"
    local vpid=$(start_victim 120)
    echo "  -- 4 noise threads (8-11) + 4 campaign threads (4-7) --"
    taskset -c 8-11 ./noise 4 60 > "$dir/noise.log" 2>&1 &
    local npid=$!
    sleep 1
    taskset -c 4-7 ./campaign_omp 1000000 4 2>&1 | tee "$dir/campaign.log" | grep "time=\|line 42 hits:"
    kill -TERM "$npid" 2>/dev/null || true
    wait "$npid" 2>/dev/null || true
    stop_victim "$vpid"
    ls -t data/campaign_omp_*.csv 2>/dev/null | head -1 | xargs -r mv -t "$dir/" 2>/dev/null || true
}

# --- Dispatch ---
for EXP in "$@"; do :; done   # args are exp numbers
if [ $# -eq 0 ]; then
    exp1; exp2; exp4; exp5; exp6
else
    for e in "$@"; do
        case "$e" in
            1) exp1 ;;
            2) exp2 ;;
            4) exp4 ;;
            5) exp5 ;;
            6) exp6 ;;
            *) echo "unknown experiment: $e" ;;
        esac
    done
fi

echo "=== All requested experiments done. Results in results/ ==="
