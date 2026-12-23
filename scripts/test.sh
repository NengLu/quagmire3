#!/bin/bash
# Run the quagmire3 tests the way underworld3 runs its own (its scripts/test.sh).
#
# Usage: scripts/test.sh [--p N] [--tier-c-report] [-- extra pytest arguments]
#   --p N            after the serial run, run the suite again on N MPI ranks
#   --tier-c-report  run only the tier C tests and report them; never fails
#
# Each file runs in its own pytest process: PETSc objects are not always freed, so tests
# sharing a process can interact. Tier C tests never gate, so the normal run leaves them out.

set -u
cd "$(dirname "$0")/.."

# as underworld3: one thread per process (ranks would oversubscribe), and a crash prints a stack
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1

RANKS=0
SELECT="not tier_c"
REPORT_ONLY=0
EXTRA=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --p) RANKS="$2"; shift 2 ;;
        --tier-c-report) SELECT="tier_c"; REPORT_ONLY=1; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        *) echo "unknown option: $1"; exit 2 ;;
    esac
done

FILES=(tests/test_*.py)
FAILED=()
RAN=0
LOGS=$(mktemp -d "${TMPDIR:-/tmp}/quagmire3-tests.XXXXXX") || exit 1

# A hang (say, a collective that only some ranks reach) dumps every stack and exits instead of
# using up the CI job. pytest-timeout is in underworld3's dev environment.
TIMEOUT=()
if python -c "import pytest_timeout" 2>/dev/null; then
    TIMEOUT=(--timeout=1800 --timeout-method=thread)
fi

# pytest exits 5 when a file has no test that matches: not a failure, unless no file ran any.
check() {
    local code=$1 label=$2
    if [[ $code -eq 0 ]]; then RAN=1; elif [[ $code -ne 5 ]]; then FAILED+=("$label"); fi
}

for f in "${FILES[@]}"; do
    echo "=== $f"
    python -m pytest -q -p no:cacheprovider ${TIMEOUT[@]+"${TIMEOUT[@]}"} -m "$SELECT" "$f" ${EXTRA[@]+"${EXTRA[@]}"}
    check $? "$f"
done

if [[ $RANKS -gt 0 ]]; then
    MPIEXEC=${MPIEXEC:-$(command -v mpiexec || command -v mpirun)}
    if [[ -z "$MPIEXEC" ]]; then
        echo "--p $RANKS: no mpiexec found"; exit 1
    fi
    # One basetemp per rank (they would race for pytest's numbered directories); only rank 0
    # prints, the other ranks' output goes to $LOGS. OMPI_* is Open MPI, PMI_* MPICH, PMIX_* PMIx.
    RUN='r=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${PMIX_RANK:-0}}}
         [ "$r" = 0 ] || exec > "$0/$1.rank$r.log" 2>&1
         shift; exec python -m pytest -q -p no:cacheprovider --basetemp="$0/tmp$r" "$@"'
    for f in "${FILES[@]}"; do
        echo "=== $f on $RANKS ranks"
        name=$(basename "$f" .py)
        # more ranks than cores: Open MPI 5 reads PRTE_*, Open MPI 4 OMPI_*; MPICH ignores both
        PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe OMPI_MCA_rmaps_base_oversubscribe=1 \
            "$MPIEXEC" -n "$RANKS" \
            sh -c "$RUN" "$LOGS" "$name" ${TIMEOUT[@]+"${TIMEOUT[@]}"} -m "$SELECT" "$f" ${EXTRA[@]+"${EXTRA[@]}"}
        code=$?
        check $code "$f on $RANKS ranks"
        if [[ $code -ne 0 && $code -ne 5 ]]; then
            # a failure on another rank shows only in its log
            for log in "$LOGS/$name".rank*.log; do
                [[ -f $log ]] && { echo "--- $(basename "$log")"; tail -n 200 "$log"; }
            done
        fi
    done
fi

[[ ${#FAILED[@]} -eq 0 ]] && rm -rf "$LOGS"
echo
if [[ $REPORT_ONLY -eq 1 ]]; then
    echo "tier C report: ${#FAILED[@]} file(s) with failures (this never fails the run)"
    printf '  %s\n' ${FAILED[@]+"${FAILED[@]}"}
    exit 0
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED (logs in $LOGS):"; printf '  %s\n' "${FAILED[@]}"
    exit 1
fi
if [[ $RAN -eq 0 ]]; then
    echo "no test ran: check the selection"; exit 1
fi
echo "all passed"
