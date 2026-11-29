#!/bin/bash
# Local (workstation) launcher for quagmire-scaling.py.
#
# On Gadi/Setonix use the underworld3-scaling launcher instead: copy quagmire-scaling.py next to
# stokes-scaling.py, and in params.sh set
#     UW_MODELS="quagmire-scaling"   UW_DIM=2   (NTASKS = i^2 for weak scaling: nodes ~ res^2)
#     SCALING_BASE=16                (res = 16 i; res 16 is ~2 500 nodes per rank on the sphere)
# and export UWSP_PATH=/path/to/CouplingQuagmire so the script finds uwsp.
#
# Usage:  ./run_quagmire_scaling.sh            (edit the settings below first)

SCALING=weak            # weak | strong
MESH=manifold           # manifold | shell
BASE=16                 # weak: res = BASE * i on i^2 ranks; strong: res = BASE on every rank count
JOBS="1 2"              # i values: weak -> 1, 4 ranks; strong -> 1, 2 ranks
RUN_INDICES="1 2"       # replicates
NSTEPS=5                # landscape-evolution steps
NEIGHBOURS=2

export UW_NO_USAGE_METRICS=1   # skip UW3's usage-telemetry POST (10 s timeouts offline / on compute nodes)
export OUTPUT_BASE=${OUTPUT_BASE:-scaling_runs}
export NAME=${NAME:-quagmire_${SCALING}_${MESH}_BASE${BASE}}
export UWSP_PATH=${UWSP_PATH:-$(cd "$(dirname "$0")/.." && pwd)}

for i in ${JOBS}; do
    if [ "${SCALING}" == "weak" ]; then
        RES=$((BASE * i)); NTASKS=$((i * i))
    else
        RES=${BASE}; NTASKS=${i}
    fi
    for j in ${RUN_INDICES}; do
        echo "=== ${SCALING} ${MESH}: ${NTASKS} ranks, res ${RES}, replicate ${j}"
        mpiexec -n ${NTASKS} python3 "$(dirname "$0")/quagmire-scaling.py" \
            -uw_scaling ${SCALING} -uw_res ${RES} -uw_mesh ${MESH} \
            -uw_nsteps ${NSTEPS} -uw_neighbours ${NEIGHBOURS} \
            -uw_job ${i} -uw_idx ${j}
    done
done

python3 "$(dirname "$0")/fig_quagmire.py" "${OUTPUT_BASE}/${NAME}" \
    --out "${OUTPUT_BASE}/${NAME}/quagmire_scaling.png"
