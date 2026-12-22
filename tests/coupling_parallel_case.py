"""Run one coupled case and save the gathered surface (for test_D_parallel_invariance).

    mpiexec -n N python coupling_parallel_case.py box|sphere out.npz
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import underworld3 as uw  # noqa: E402

from coupling_cases import run_parallel_case  # noqa: E402
from _helpers import abort_on_error  # noqa: E402

if __name__ == "__main__":
    abort_on_error()
    warnings.simplefilter("ignore", DeprecationWarning)     # quagmire3.coupling's aliases
    case, out = sys.argv[1], sys.argv[2]
    coords, h, counts = run_parallel_case(case)
    if uw.mpi.rank == 0:
        np.savez(out, c=np.round(coords, 10), h=h, n=counts, ranks=uw.mpi.size)
