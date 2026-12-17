#!/usr/bin/env bash
# Install quagmire3 into the Python environment of an underworld3 build.
#
#   ./install.sh                       inside `./uw shell` (or any env that has underworld3)
#   ./install.sh --uw ~/env/uw3coupling   from anywhere: uses that build's ./uw (pixi) environment
#
# Options:
#   --uw DIR        the underworld3 folder that has the ./uw script (or set UW3_DIR)
#   --extras LIST   optional extras, e.g. plotting,dem,analysis (matplotlib, cartopy, pyvista, rasterio, h5py, pandas)
#   --test          run the quick tests after installing (import, mesh, flow)
#   --test-all      run the whole test suite after installing
#   --uninstall     remove quagmire3 (and the old uwsp) from the environment
#   -h, --help      this text
#
# quagmire3 is installed editable (pip install -e): Python reads it from src/, so changes to the
# code need no reinstall. --no-deps keeps pip away from the environment's numpy, PETSc and mpi4py.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UW_DIR="${UW3_DIR:-}"
EXTRAS=""
TEST=""
UNINSTALL=0

usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --uw) UW_DIR="${2:?--uw needs the underworld3 folder}"; shift 2 ;;
        --uw=*) UW_DIR="${1#*=}"; shift ;;
        --extras) EXTRAS="${2:?--extras needs a list, e.g. plotting,dem}"; shift 2 ;;
        --extras=*) EXTRAS="${1#*=}"; shift ;;
        --test) TEST="quick"; shift ;;
        --test-all) TEST="all"; shift ;;
        --uninstall) UNINSTALL=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- the environment's python
if [ -n "$UW_DIR" ]; then
    given="$UW_DIR"
    UW_DIR="$(cd "${UW_DIR/#\~/$HOME}" 2>/dev/null && pwd)" || fail "no such folder: $given"
    [ -x "$UW_DIR/uw" ] || fail "$UW_DIR has no ./uw script: give the underworld3 folder"
    # ./uw passes any other command to `pixi run -e <its environment>`
    py() { (cd "$UW_DIR" && ./uw python "$@"); }
    WHERE="underworld3 at $UW_DIR (./uw, environment $(cat "$UW_DIR/.pixi-env" 2>/dev/null || echo default))"
else
    PY="${PYTHON:-python}"
    command -v "$PY" >/dev/null || fail "no python found: run inside './uw shell', or pass --uw <underworld3 folder>"
    py() { "$PY" "$@"; }
    WHERE="$(command -v "$PY")"
fi
say "Python: $WHERE"

if [ "$UNINSTALL" = 1 ]; then
    py -m pip uninstall -y quagmire3 uwsp 2>/dev/null || true
    say "quagmire3 removed"
    exit 0
fi

# ---------------------------------------------------------------- what quagmire3 needs
say "Checking underworld3"
py - <<'EOF' || fail "this environment's underworld3 cannot run quagmire3 (see above)"
import sys
try:
    import underworld3 as uw
except ImportError as e:
    sys.exit(f"  underworld3 is not importable here: {e}\n"
             "  run inside './uw shell' of your underworld3 build, or pass --uw <underworld3 folder>")
missing = [name for name, ok in [
    ("discretisation.MeshTopology", hasattr(uw.discretisation, "MeshTopology")),
    ("meshing.DelaunayMesh", hasattr(uw.meshing, "DelaunayMesh")),
] if not ok]
if missing:
    sys.exit(f"  underworld3 at {uw.__file__} lacks {', '.join(missing)}:\n"
             "  build underworld3 from the branch 'feature/surface-coupling' of jcgraciosa/underworld3")
try:
    import underworld3.coupling.surface  # noqa: F401
    coupling = "yes"
except ImportError:
    coupling = "no (quagmire3.coupling will not work)"
print(f"  underworld3 {uw.__file__}\n  surface coupling: {coupling}")
EOF

# ---------------------------------------------------------------- install
target="$REPO"
[ -n "$EXTRAS" ] && target="$REPO[$EXTRAS]"
say "Installing quagmire3 (editable) from $REPO"
py -m pip uninstall -y uwsp >/dev/null 2>&1 || true            # the package's old name
if [ -n "$EXTRAS" ]; then
    # the extras are ordinary packages: let pip fetch them, but not touch numpy/PETSc/mpi4py
    py -m pip install --no-build-isolation --no-deps -e "$target"
    py - "$REPO" "$EXTRAS" <<'EOF'
import sys, tomllib, subprocess
meta = tomllib.load(open(sys.argv[1] + "/pyproject.toml", "rb"))["project"]["optional-dependencies"]
pkgs = sorted({p for e in sys.argv[2].split(",") for p in meta.get(e.strip(), [])})
if pkgs:
    print("  extras:", " ".join(pkgs))
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])
EOF
else
    py -m pip install --no-build-isolation --no-deps -e "$target"
fi

say "Checking the install"
py -c "import quagmire3; print('  quagmire3', quagmire3.__version__, 'from', quagmire3.__file__)"

# ---------------------------------------------------------------- tests
case "$TEST" in
    quick) say "Quick tests"
           py -m pytest -q "$REPO/tests/test_import.py" "$REPO/tests/test_mesh.py" "$REPO/tests/test_flow.py" ;;
    all)   say "All tests"
           py -m pytest -q "$REPO/tests" ;;
esac

say "Done. Use it with: import quagmire3"
