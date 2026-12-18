#!/usr/bin/env bash
# Install the other surface-process backends of underworld3's coupling (goSPL, Landlab, fastscapelib)
# into the same Python environment as underworld3 and quagmire3.
#
#   ./install_backends.sh --uw ~/env/uw3coupling              all three
#   ./install_backends.sh --uw ~/env/uw3coupling gospl        only goSPL (or: landlab, fastscape)
#   ./install_backends.sh --check                             inside './uw shell': report what is installed
#
# Options:
#   --uw DIR            the underworld3 folder that has the ./uw script (or set UW3_DIR);
#                       without it, the python on PATH is used (e.g. inside './uw shell')
#   --gospl-src SRC     where to build goSPL from: a local checkout, or a pip URL
#                       (default: the coupling fork, git+https://github.com/jcgraciosa/gospl.git@uw3-coupling)
#   --check             only report which backends this environment can use
#   --uninstall         remove the named backends (default: all three)
#   -h, --help          this text
#
# goSPL is compiled (Fortran, through meson): it needs gfortran, from the environment or the system
# (Ubuntu: sudo apt install gfortran; macOS: brew install gcc). It must be the fork with the coupling
# patches; the release on PyPI lacks Model.advance. Landlab and fastscapelib come as wheels from PyPI.
# Nothing here may replace the environment's numpy, scipy, PETSc, mpi4py or h5py: pip is held to the
# installed versions of those by a constraints file.
set -euo pipefail

UW_DIR="${UW3_DIR:-}"
GOSPL_SRC="git+https://github.com/jcgraciosa/gospl.git@uw3-coupling"
MODE="install"
WANT=()

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --uw) UW_DIR="${2:?--uw needs the underworld3 folder}"; shift 2 ;;
        --uw=*) UW_DIR="${1#*=}"; shift ;;
        --gospl-src) GOSPL_SRC="${2:?--gospl-src needs a folder or URL}"; shift 2 ;;
        --gospl-src=*) GOSPL_SRC="${1#*=}"; shift ;;
        --check) MODE="check"; shift ;;
        --uninstall) MODE="uninstall"; shift ;;
        -h|--help) usage; exit 0 ;;
        gospl|landlab|fastscape) WANT+=("$1"); shift ;;
        fastscapelib) WANT+=("fastscape"); shift ;;
        all) WANT+=(gospl landlab fastscape); shift ;;
        *) echo "unknown option or backend: $1 (backends: gospl, landlab, fastscape)" >&2; usage >&2; exit 2 ;;
    esac
done
[ ${#WANT[@]} -eq 0 ] && WANT=(gospl landlab fastscape)
wants() { [[ " ${WANT[*]} " == *" $1 "* ]]; }

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- the environment's python
if [ -n "$UW_DIR" ]; then
    given="$UW_DIR"
    UW_DIR="$(cd "${UW_DIR/#\~/$HOME}" 2>/dev/null && pwd)" || fail "no such folder: $given"
    [ -x "$UW_DIR/uw" ] || fail "$UW_DIR has no ./uw script: give the underworld3 folder"
    # ./uw passes any other command to `pixi run -e <its environment>`, which puts the environment's bin/ on PATH
    py() { (cd "$UW_DIR" && ./uw python "$@"); }
    WHERE="underworld3 at $UW_DIR (./uw, environment $(cat "$UW_DIR/.pixi-env" 2>/dev/null || echo default))"
else
    PY="${PYTHON:-python}"
    command -v "$PY" >/dev/null || fail "no python found: run inside './uw shell', or pass --uw <underworld3 folder>"
    py() { "$PY" "$@"; }
    WHERE="$(command -v "$PY")"
fi
say "Python: $WHERE"

report() {
    py - "${WANT[@]}" <<'EOF'
import sys
try:
    from underworld3.coupling.surface.backends import available_backends
except ImportError as e:
    sys.exit(f"  underworld3 here has no surface coupling ({e}):\n"
             "  build underworld3 from the branch 'feature/surface-coupling' of jcgraciosa/underworld3")
status = available_backends()
bad = []
for name in ["uwsp"] + sys.argv[1:]:
    ok, reason = status.get(name, (False, "unknown backend"))
    if ok and name == "gospl":
        try:
            from gospl.model import Model
            if not (hasattr(Model, "advance") and hasattr(Model, "setTectonics")):
                ok, reason = False, reason + ", but without the coupling patches (install the uw3-coupling fork)"
        except Exception as e:  # an import error of one of its dependencies
            ok, reason = False, f"goSPL does not import: {type(e).__name__}: {e}"
    label = "quagmire3 (uwsp)" if name == "uwsp" else name
    print(f"  {'ok ' if ok else 'NO '} {label:18s} {reason}")
    if not ok and name != "uwsp":
        bad.append(name)
sys.exit(1 if bad else 0)
EOF
}

if [ "$MODE" = "check" ]; then
    report && exit 0 || exit 1
fi

if [ "$MODE" = "uninstall" ]; then
    pkgs=()
    wants gospl && pkgs+=(gospl)
    wants landlab && pkgs+=(landlab)
    wants fastscape && pkgs+=(fastscapelib)
    py -m pip uninstall -y "${pkgs[@]}" || true
    say "Removed: ${pkgs[*]}"
    exit 0
fi

# ---------------------------------------------------------------- keep the environment's core packages
CONSTRAINTS="$(mktemp "${TMPDIR:-/tmp}/uw3-constraints.XXXXXX")"
trap 'rm -f "$CONSTRAINTS"' EXIT
py - > "$CONSTRAINTS" <<'EOF'
from importlib.metadata import version, PackageNotFoundError
for name in ["numpy", "scipy", "petsc4py", "mpi4py", "h5py", "sympy", "underworld3"]:
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        pass
EOF
grep -q '^numpy==' "$CONSTRAINTS" || fail "numpy is not installed in this environment: is it the underworld3 one?"
say "Holding: $(tr '\n' ' ' < "$CONSTRAINTS")"
export PIP_CONSTRAINT="$CONSTRAINTS"
pipi() { py -m pip install --upgrade-strategy only-if-needed "$@"; }

# ---------------------------------------------------------------- Landlab, fastscapelib: wheels
if wants landlab; then
    say "Installing Landlab"
    pipi landlab
fi
if wants fastscape; then
    say "Installing fastscapelib"
    pipi "fastscapelib>=0.3"
fi

# ---------------------------------------------------------------- goSPL: the fork, compiled here
if wants gospl; then
    say "Installing goSPL from $GOSPL_SRC"
    # a Fortran compiler: the environment's own, else the system's
    FC_FOUND="$(py -c 'import shutil; print(shutil.which("gfortran") or "")')"
    if [ -z "$FC_FOUND" ]; then
        FC_FOUND="$(command -v gfortran || true)"
        [ -n "$FC_FOUND" ] || fail "goSPL needs gfortran, and there is none in the environment or on PATH.
       Ubuntu/Debian: sudo apt install gfortran    macOS: brew install gcc
       (or skip goSPL: $0 ${UW_DIR:+--uw $UW_DIR }landlab fastscape)"
        warn "using the system's $FC_FOUND (the environment has no gfortran)"
    fi
    export FC="$FC_FOUND"
    say "Fortran: $FC"
    # the build tools (meson builds against the environment's numpy, so no build isolation)
    # and goSPL's run-time dependencies, numpy/scipy/PETSc/mpi4py/h5py excepted
    pipi meson meson-python pyproject-metadata ninja
    pipi numpy-indexed ruamel.yaml pandas vtk pyshtools xarray astropy boule
    src="$GOSPL_SRC"
    if [ -d "${src/#\~/$HOME}" ]; then
        src="$(cd "${src/#\~/$HOME}" && pwd)"
        [ -f "$src/meson.build" ] || fail "$src is not a goSPL checkout (no meson.build)"
    fi
    py -m pip uninstall -y gospl >/dev/null 2>&1 || true
    # the build runs in the environment, so meson and ninja are on its PATH
    (cd "${TMPDIR:-/tmp}" && py -m pip install --no-build-isolation --no-deps --no-cache-dir "$src")
fi

# ---------------------------------------------------------------- check
say "Checking the backends"
# run from a neutral folder: a 'gospl' source folder in the current one would shadow the package
cd "${TMPDIR:-/tmp}"
if report; then
    say "Done. Use them with SurfaceProcess(\"gospl\" (or \"landlab\", \"fastscape\"), surface, ...)"
else
    fail "some backends are not usable (see above)"
fi
