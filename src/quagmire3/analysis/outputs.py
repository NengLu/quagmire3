"""Read the output of quagmire3 (Quagmire) models back for analysis.

quagmire3 models write their fields with underworld3's
:meth:`~underworld3.discretisation.Mesh.write_timestep`: one mesh file
``<name>.mesh.00000.h5`` and one file per variable and step,
``<name>.mesh.<variable>.<step>.h5``. :func:`write_output` does the same and
also keeps the model time of each step in a small sidecar file
``<name>.qixiang.json``, which :class:`ModelOutput` reads if it is there.

>>> out = ModelOutput("landscape", outputPath="output")
>>> out.steps                       # [0, 1, 2, ...]
>>> sp = out.load(out.steps[-1])    # a quagmire3.Quagmire on the saved mesh and heights
>>> E = out.read("E_P", out.steps[-1])

:class:`LEMRun` reads the LEM output of a coupled run instead, the
``<name>.lem.<index>.h5`` files underworld3's ``LEMCoupler`` writes for any
backend (quagmire3, goSPL, FastScape, Landlab), onto a Quagmire.
"""

import glob
import json
import os
import re

import numpy as np
import underworld3 as uw

from .._view import Viewable, record

__all__ = ["write_output", "output_steps", "output_fields", "ModelOutput", "LEMRun"]


def _sidecar(filename, outputPath):
    return os.path.join(outputPath, f"{filename}.qixiang.json")


def write_output(sp, filename, index, time=None, fields=(), outputPath="", **kwargs):
    """Write the topography and ``fields`` of a model step, and remember its time.

    Parameters
    ----------
    sp : quagmire3.Quagmire
    filename, index, outputPath
        As for :meth:`underworld3.discretisation.Mesh.write_timestep`; the
        directory is created if needed.
    time : float, optional
        Model time of the step, kept in ``<filename>.qixiang.json``.
    fields : sequence of MeshVariable
        Variables written with the topography (``sp.topography`` always is).
    """
    if uw.mpi.rank == 0 and outputPath:
        os.makedirs(outputPath, exist_ok=True)
    uw.mpi.barrier()
    sp.refresh_fields()
    variables = [sp.topography] + [f for f in fields if f is not sp.topography]
    sp.mesh.write_timestep(filename, index=index, outputPath=outputPath, meshVars=variables, **kwargs)
    if uw.mpi.rank == 0:
        path = _sidecar(filename, outputPath)
        info = {"topography": sp.topography.clean_name, "times": {}}
        if os.path.exists(path):
            with open(path) as f:
                info.update(json.load(f))
        if time is not None:
            info["times"][str(int(index))] = float(time)
        with open(path, "w") as f:
            json.dump(info, f, indent=1)
    uw.mpi.barrier()


def _variable_files(filename, outputPath):
    pattern = os.path.join(outputPath, f"{filename}.mesh.*.*.h5")
    found = {}
    expr = re.compile(re.escape(filename) + r"\.mesh\.(.+)\.(\d+)\.h5$")
    for path in glob.glob(pattern):
        match = expr.search(os.path.basename(path))
        if match:
            found.setdefault(match.group(1), set()).add(int(match.group(2)))
    return found


def output_steps(filename, outputPath=""):
    """The step indices that have at least one variable file."""
    steps = set()
    for indices in _variable_files(filename, outputPath).values():
        steps |= indices
    return sorted(steps)


def output_fields(filename, outputPath="", index=None):
    """Names of the variables written (at step ``index``, or at any step)."""
    files = _variable_files(filename, outputPath)
    return sorted(name for name, indices in files.items() if index is None or index in indices)


class ModelOutput(Viewable):
    r"""The saved steps of a quagmire3 model, read back onto an underworld3 mesh.

    Parameters
    ----------
    filename : str
        The ``filename`` given to ``write_timestep`` / :func:`write_output`.
    outputPath : str
        The directory of the files.
    mesh : underworld3 Mesh, optional
        The mesh to read onto. By default it is rebuilt from
        ``<filename>.mesh.00000.h5`` (boundary labels included, so the
        outflow boundary of a point-cloud mesh is kept).
    topography : str, optional
        Name of the height variable in the files (default: the one recorded
        by :func:`write_output`, else ``"h"``, Quagmire's name).
    **quagmire_kwargs
        Passed to :class:`quagmire3.Quagmire` by :meth:`load` (e.g.
        ``downhill_neighbours=1``, ``outflow_boundaries=[...]``).

    Attributes
    ----------
    steps : list of int
    fields : list of str
        Variable names found in the files.
    times : dict
        Model time of each step (if written by :func:`write_output`).
    sp : quagmire3.Quagmire
        Created by the first :meth:`load`.
    """

    def __init__(self, filename, outputPath="", mesh=None, topography=None, **quagmire_kwargs):
        self.filename = filename
        self.outputPath = outputPath
        self.steps = output_steps(filename, outputPath)
        self.fields = output_fields(filename, outputPath)
        if not self.steps:
            raise FileNotFoundError(f"no output '{filename}' in '{outputPath or '.'}'")

        info = {}
        sidecar = _sidecar(filename, outputPath)
        if os.path.exists(sidecar):
            with open(sidecar) as f:
                info = json.load(f)
        self.times = {int(k): v for k, v in info.get("times", {}).items()}
        self.topography_name = topography or info.get("topography", "h")

        if mesh is None:
            mesh_file = os.path.join(outputPath, f"{filename}.mesh.00000.h5")
            if not os.path.exists(mesh_file):
                mesh_file = sorted(glob.glob(os.path.join(outputPath, f"{filename}.mesh.[0-9]*.h5")))[0]
            mesh = uw.discretisation.Mesh(mesh_file)
        self.mesh = mesh
        self.quagmire_kwargs = quagmire_kwargs
        self.sp = None
        self.index = None
        self._variables = {}

    def describe(self):
        """The saved steps and fields, as a record in underworld3's form."""
        times = sorted(self.times.values())
        return record("model output", self.filename, "The saved steps of a quagmire3 model.",
                      facts={"files": os.path.join(self.outputPath or ".", f"{self.filename}.*"),
                             "steps": f"{len(self.steps)}: {self.steps[0]} to {self.steps[-1]}",
                             "times": f"{times[0]:.6g} to {times[-1]:.6g}" if times else "not recorded",
                             "fields": ", ".join(self.fields),
                             "topography": self.topography_name,
                             "loaded": "none" if self.index is None else f"step {self.index}"})

    def __repr__(self):
        return (f"ModelOutput('{self.filename}', {len(self.steps)} steps "
                f"{self.steps[0]}..{self.steps[-1]}, fields {self.fields})")

    def time(self, index):
        """Model time of a step (``nan`` if not recorded)."""
        return self.times.get(int(index), np.nan)

    def read(self, name, index, into=None):
        """Read variable ``name`` of step ``index`` into a P1 MeshVariable.

        The same variable is reused (and overwritten) for every step of a
        name unless ``into`` is given. Collective.
        """
        if into is None:
            into = self._variables.get(name)
            if into is None:
                into = uw.discretisation.MeshVariable(f"qx_{name}", self.mesh, 1, degree=1)
                self._variables[name] = into
        into.read_timestep(self.filename, name, int(index), outputPath=self.outputPath)
        return into

    def values(self, name, index):
        """Variable ``name`` of step ``index`` at the P1 nodes (numpy copy)."""
        return np.array(self.read(name, index).array[:, 0, 0])

    def load(self, index):
        """Set the topography of step ``index`` and rebuild the flow network.

        Returns the :class:`quagmire3.Quagmire` (created on the first call,
        reused after).
        """
        from ..flow import Quagmire

        heights = self.values(self.topography_name, index)
        if self.sp is None:
            self.sp = Quagmire(self.mesh, **self.quagmire_kwargs)
        self.sp.set_topography(heights)
        self.index = int(index)
        return self.sp

    def read_raw(self, name, index):
        """Coordinates and values of a variable file, read with h5py (no mesh needed).

        Returns ``(coords, values)`` in the order of the file.
        """
        import h5py

        path = os.path.join(self.outputPath, f"{self.filename}.mesh.{name}.{int(index):05d}.h5")
        with h5py.File(path, "r") as f:
            coords = np.array(f["fields/coordinates"])
            values = np.array(f[f"fields/{name}"])
        return coords, values.reshape(values.shape[0], -1)


class LEMRun:
    r"""The LEM output of a coupled run, read back onto a :class:`quagmire3.Quagmire` for analysis.

    underworld3's ``LEMCoupler.write_timestep`` writes the LEM as
    ``<filename>.lem.<index>.h5`` whatever its backend. The Quagmire is built on
    the written nodes (Delaunay, in a box or on the sphere), with the LEM's
    base-level nodes as its ``Outflow`` boundary, so :class:`RiverNetwork`,
    :class:`Basins` and :class:`SedimentBudget` work on the output of any LEM.

    >>> run = LEMRun("dome", outputPath="output", downhill_neighbours=1)
    >>> sp = run.load(run.indices[-1])
    >>> network = RiverNetwork(sp, area_threshold=1.0e6)
    >>> Q = run.values("discharge", run.indices[-1])

    Parameters
    ----------
    filename, outputPath
        As given to ``LEMCoupler.write_timestep``.
    **quagmire_kwargs
        Passed to :class:`quagmire3.Quagmire` (e.g. ``downhill_neighbours=1``).

    Attributes
    ----------
    indices : list of int
    geometry : str
        ``"box"`` or ``"sphere"``.
    radius : float or None
    output : underworld3.coupling.lem.LEMOutput
        The files themselves (``output.read(index)`` gives every field and the triangles).
    """

    def __init__(self, filename, outputPath="", **quagmire_kwargs):
        from underworld3.coupling.lem import LEMOutput

        from ..mesh.points import DelaunayMesh, SphericalDelaunayMesh

        self.output = LEMOutput(filename, outputPath)
        self.indices = self.output.indices
        first = self.output.read(self.indices[0])
        if "base_level" not in first.fields:
            raise ValueError(f"'{filename}' has no base_level field: it was written before underworld3 recorded "
                             f"the LEM's base level, so its outflow is unknown")
        self.geometry, self.radius = first.geometry, first.radius
        self._nodes = first.nodes
        outflow = first.fields["base_level"] > 0.5
        if self.geometry == "sphere":
            x, y, z = (self._nodes / self.radius).T
            self.mesh = SphericalDelaunayMesh(np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(np.clip(z, -1, 1))),
                                              radius=self.radius, on_boundary=outflow, boundary_name="Outflow")
        else:
            self.mesh = DelaunayMesh(self._nodes[:, 0], self._nodes[:, 1], on_boundary=outflow,
                                     boundary_name="Outflow")
        self.quagmire_kwargs = quagmire_kwargs
        self.sp = None
        self.index = None
        self._order = None

    def __repr__(self):
        return f"LEMRun('{self.output.filename}', {len(self.indices)} steps, {self.geometry})"

    def times(self):
        """``{index: time}`` of the steps, in the units written."""
        return self.output.times()

    def _quagmire(self):
        from scipy.spatial import cKDTree

        from ..flow import Quagmire

        if self.sp is None:
            self.sp = Quagmire(self.mesh, **self.quagmire_kwargs)
            coords = np.asarray(self.sp.topography.coords_nd)
            gap, self._order = cKDTree(self._nodes).query(coords)
            # the mesh is built through the written nodes, so each P1 node is one of them up to round-off
            if gap.size and gap.max() > 1.0e-9 * np.ptp(self._nodes, axis=0).max():
                raise RuntimeError(f"a mesh node is {gap.max():.3g} from every written node")
        return self.sp

    def _step(self, index):
        step = self.output.read(index)
        # on a sphere the nodes are recovered from the draped vertices, so they agree to round-off only
        if step.nodes.shape != self._nodes.shape or \
                np.abs(step.nodes - self._nodes).max() > 1.0e-12 * np.ptp(self._nodes, axis=0).max():
            raise ValueError(f"the nodes of step {index} are not those of step {self.indices[0]}: "
                             f"LEMRun needs an LEM whose nodes stay put")
        return step

    def load(self, index):
        """Set the topography of step ``index`` and rebuild the flow network; returns the Quagmire."""
        sp = self._quagmire()
        sp.set_topography(self._step(index).elevation[self._order])
        self.index = int(index)
        return sp

    def values(self, name, index):
        """Field ``name`` of step ``index`` at this rank's P1 nodes, in the order of ``sp.topography``."""
        self._quagmire()
        return self._step(index).fields[name][self._order]
