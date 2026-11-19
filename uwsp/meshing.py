"""Mesh helpers for surface-process models on underworld3 meshes."""

import numpy as np


def extract_surface(mesh, boundary):
    """``mesh.extract_surface(boundary)`` with the boundary label completed first.

    ``Mesh.extract_surface`` (PETSc ``DMPlexCreateSubmesh`` with marked faces)
    keeps a labelled face only when all of its vertices carry the label too.
    On gmsh-built ``SphericalShell`` meshes a few vertices of the outer
    surface (along the seam of gmsh's sphere parametrisation, the meridian at
    longitude 0) are not labelled ``Upper``. The faces touching them are
    dropped, and the extracted sphere has a hole: a strip about one cell wide
    from pole to pole at longitude 0.

    This labels every vertex in the closure of the boundary's faces with the
    boundary value, then extracts. The face set is unchanged, so the surface is
    the true boundary and still shares its vertices exactly with ``mesh``
    (``restrict`` / ``prolongate`` work as before).

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The volume mesh (e.g. a ``SphericalShell``).
    boundary : str
        Name of the boundary to extract (e.g. ``"Upper"``).

    Returns
    -------
    Mesh
        The surface mesh, ``dim = mesh.dim - 1``.
    """
    # TODO(BUG): report upstream -- SphericalShell's "Upper" label misses
    # vertices on the gmsh seam, so Mesh.extract_surface leaves a hole there.
    dm = mesh.dm
    value = mesh.boundaries[boundary].value
    label = dm.getLabel(boundary)

    f_start, f_end = dm.getHeightStratum(1)
    v_start, v_end = dm.getDepthStratum(0)
    if label.getStratumSize(value) > 0:
        points = label.getStratumIS(value).getIndices()
        for face in points[(points >= f_start) & (points < f_end)]:
            closure = dm.getTransitiveClosure(int(face))[0]
            for vertex in closure[(closure >= v_start) & (closure < v_end)]:
                if label.getValue(int(vertex)) != value:
                    label.setValue(int(vertex), value)

    return mesh.extract_surface(boundary)


def fix_manifold_xdmf(xdmf_file):
    """Repair the cell type in an XDMF file written for a surface mesh in 3-D.

    ``Mesh.write_timestep`` labels every mesh with three coordinates as
    tetrahedra or hexahedra. A triangulated surface in 3-D (``dim=2``,
    ``cdim=3``: ``SphericalManifold``, ``extract_surface``) has 3 corners per
    cell, which it writes as ``Hexahedron``; ParaView then reads 3-node cells
    as 8-node ones and crashes. This rewrites the topology type to
    ``Triangle`` (3 corners) or ``Quadrilateral`` (4 corners), read from the
    cells dataset's dimensions. Only a file whose declared cell type does not
    match its corner count is changed, so it is safe to run on any XDMF file
    (volume meshes such as the shell are left alone).

    Parameters
    ----------
    xdmf_file : str
        Path to the ``.xdmf`` file.

    Returns
    -------
    bool
        True if the file was changed.
    """
    # TODO(BUG): remove once underworld3 issue #869 (manifold meshes written
    # as Hexahedron by checkpoint_xdmf) is fixed upstream.
    import re

    with open(xdmf_file) as f:
        text = f.read()

    corners = re.search(r'TopologyType="(\w+)"\s+NumberOfElements="\d+">\s*<DataItem[^>]*'
                        r'Dimensions="\d+ (\d+)"', text)
    if corners is None:
        return False
    current, n = corners.group(1), int(corners.group(2))
    corners_of = {"Triangle": 3, "Quadrilateral": 4, "Tetrahedron": 4, "Wedge": 6, "Hexahedron": 8}
    if corners_of.get(current) == n:
        return False                     # declared type matches the cells: nothing to repair
    wanted = {3: "Triangle", 4: "Quadrilateral"}.get(n)
    if wanted is None:
        return False

    text = text.replace(f'TopologyType="{current}"', f'TopologyType="{wanted}"')
    with open(xdmf_file, "w") as f:
        f.write(text)
    return True


def write_surface_timestep(mesh, filename, index, outputPath="", meshVars=(), **kwargs):
    """``mesh.write_timestep`` for a surface mesh in 3-D, with a ParaView-readable XDMF.

    Same arguments as :meth:`underworld3.discretisation.Mesh.write_timestep`;
    the XDMF file is then repaired with :func:`fix_manifold_xdmf`. On flat and
    volume meshes it is the same as ``mesh.write_timestep``.
    """
    import os
    import underworld3 as uw

    mesh.write_timestep(filename, index=index, outputPath=outputPath, meshVars=list(meshVars), **kwargs)
    uw.mpi.barrier()
    if uw.mpi.rank == 0 and mesh.dim < mesh.cdim:
        fix_manifold_xdmf(os.path.join(outputPath, f"{filename}.mesh.{index:05}.xdmf"))
    uw.mpi.barrier()


# --------------------------------------------------------------------------- #
# Meshes from scattered points (Quagmire's create_DMPlex_from_points)          #
# --------------------------------------------------------------------------- #

OUTFLOW = "Outflow"
"""Name of the boundary label that point-cloud meshes put on their ``bmask=False`` nodes.

:class:`uwsp.Quagmire` uses this boundary as the outflow boundary by default
when the mesh defines it.
"""


def _outflow_boundaries_enum():
    from enum import Enum

    class boundaries(Enum):
        Outflow = 1

    return boundaries


def _plex_from_triangles(cells, coords, outflow_nodes):
    """A serial-built DMPlex (cells on rank 0) with the ``Outflow`` label.

    The label holds the ``outflow_nodes`` vertices and every edge joining two
    of them, so uniform refinement carries it onto the new edge midpoints, as
    Quagmire's boundary label did.
    """
    import underworld3 as uw
    from petsc4py import PETSc
    from . import _topology

    dim = 2
    cdim = coords.shape[1]
    if uw.mpi.rank != 0:
        cells = np.zeros((0, 3), dtype=PETSc.IntType)
        coords = np.zeros((0, cdim), dtype=float)
        outflow_nodes = np.zeros(0, dtype=np.int64)

    plex = PETSc.DMPlex().createFromCellList(
        dim, np.ascontiguousarray(cells, dtype=PETSc.IntType),
        np.ascontiguousarray(coords, dtype=float), interpolate=True, comm=PETSc.COMM_WORLD)
    plex.setName("uw_mesh")

    plex.createLabel(OUTFLOW)
    label = plex.getLabel(OUTFLOW)
    v_start, v_end = plex.getDepthStratum(0)
    is_outflow = np.zeros(v_end - v_start, dtype=bool)
    is_outflow[np.asarray(outflow_nodes, dtype=np.int64)] = True

    e_start, e_end = plex.getDepthStratum(1)
    edge_points = np.arange(e_start, e_end)
    if edge_points.size:
        ends = _topology.closure_points(plex, edge_points, 0) - v_start
        edge_points = edge_points[is_outflow[ends].all(axis=1)]
    points = np.concatenate((v_start + np.where(is_outflow)[0], edge_points)).astype(PETSc.IntType)
    if points.size:
        label.setStratumIS(1, PETSc.IS().createGeneral(points, comm=PETSc.COMM_SELF))
    plex.markBoundaryFaces("All_Boundaries", 1001)
    return plex


def _outflow_from_bmask(npoints, bmask):
    if bmask is None:
        return None
    bmask = np.asarray(bmask, dtype=bool).reshape(-1)
    if bmask.shape[0] != npoints:
        raise ValueError(f"bmask has {bmask.shape[0]} entries for {npoints} points")
    return np.where(~bmask)[0]


def mesh_from_points(x, y, bmask=None, refinement=None, qdegree=2, verbose=False):
    """A triangle mesh of scattered points in the plane (Delaunay).

    The underworld3 equivalent of Quagmire's
    ``meshtools.create_DMPlex_from_points``: the points are triangulated on
    rank 0 (``scipy.spatial.Delaunay`` instead of stripy), and the mesh is
    distributed when :class:`underworld3.discretisation.Mesh` is built.

    Parameters
    ----------
    x, y : array_like, shape (n,)
        Point coordinates (any planar units: degrees, metres, ...).
    bmask : array_like of bool, shape (n,), optional
        ``True`` on interior points, ``False`` on boundary (outflow) points,
        as in Quagmire. The ``False`` points form the ``Outflow`` boundary.
        Default: the convex hull of the points.
    refinement : int, optional
        Uniform refinement levels (Quagmire's ``refinement_levels``); edge
        midpoints between two outflow nodes stay outflow nodes.
    qdegree : int, default=2

    Returns
    -------
    underworld3.discretisation.Mesh
        A 2-D mesh with boundaries ``Outflow`` and ``All_Boundaries`` (the
        convex hull). Mesh nodes are not in input order: map fields onto the
        mesh by coordinates (e.g. :func:`interpolate_points`).
    """
    import underworld3 as uw
    from scipy.spatial import Delaunay

    points = np.column_stack((np.asarray(x, float).ravel(), np.asarray(y, float).ravel()))
    cells = outflow = None
    if uw.mpi.rank == 0:
        tri = Delaunay(points)
        cells = tri.simplices
        outflow = _outflow_from_bmask(len(points), bmask)
        if outflow is None:
            outflow = np.unique(tri.convex_hull)
    plex = _plex_from_triangles(cells, points, outflow)
    return uw.discretisation.Mesh(plex, degree=1, qdegree=qdegree,
                                  boundaries=_outflow_boundaries_enum(),
                                  refinement=refinement, verbose=verbose)


def lonlat_to_xyz(lon, lat, radius=1.0):
    """Cartesian coordinates of points given in degrees of longitude and latitude."""
    lon = np.radians(np.asarray(lon, float))
    lat = np.radians(np.asarray(lat, float))
    return radius * np.column_stack((np.cos(lat) * np.cos(lon),
                                     np.cos(lat) * np.sin(lon),
                                     np.sin(lat)))


def _spherical_delaunay(xyz):
    """Delaunay triangles of points on a sphere, and the indices on the hull of a region.

    A set covering the whole sphere is triangulated by its convex hull. A
    regional set is projected stereographically from the point opposite its
    mean direction: the projection maps circles to circles, so the planar
    Delaunay triangulation of the projected points is the spherical one, and
    it does not wrap round the empty part of the sphere (stripy's
    triangulation did, with very large triangles there).
    """
    from scipy.spatial import ConvexHull, Delaunay

    unit = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    centre = unit.mean(axis=0)
    if np.linalg.norm(centre) < 0.5:                 # (near-)global point set
        return ConvexHull(unit).simplices, None

    c = centre / np.linalg.norm(centre)
    a = np.cross(c, [0.0, 0.0, 1.0] if abs(c[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(c, a)
    denom = 1.0 + unit @ c
    plane = np.column_stack((unit @ a, unit @ b)) / denom[:, None]
    tri = Delaunay(plane)
    return tri.simplices, np.unique(tri.convex_hull)


def mesh_from_spherical_points(lons, lats, bmask=None, radius=1.0, refinement=None,
                               qdegree=2, verbose=False):
    """A triangulated surface on a sphere through points given in longitude and latitude.

    The underworld3 equivalent of Quagmire's
    ``meshtools.create_DMPlex_from_spherical_points``. The mesh is a
    2-manifold in 3-D (``dim=2``, ``cdim=3``), like
    :func:`underworld3.meshing.SphericalManifold`, so :class:`uwsp.Quagmire`
    routes flow on it with chord distances and the surface gradient.

    Parameters
    ----------
    lons, lats : array_like, shape (n,)
        Point positions in degrees.
    bmask : array_like of bool, shape (n,), optional
        ``True`` on interior points, ``False`` on outflow points. Default: the
        rim of a regional point set; none for a global one (use
        ``Quagmire(base_level=...)`` there).
    radius : float, default=1.0
    refinement : int, optional
        Uniform refinement levels; new vertices are moved back onto the sphere.

    Returns
    -------
    underworld3.discretisation.Mesh
    """
    import underworld3 as uw

    xyz = lonlat_to_xyz(lons, lats, radius)
    cells = outflow = None
    if uw.mpi.rank == 0:
        cells, rim = _spherical_delaunay(xyz)
        outflow = _outflow_from_bmask(len(xyz), bmask)
        if outflow is None:
            outflow = rim if rim is not None else np.zeros(0, dtype=np.int64)
        # consistent outward orientation of the triangles
        p = xyz[cells]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        flip = (normal * p.mean(axis=1)).sum(axis=1) < 0.0
        cells[flip] = cells[flip][:, ::-1]
    plex = _plex_from_triangles(cells, xyz, outflow)

    def _snap(dm):
        c = dm.getCoordinatesLocal()
        coords = c.array.reshape(-1, 3)
        coords *= (radius / np.maximum(np.linalg.norm(coords, axis=1), 1.0e-30))[:, None]
        c.array[...] = coords.reshape(-1)
        dm.setCoordinatesLocal(c)

    return uw.discretisation.Mesh(plex, degree=1, qdegree=qdegree,
                                  boundaries=_outflow_boundaries_enum(),
                                  refinement=refinement, refinement_callback=_snap,
                                  verbose=verbose)


def interpolate_points(points, values, mesh_coords, method="nearest"):
    """Values given at scattered ``points`` sampled at mesh node coordinates.

    Use it to carry data defined on the input points of
    :func:`mesh_from_points` onto the (reordered, distributed, perhaps
    refined) mesh nodes. ``"nearest"`` returns the input value of the point
    each node sits on; ``"linear"`` interpolates in the Delaunay triangles
    (planar points only).
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, float)
    mesh_coords = np.asarray(mesh_coords, float)
    if method == "linear":
        from scipy.interpolate import LinearNDInterpolator
        out = LinearNDInterpolator(points, values)(mesh_coords)
        missing = np.isnan(out)
        if missing.any():
            out[missing] = np.asarray(values)[cKDTree(points).query(mesh_coords[missing])[1]]
        return out
    return np.asarray(values)[cKDTree(points).query(mesh_coords)[1]]


def load_surface_mesh(filename, outflow=None, qdegree=2, verbose=False):
    """Rebuild a triangulated surface mesh saved with ``write_timestep`` / :func:`write_surface_timestep`.

    ``uw.discretisation.Mesh("<name>.mesh.00000.h5")`` reloads a surface in 3-D
    (``dim=2``, ``cdim=3``) with only two coordinates, which then fails. This
    reads the vertices and triangles from the file instead and builds the
    mesh from them (on rank 0, then distributed), keeping all three
    coordinates. Fields saved with the mesh are read back with
    ``var.read_timestep(...)``, which matches nodes by coordinates.

    Parameters
    ----------
    filename : str
        The ``.mesh.NNNNN.h5`` file.
    outflow : array_like of bool, optional
        ``True`` on the saved vertices (in file order) that form the
        ``Outflow`` boundary. Labels are not stored in the file, so they are
        lost otherwise (a global sphere needs none: use ``base_level``).

    Returns
    -------
    underworld3.discretisation.Mesh
    """
    # TODO(BUG): report upstream -- Mesh(h5) drops the third coordinate of a
    # manifold mesh (cdim 3 -> 2), like the gmsh path SphericalManifold works around.
    import h5py
    import underworld3 as uw

    vertices = cells = outflow_nodes = None
    if uw.mpi.rank == 0:
        with h5py.File(filename, "r") as f:
            vertices = np.asarray(f["geometry/vertices"])
            cells = np.asarray(f["viz/topology/cells"])
        outflow_nodes = (np.zeros(0, dtype=np.int64) if outflow is None
                         else np.where(np.asarray(outflow, dtype=bool))[0])
    plex = _plex_from_triangles(cells, vertices, outflow_nodes)
    return uw.discretisation.Mesh(plex, degree=1, qdegree=qdegree,
                                  boundaries=_outflow_boundaries_enum(), verbose=verbose)


def read_surface_field(variable, filename, data_name=None):
    """Read a saved field into a variable on a surface mesh in 3-D, matching nodes by coordinates.

    ``MeshVariable.read_timestep`` reshapes the saved coordinates with the
    mesh's topological dimension, which fails for a surface in 3-D
    (``dim=2``, ``cdim=3``). This reads the ``fields/coordinates`` and
    ``fields/<data_name>`` datasets of a ``write_timestep`` variable file and
    gives each local node the value saved at the nearest saved point. Every
    rank reads the whole file, so it suits meshes of up to a few million nodes.

    Parameters
    ----------
    variable : MeshVariable
        Target (any number of components).
    filename : str
        The variable file, e.g. ``"output/name.mesh.h.00000.h5"``.
    data_name : str, optional
        Dataset name inside ``fields/``; default ``variable.clean_name`` (as written).
    """
    # TODO(BUG): report upstream -- read_timestep uses mesh.dim, not cdim, for
    # the saved coordinates of a manifold mesh.
    import h5py
    from scipy.spatial import cKDTree

    if data_name is None:
        data_name = getattr(variable, "clean_name", variable.name)
    with h5py.File(filename, "r") as f:
        coords = np.asarray(f["fields/coordinates"])
        values = np.asarray(f[f"fields/{data_name}"])
    values = values.reshape(coords.shape[0], -1)
    nearest = cKDTree(coords).query(np.asarray(variable.coords, dtype=float))[1]
    variable.array[...] = values[nearest].reshape(variable.array.shape)
    return variable


def icosahedral_points(level, include_face_points=False, rotate=True):
    """Points of an icosahedron subdivided ``level`` times, projected onto the unit sphere.

    The point set of stripy's ``icosahedral_mesh`` (Quagmire's
    ``meshtools.global_CO_mesh`` starts from it): level ``k`` has
    ``10 * 4**k + 2`` points.

    Parameters
    ----------
    level : int
    include_face_points : bool, default=False
        Also return the centroid of every triangle of that level.
    rotate : bool, default=True
        Turn the point set by a fixed, generic small rotation. PETSc's FVM
        geometry (``DMPlexComputeGeometryFVM``) orients the edges of a surface
        in 3-D using only the first two coordinates, and reports "Direction for
        face ... could not be fixed" (harmless; the mesh is unaffected) when a
        cell-to-edge direction is parallel to the z axis. The symmetric
        orientation puts many edges exactly there; a generic rotation avoids
        that on the unrefined mesh.

    Returns
    -------
    xyz : numpy.ndarray, shape (n, 3)
    """
    t = (1.0 + 5.0 ** 0.5) / 2.0
    verts = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                      [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    faces = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                      [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                      [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    verts /= np.linalg.norm(verts, axis=1)[:, None]
    for _ in range(int(level)):
        edges = np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
        edges, inverse = np.unique(edges, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        mid = verts[edges].mean(axis=1)
        mid /= np.linalg.norm(mid, axis=1)[:, None]
        m = len(verts) + inverse.reshape(3, -1)          # midpoint ids of edges 01, 12, 20
        a, b, c = faces.T
        faces = np.vstack((np.c_[a, m[0], m[2]], np.c_[b, m[1], m[0]], np.c_[c, m[2], m[1]], np.c_[m[0], m[1], m[2]]))
        verts = np.vstack((verts, mid))
    if include_face_points:
        centres = verts[faces].mean(axis=1)
        centres /= np.linalg.norm(centres, axis=1)[:, None]
        verts = np.vstack((verts, centres))
    if rotate:
        # rotation by 0.1 rad about the axis (1, 2, 3) / sqrt(14)
        axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rotation = np.eye(3) + np.sin(0.1) * k + (1.0 - np.cos(0.1)) * k @ k
        verts = verts @ rotation.T
    return verts
