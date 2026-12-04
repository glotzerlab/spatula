# Copyright (c) 2021-2026 The Regents of the University of Michigan
# Part of spatula, released under the BSD 3-Clause License.

"""Python interface for the package.

Provides the `PGOP` and `BOOSOP` class which computes the point group symmetry for a
particle's neighborhood or its local bond orientation order diagram.
"""

import warnings

import numpy as np

import spatula._spatula_nb

from . import freud, optimize, representations
from .boosop import _get_neighbors


class PGOP:
    r"""Compute the point group symmetry order for a given point cloud.

    This class implements the algorithm highlighted in :cite:`fijan2025quantifying`. It
    detects the point group symmetry of a point in space based on the surrounding
    points. Rather than treating the neighbor vectors as delta functions, this class
    treats these vectors as a Gaussian distribution. This enables continuous evaluation
    of the point group symmetry.
    """

    def __init__(
        self,
        symmetries: list[str],
        optimizer: spatula.optimize.Optimizer,
        mode: str = "full",
        compute_per_operator_values_for_final_orientation: bool = False,
        metric: str = "BC",
    ):
        r"""Create a PGOP object.

        This class implements the algorithm highlighted in :cite:`fijan2025quantifying`.
        All point groups of finite order are supported.


        Parameters
        ----------
        symmetries : list[str]
            A list of point groups to test each particles' neighborhood. Uses
            Schoenflies notation and is case sensitive. Options are :math:`C_i`,
            :math:`C_s`, :math:`C_n`, :math:`C_{nh}`, :math:`C_{nv}`, :math:`S_n`,
            :math:`D_n`, :math:`D_{nh}`, :math:`D_{nd}`, :math:`T`, :math:`T_h`,
            :math:`T_d`, :math:`O`, :math:`O_h`, :math:`I`, :math:`I_h`, where :math:`n`
            where n should be replaced with group order (an integer) and passed as a
            list of strings.
        optimizer : spatula.optimize.Optimizer
            An optimizer to optimize the rotation of the particle's local
            neighborhoods. When using ``spatula.optimize.NoOptimization``, the
            provided fixed orientation is applied by rotating symmetry operators
            once up front. The orientation comes from
            ``NoOptimization(orientation=...)`` in ``[w, x, y, z]`` convention
            and is normalized internally.
            An :math:`S^2` mesh emits a warning if any requested group is
            sensitive to twist about the mesh's canonical z-axis.
        mode : str, optional
            The mode to use for the computation. Either "full" or "boo". Defaults to
            "full". "full" computes the full point group symmetry order parameter (PGOP)
            while "boo" computes the point group symmetry order of the bond
            orientational order diagram (PGOP-BOOD).
        compute_per_operator_values_for_final_orientation : bool, optional
            Whether to compute the PGOP values for all subgroups of point group
            symmetries of interest, at same orientation as the point group of interest
            PGOP value. Defaults to False. `order` values are in order point group
            symmetry, order for symmetry operators of this point group in order given by
            the representations.matrices, order for second point group symmetry, etc.
        metric : str, optional
            The metric to report. ``"BC"`` reports the Bhattacharyya coefficient and
            ``"HD"`` reports the Hellinger distance,
            :math:`\sqrt{1 - \mathrm{BC}}`.

            ``"HD"`` obeys the triangle inequality while ``"BC"`` does not. This means
            HD values are true distances and can be compared on a linear distance scale
            (e.g., ``0.2`` is twice the distance of ``0.1``), making HD preferable for
            distance-based workflows such as clustering, nearest-neighbor search, and
            thresholding by geometric separation.

            Interpretation:

            - ``metric="BC"``: 1 means maximally ordered (perfect overlap), 0 means
              disordered/no overlap.
            - ``metric="HD"``: 0 means maximally ordered (zero distance), larger values
              mean less ordered. Defaults to ``"BC"``.

        """
        if isinstance(symmetries, str):
            raise ValueError("symmetries must be an iterable of str instances.")
        self._symmetries = symmetries
        metric = metric.upper()
        if metric not in {"BC", "HD"}:
            msg = f"Metric '{metric}' is not valid (valid params: {{'BC', 'HD'}})"
            raise ValueError(msg)
        self._metric = metric
        # computing the PGOP
        self._optimizer = optimizer
        matrices = []
        check_s2_mesh = getattr(optimizer, "_uses_s2_mesh", False)
        incompatible_groups = []
        for point_group in self._symmetries:
            pg = representations.CartesianRepMatrix(point_group)
            if check_s2_mesh and not optimize._supports_s2_mesh(pg.matrices):
                incompatible_groups.append(point_group)
            # skips E operator if group is not C1
            if point_group == "C1":
                matrices.append(pg.condensed_matrices.astype(np.float32))
            else:
                matrices.append(pg.condensed_matrices.astype(np.float32)[9:])
        if mode == "full":
            m_mode = 0
        elif mode == "boo":
            m_mode = 1
        else:
            msg = f"Mode '{mode}' is not valid (valid params: {{'full', 'boo'}})"
            raise ValueError(msg)
        if incompatible_groups:
            groups = ", ".join(incompatible_groups)
            warnings.warn(
                f"The S² mesh may miss orientations for {groups} because their "
                "operators depend on twists about the z-axis. "
                "Use Mesh.from_lattice() to sample the full orientation space.",
                UserWarning,
                stacklevel=2,
            )
        self._mode = mode
        self._compute_per_operator = compute_per_operator_values_for_final_orientation
        self._cpp = spatula._spatula_nb.PGOP(
            matrices,
            optimizer._cpp,
            m_mode,
            compute_per_operator_values_for_final_orientation,
        )
        self._order = None
        self._rotations = None

    def compute(
        self,
        system: tuple[freud.box.Box, np.ndarray],
        sigmas: np.ndarray | float | None,
        neighbors: freud.locality.NeighborList | freud.locality.NeighborQuery,
        query_points: np.ndarray | None = None,
    ):
        """Compute the point group symmetry for a given system and neighbor.

        Parameters
        ----------
        system: tuple[freud.box.Box, np.ndarray]
            A ``freud`` system-like object. Common examples include a tuple of
            a `freud.box.Box` and a `numpy.ndarray` of positions and a
            `gsd.hoomd.Frame`.
        sigmas: np.ndarray | float
            The standard deviation of the Gaussian distribution for each particle for
            mode "full". If mode is "boo", the kappa parameter for the von-Mises-Fisher.
            Note that for gaussian distribution, smaller sigma values are more
            concentrated and larger sigma values are more spread out. For von-Mises-
            Fisher distribution, smaller kappa values are more spread out and larger
            kappa values are more concentrated.
            If a float is passed, the same value is used for all particles. If `None` is
            passed, sigma is determined as the value at which the gaussian function
            value evaluated at half of the smallest bond distance has 25% height of max
            gaussian height for the same sigma for the "full" mode. In the "boo" mode,
            the default value is 15.0.
        neighbors: freud.locality.NeighborList | freud.locality.NeighborQuery | dict
            Neighbors used for the computation. If a `freud.locality.NeighborList` is
            passed, the neighbors are used directly (in this case ``query_points``
            should not be given as they are ignored). If a
            `freud.locality.NeighborQuery` is passed, the neighbors are computed using
            the query (working in conjunction with query points). If a dictionary is
            used it should be used as freud's neighbor query dictionary (can also be
            used in conjunction with ``query_points``).
        query_points : np.ndarray | None, optional
            The points to compute the PGOP for. Defaults to ``None`` which
            computes the PGOP for all points in the system. The shape should be
            ``(N_p, 3)`` where ``N_p`` is the number of points.

        """
        dist, neighbors = _get_neighbors(system, neighbors, query_points)
        if isinstance(sigmas, (float, int)):
            sigmas = np.full(
                neighbors.num_points * neighbors.num_query_points,
                sigmas,
                dtype=np.float32,
            )
        elif isinstance(sigmas, (np.ndarray, list)):
            if len(sigmas) != neighbors.num_points:
                raise ValueError(
                    "sigmas must be a float, a list of floats or an array of floats "
                    "with the same length as the number of points in the system."
                )
            sigmas = np.array(
                [sigmas[i] for i in neighbors.point_indices], dtype=np.float32
            )
        elif sigmas is None:
            distances = np.linalg.norm(dist, axis=1)
            # filter distances that are smaller then 0.001 of mean distance
            filter = distances > 0.001 * np.mean(distances)
            if self.mode == "full":
                distances_filtered = distances[filter]
                # find gaussian width sigma at which the value of the gaussian function
                # at half of the smallest bond distance has 25% height of max gaussian
                # height for the same sigma
                sigma = np.min(distances_filtered) * 0.5 / (np.sqrt(-2 * np.log(0.25)))
            elif self.mode == "boo":
                bond_vectors = dist[filter] / np.linalg.norm(
                    dist[filter], axis=1, keepdims=True
                )
                # Get segments to split bond vectors into neighborhoods
                min_angular_dists = []
                # Iterate over neighborhoods
                for iseg in range(len(neighbors.segments)):
                    cseg = neighbors.segments[iseg]
                    nseg = (
                        neighbors.segments[iseg + 1]
                        if iseg + 1 < len(neighbors.segments)
                        else len(neighbors.point_indices)
                    )
                    neighborhood_vectors = bond_vectors[cseg:nseg]
                    # Compute pairwise angular distances within the neighborhood
                    angular_dists = np.arccos(
                        np.clip(
                            np.dot(neighborhood_vectors, neighborhood_vectors.T),
                            -1.0,
                            1.0,
                        )
                    )
                    # Mask diagonal to ignore self-distances
                    np.fill_diagonal(angular_dists, np.inf)
                    # flatten angular dists and remove zeros if present
                    angular_dists = angular_dists.flatten()
                    angular_dists = angular_dists[angular_dists > 0]
                    min_angular_dists.append(np.min(angular_dists))
                # Find the global minimum angular distance across all neighborhoods
                min_angular_dist = np.min(min_angular_dists)
                # this is the minimum resolution that will work for optimization
                if min_angular_dist < 0.33:
                    min_angular_dist = 0.33
                # again 25% height of max fisher distribution height
                sigma = np.log(0.25) / (np.cos(min_angular_dist * 0.5) - 1)
            sigmas = np.full(
                neighbors.num_points * neighbors.num_query_points,
                sigma,
                dtype=np.float32,
            )
        else:
            raise ValueError(
                "sigmas must be a float, a list of floats or an array of floats "
                "with the same length as the number of points in the system."
            )
        self._sigmas = sigmas
        self._order, self._rotations = self._cpp.compute(
            dist.astype(np.float32),
            neighbors.weights.astype(np.float32),
            neighbors.neighbor_counts.astype(np.int32),
            sigmas.astype(np.float32),
        )
        if self.metric == "HD":
            np.clip(self._order, 0.0, 1.0, out=self._order)
            np.subtract(1.0, self._order, out=self._order)
            np.sqrt(self._order, out=self._order)

    @property
    def order(self) -> np.ndarray:
        """:math:`(N_p, N_{sym})` numpy.ndarray of float: Order parameter in [0,1].

        The symmetry order is consistent with the order passed to
        `PGOP.compute`.

        Value interpretation depends on ``self.metric``:
        - ``metric="BC"``: 1 = ordered, 0 = disordered.
        - ``metric="HD"``: 0 = ordered, 1 = disordered.

        """
        if self._order is None:
            raise ValueError("PGOP not computed, call compute first.")
        return self._order

    @property
    def rotations(self) -> np.ndarray:
        """:math:`(N_p, N_{sym}, 4)` numpy.ndarray of float: Optimal rotations.

        The optimal rotations of local neighborhoods that maximize the value of PGOP for
        each query particle and each point group. Rotations are expressed as
        quaternions. Note that these use different convention to scipy! The convention
        used here is [w,x,y,z]. The scipy convention is [x,y,z,w].
        """
        if self._rotations is None:
            raise ValueError("PGOP not computed, call compute first.")
        return self._rotations

    @property
    def sigmas(self) -> np.ndarray:
        """The standard deviation of the Gaussian distribution for each particle."""
        if self._sigmas is None:
            raise ValueError("PGOP not computed, call compute first.")
        return self._sigmas

    @property
    def symmetries(self) -> list[str]:
        """The point group symmetries tested."""
        return self._symmetries

    @property
    def mode(self) -> str:
        """The mode used for the computation."""
        return self._mode

    @property
    def metric(self) -> str:
        """The metric used for the reported order values."""
        return self._metric
