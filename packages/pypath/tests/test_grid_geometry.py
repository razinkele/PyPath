"""The geometry of the grids the library builds: distances in kilometres.

Dispersal divides by the distance between two patches' centroids. A grid
tells it that distance in kilometres (``edge_distances`` or ``centroid_km``);
without either, the centroids are taken as degrees and multiplied by 111.
"""

import numpy as np

from pypath.spatial import create_1d_grid
from pypath.spatial.dispersal import _edge_distances, diffusion_flux


def test_neighbours_in_a_chain_are_one_spacing_apart():
    """``create_1d_grid`` documents its spacing as kilometres; read as
    degrees it was 111 times that."""
    grid = create_1d_grid(4, spacing=2.5)

    apart = _edge_distances(grid, np.array([0, 1, 2]), np.array([1, 2, 3]))

    np.testing.assert_allclose(apart, 2.5)


def test_a_chain_knows_its_centroids_in_km():
    grid = create_1d_grid(3, spacing=2.5)

    np.testing.assert_allclose(grid.centroid_km, [[0.0, 0.0], [2.5, 0.0], [5.0, 0.0]])


def test_a_chain_of_one_km_cells_exchanges_by_ficks_law():
    """Two cells of 1 km2, 1 km apart, sharing a 1 km border: the flow is
    D x the difference of their biomass."""
    grid = create_1d_grid(2, spacing=1.0)

    flux = diffusion_flux(np.array([10.0, 2.0]), 2.0, grid, grid.adjacency_matrix)

    np.testing.assert_allclose(flux, [-16.0, 16.0], rtol=1e-12)
