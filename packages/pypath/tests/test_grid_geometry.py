"""The geometry of the grids the library builds: distances in kilometres.

Dispersal divides by the distance between two patches' centroids. A grid
tells it that distance in kilometres (``edge_distances`` or ``centroid_km``);
without either, the centroids are taken as degrees and multiplied by 111.
"""

import numpy as np
import pytest

from pypath.spatial import create_1d_grid, create_regular_grid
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


# --- the regular grid --------------------------------------------------------

BALTIC = (20.0, 54.0, 22.0, 56.0)  # two degrees each way around 55 N
KM_NS = 111.0
KM_EW = 111.0 * np.cos(np.radians(55.0))  # 63.7 km to a degree of longitude


def test_a_regular_grid_counts_a_degree_of_longitude_by_its_latitude():
    """It counted 111 km both ways, so at 55 N a cell was taken to be 1.74
    times as wide as it is on the ground."""
    grid = create_regular_grid(BALTIC, nx=4, ny=4)  # half a degree each way

    np.testing.assert_allclose(grid.patch_areas, (0.5 * KM_EW) * (0.5 * KM_NS))
    east_west = _edge_distances(grid, np.array([0]), np.array([1]))
    north_south = _edge_distances(grid, np.array([0]), np.array([4]))
    np.testing.assert_allclose(east_west, 0.5 * KM_EW)
    np.testing.assert_allclose(north_south, 0.5 * KM_NS)
    # two cells side by side share a cell's height, two in a column its width
    np.testing.assert_allclose(grid.edge_lengths[(0, 1)], 0.5 * KM_NS)
    np.testing.assert_allclose(grid.edge_lengths[(0, 4)], 0.5 * KM_EW)


def test_a_regular_grid_keeps_longitude_and_latitude_and_adds_the_km_plane():
    grid = create_regular_grid(BALTIC, nx=4, ny=4)

    np.testing.assert_allclose(grid.patch_centroids[0], [20.25, 54.25])
    np.testing.assert_allclose(grid.patch_centroids[-1], [21.75, 55.75])
    assert grid.centroid_km.shape == (16, 2)
    corner_to_corner = grid.centroid_km[-1] - grid.centroid_km[0]
    np.testing.assert_allclose(corner_to_corner, [1.5 * KM_EW, 1.5 * KM_NS])


def test_everything_that_measures_distance_on_a_regular_grid_agrees():
    """Dispersal, the connectivity matrices and effort by distance from port
    each read the grid's distances their own way."""
    from pypath.spatial.connectivity import (
        build_distance_matrix,
        calculate_patch_distances,
    )
    from pypath.spatial.fishing import _distance_points

    grid = create_regular_grid(BALTIC, nx=4, ny=4)
    pairs = (np.array([0, 0, 5]), np.array([1, 4, 6]))

    dispersal = _edge_distances(grid, *pairs)
    np.testing.assert_allclose(calculate_patch_distances(grid)[pairs], dispersal)
    np.testing.assert_allclose(build_distance_matrix(grid)[pairs], dispersal)
    points, km_per_unit = _distance_points(grid)
    by_port = np.linalg.norm(points[pairs[0]] - points[pairs[1]], axis=1) * km_per_unit
    np.testing.assert_allclose(by_port, dispersal)


def test_a_planar_lattice_has_equal_cells_of_111_km_wherever_it_is():
    """A lattice that stands for no place: what ``create_regular_grid`` built
    for every grid, kept for the grids that mean it."""
    for south in (0.0, 54.0):
        grid = create_regular_grid((0.0, south, 4.0, south + 3.0), 4, 3, planar=True)

        np.testing.assert_array_equal(grid.patch_areas, 111.0 * 111.0)
        assert set(grid.edge_lengths.values()) == {111.0}
        apart = _edge_distances(grid, np.array([0, 0]), np.array([1, 4]))
        np.testing.assert_allclose(apart, 111.0)
        assert grid.centroid_km is None


def test_on_the_equator_a_regular_grid_is_the_planar_lattice():
    bounds = (0.0, -1.5, 4.0, 1.5)
    geographic = create_regular_grid(bounds, 4, 3)
    planar = create_regular_grid(bounds, 4, 3, planar=True)

    np.testing.assert_allclose(geographic.patch_areas, planar.patch_areas)
    for edge, length in planar.edge_lengths.items():
        np.testing.assert_allclose(geographic.edge_lengths[edge], length)
    rows, cols = np.array([0, 0]), np.array([1, 4])
    np.testing.assert_allclose(
        _edge_distances(geographic, rows, cols), _edge_distances(planar, rows, cols)
    )


def test_the_grid_class_builds_both_kinds():
    from pypath.spatial import EcospaceGrid

    geographic = EcospaceGrid.from_regular_grid(BALTIC, 4, 4)
    planar = EcospaceGrid.from_regular_grid(BALTIC, 4, 4, planar=True)

    np.testing.assert_allclose(geographic.patch_areas, (0.5 * KM_EW) * (0.5 * KM_NS))
    np.testing.assert_allclose(planar.patch_areas, (0.5 * 111.0) ** 2)


def test_a_chain_and_a_row_of_the_lattice_give_the_same_run():
    """Six cells in a row either way: each neighbour a cell's side away
    across a border of a cell's side. A chain exchanged 111 times less."""
    import warnings

    from pypath.spatial import EcospaceParams, rsim_run_spatial
    from tests.spatial_chain_support import chain_scenario

    def run(grid):
        scenario = chain_scenario()
        ng = scenario.params.NUM_GROUPS + 1
        capacity = np.ones((ng, 6))
        capacity[1:4, :3] = 0.5  # a pattern, so that movement has work to do
        ecospace = EcospaceParams(
            grid=grid,
            habitat_preference=np.ones((ng, 6)),
            habitat_capacity=capacity,
            dispersal_rate=np.full(ng, 2.0),
            advection_enabled=np.zeros(ng, dtype=bool),
            gravity_strength=np.zeros(ng),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(
                rsim_run_spatial(scenario, ecospace=ecospace).out_Biomass_spatial
            )

    chain = run(create_1d_grid(6, spacing=1.0))
    row = run(create_regular_grid((0, 0, 6, 1), nx=6, ny=1, planar=True))

    assert np.ptp(chain[-1, 1]) > 0.1, "the patches differ, so movement matters"
    np.testing.assert_allclose(chain, row, rtol=1e-9)


@pytest.mark.parametrize(
    "bounds",
    [(0, 0, 200, 200), (0, -120, 10, -100), (0, 80, 10, 100)],
    ids=["a lattice of 200 units", "south of the pole", "across the pole"],
)
def test_bounds_that_are_no_latitudes_are_refused_and_the_lattice_is_named(bounds):
    """Read as latitudes, a box up to 200 has its middle at 100 N, where the
    cosine is negative: the cells came out with negative widths and areas."""
    with pytest.raises(ValueError, match="planar=True"):
        create_regular_grid(bounds, nx=4, ny=4)

    lattice = create_regular_grid(bounds, nx=4, ny=4, planar=True)
    assert np.all(lattice.patch_areas > 0)


def test_a_box_up_to_the_pole_is_still_a_grid():
    grid = create_regular_grid((0, 60, 40, 90), nx=4, ny=3)

    assert np.all(grid.patch_areas > 0)
    assert all(length > 0 for length in grid.edge_lengths.values())
