"""Tests for marine data module."""

import json
import logging
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestMarineDataCache:
    """Tests for MarineDataCache."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_cache_miss_returns_none(self):
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        assert cache.get("nonexistent") is None

    def test_cache_put_and_get(self):
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        cache.put("test_key", b"hello world")
        assert cache.get("test_key") == b"hello world"

    def test_cache_key_deterministic(self):
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        k1 = cache.cache_key(bbox=(1.0, 2.0, 3.0, 4.0), layer="habitats")
        k2 = cache.cache_key(bbox=(1.0, 2.0, 3.0, 4.0), layer="habitats")
        assert k1 == k2

    def test_cache_key_differs_for_different_params(self):
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        k1 = cache.cache_key(bbox=(1.0, 2.0, 3.0, 4.0), layer="habitats")
        k2 = cache.cache_key(bbox=(5.0, 6.0, 7.0, 8.0), layer="habitats")
        assert k1 != k2

    def test_cache_creates_directory(self):
        subdir = os.path.join(self.tmpdir, "sub", "cache")
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=subdir)
        cache.put("key", b"data")
        assert os.path.isdir(subdir)

    def test_an_entry_is_moved_into_place_whole(self, monkeypatch):
        """A reader finds a whole entry or none, never the part written so
        far: two sessions of the app may ask for the same area at once."""
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        cache.put("key", b"old")
        seen = []
        replace = os.replace

        def watching(source, target):
            # the moment before the entry changes: the new one lies complete
            # beside it, and a reader still gets the old one
            with open(source, "rb") as part:
                seen.append((part.read(), cache.get("key")))
            replace(source, target)

        monkeypatch.setattr(os, "replace", watching)
        cache.put("key", b"new entry")

        assert seen == [(b"new entry", b"old")]
        assert cache.get("key") == b"new entry"
        assert os.listdir(self.tmpdir) == ["key"]

    def test_a_write_that_fails_leaves_the_entry_as_it_was(self, monkeypatch):
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        cache.put("key", b"old")

        def failing(source, target):
            raise OSError("no space left")

        monkeypatch.setattr(os, "replace", failing)
        with pytest.raises(OSError, match="no space left"):
            cache.put("key", b"new entry")

        assert cache.get("key") == b"old"
        assert os.listdir(self.tmpdir) == ["key"]

    def test_a_write_that_stops_half_way_leaves_nothing_behind(self, monkeypatch):
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        cache.put("key", b"old")

        def stopping(path, data):
            with open(path, "wb") as part:
                part.write(data[:3])
            raise OSError("no space left")

        monkeypatch.setattr(Path, "write_bytes", stopping)
        with pytest.raises(OSError, match="no space left"):
            cache.put("key", b"new entry")

        assert cache.get("key") == b"old"
        assert os.listdir(self.tmpdir) == ["key"]

    def test_two_writers_of_one_entry_each_write_a_part_of_their_own(self, monkeypatch):
        """A second writer that ends while the first is between its write and
        its move leaves the first one's part where it lies."""
        from pypath.io.marine_data import MarineDataCache

        cache = MarineDataCache(cache_dir=self.tmpdir)
        replace = os.replace
        parts = []

        def another_ends_first(source, target):
            parts.append(os.fspath(source))
            if len(parts) == 1:
                cache.put("key", b"the second writer's")
            replace(source, target)

        monkeypatch.setattr(os, "replace", another_ends_first)
        cache.put("key", b"the first writer's")

        assert cache.get("key") == b"the first writer's"
        assert os.listdir(self.tmpdir) == ["key"]
        assert len(set(parts)) == 2
        # beside the entry, so that the move never crosses to another disk
        assert {os.path.dirname(part) for part in parts} == {self.tmpdir}


def _has_geopandas():
    try:
        import geopandas  # noqa: F401

        return True
    except ImportError:
        return False


class TestEMODnetHabitatsClient:
    """Tests for EMODnetHabitatsClient with mocked HTTP."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_mock_geojson(self):
        """Create a minimal GeoJSON FeatureCollection for testing."""
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"EUNIScomb": "A5.23"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [20.0, 55.0],
                                [21.0, 55.0],
                                [21.0, 56.0],
                                [20.0, 56.0],
                                [20.0, 55.0],
                            ]
                        ],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {"EUNIScomb": "A5.33"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [21.0, 55.0],
                                [22.0, 55.0],
                                [22.0, 56.0],
                                [21.0, 56.0],
                                [21.0, 55.0],
                            ]
                        ],
                    },
                },
            ],
        }

    @pytest.mark.skipif(not _has_geopandas(), reason="geopandas not installed")
    @patch("requests.get")
    def test_fetch_euseamap_returns_geodataframe(self, mock_get):
        import geopandas as gpd

        from pypath.io.marine_data import EMODnetHabitatsClient, MarineDataCache

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = json.dumps(self._make_mock_geojson()).encode()
        mock_get.return_value = mock_response

        cache = MarineDataCache(cache_dir=self.tmpdir)
        client = EMODnetHabitatsClient(cache=cache)
        gdf = client.fetch_euseamap(bbox=(20.0, 55.0, 22.0, 56.0))

        assert isinstance(gdf, gpd.GeoDataFrame)
        assert len(gdf) == 2
        assert "EUNIScomb" in gdf.columns

    @pytest.mark.skipif(not _has_geopandas(), reason="geopandas not installed")
    @patch("requests.get")
    def test_habitats_that_cannot_be_cached_are_still_returned(
        self, mock_get, monkeypatch, caplog
    ):
        """The download succeeded: a cache that cannot be written (a full
        disk, or on Windows an entry another session is reading) costs the
        next caller a second download, not this one its answer."""
        from pypath.io.marine_data import EMODnetHabitatsClient, MarineDataCache

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = json.dumps(self._make_mock_geojson()).encode()
        mock_get.return_value = mock_response

        def refusing(self, key, data):
            raise PermissionError("the entry is in use")

        monkeypatch.setattr(MarineDataCache, "put", refusing)
        client = EMODnetHabitatsClient(cache=MarineDataCache(cache_dir=self.tmpdir))
        with caplog.at_level(logging.WARNING, logger="pypath.io.marine_data"):
            gdf = client.fetch_euseamap(bbox=(20.0, 55.0, 22.0, 56.0))

        assert len(gdf) == 2
        assert "the entry is in use" in caplog.text

    @pytest.mark.skipif(not _has_geopandas(), reason="geopandas not installed")
    def test_get_habitat_types_extracts_level3(self):
        import geopandas as gpd
        from shapely.geometry import Polygon as ShapelyPolygon

        from pypath.io.marine_data import EMODnetHabitatsClient, MarineDataCache

        gdf = gpd.GeoDataFrame(
            {"EUNIScomb": ["A5.23", "A5.33", "A5.23"]},
            geometry=[
                ShapelyPolygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                ShapelyPolygon([(1, 0), (2, 0), (2, 1), (1, 1)]),
                ShapelyPolygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
            ],
            crs="EPSG:4326",
        )
        cache = MarineDataCache(cache_dir=self.tmpdir)
        client = EMODnetHabitatsClient(cache=cache)
        types = client.get_habitat_types(gdf, level=3)

        assert sorted(types) == ["A5.2", "A5.3"]


class TestEMODnetBathymetryClient:
    """Tests for EMODnetBathymetryClient with mocked HTTP."""

    def setup_method(self):
        import tempfile

        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    @patch("requests.get")
    def test_depths_that_cannot_be_cached_are_still_returned(
        self, mock_get, monkeypatch, caplog
    ):
        from pypath.io.marine_data import EMODnetBathymetryClient, MarineDataCache

        mock_get.return_value = MagicMock(status_code=200, content=b"a raster")

        def refusing(self, key, data):
            raise OSError("no space left")

        monkeypatch.setattr(MarineDataCache, "put", refusing)
        monkeypatch.setattr(
            EMODnetBathymetryClient,
            "_read_geotiff_bytes",
            staticmethod(lambda data: ("read", data)),
        )
        client = EMODnetBathymetryClient(cache=MarineDataCache(cache_dir=self.tmpdir))
        with caplog.at_level(logging.WARNING, logger="pypath.io.marine_data"):
            depths = client.fetch_depth(bbox=(20.0, 55.0, 22.0, 56.0))

        assert depths == ("read", b"a raster")
        assert "no space left" in caplog.text

    @pytest.mark.skipif(not _has_geopandas(), reason="geopandas not installed")
    def test_sample_to_grid_returns_correct_shape(self):
        from pypath.io.marine_data import EMODnetBathymetryClient, MarineDataCache
        from pypath.spatial.ecospace_params import EcospaceGrid

        grid = EcospaceGrid.from_regular_grid(
            bounds=(20.0, 55.0, 21.0, 56.0), nx=3, ny=3
        )
        # Simulate a depth raster: 10x10 grid of values
        raster = np.arange(100, dtype=float).reshape(10, 10)
        # affine-like transform: (x_origin, pixel_width, 0, y_origin, 0, -pixel_height)
        transform = (20.0, 0.1, 0.0, 56.0, 0.0, -0.1)

        cache = MarineDataCache(cache_dir=self.tmpdir)
        client = EMODnetBathymetryClient(cache=cache)
        depth = client.sample_to_grid(raster, transform, grid)

        assert depth.shape == (grid.n_patches,)
        assert np.all(np.isfinite(depth))


class TestSalinityLoader:
    """Tests for SalinityLoader."""

    def setup_method(self):
        import tempfile

        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    @pytest.mark.skipif(not _has_geopandas(), reason="geopandas not installed")
    def test_load_csv_creates_environmental_layer(self):
        from pypath.io.marine_data import SalinityLoader
        from pypath.spatial.ecospace_params import EcospaceGrid
        from pypath.spatial.environmental import EnvironmentalLayer

        grid = EcospaceGrid.from_regular_grid(bounds=(20, 55, 21, 56), nx=3, ny=3)
        csv_path = os.path.join(self.tmpdir, "salinity.csv")
        # Write CSV: lon, lat, salinity
        with open(csv_path, "w") as f:
            f.write("lon,lat,salinity\n")
            for i in range(grid.n_patches):
                lon, lat = grid.patch_centroids[i]
                f.write(f"{lon},{lat},{7.0 + i * 0.1}\n")

        layer = SalinityLoader.load_from_csv(csv_path, grid)
        assert isinstance(layer, EnvironmentalLayer)
        assert layer.name == "salinity"
        assert layer.values.shape == (grid.n_patches,)

    @pytest.mark.skipif(not _has_geopandas(), reason="geopandas not installed")
    def test_load_csv_nearest_neighbor_correctness(self):
        """KDTree picks the closest CSV point for each grid centroid."""
        from pypath.io.marine_data import SalinityLoader
        from pypath.spatial.ecospace_params import EcospaceGrid

        grid = EcospaceGrid.from_regular_grid(bounds=(20, 55, 21, 56), nx=2, ny=2)
        csv_path = os.path.join(self.tmpdir, "sal_sparse.csv")
        # Place CSV points at known locations with distinct salinity values
        with open(csv_path, "w") as f:
            f.write("lon,lat,salinity\n")
            f.write("20.25,55.25,5.0\n")  # SW corner
            f.write("20.75,55.25,6.0\n")  # SE corner
            f.write("20.25,55.75,7.0\n")  # NW corner
            f.write("20.75,55.75,8.0\n")  # NE corner

        layer = SalinityLoader.load_from_csv(csv_path, grid)
        # Each patch should pick its nearest CSV point
        assert len(layer.values) == grid.n_patches
        assert set(layer.values) == {5.0, 6.0, 7.0, 8.0}


class TestHabitatPreferenceBuilder:
    """Tests for HabitatPreferenceBuilder."""

    def test_apply_preset_pelagic_returns_uniform(self):
        from pypath.io.marine_data import HabitatPreferenceBuilder

        builder = HabitatPreferenceBuilder()
        prefs = builder.apply_preset(
            n_groups=3,
            habitat_types=["A5.2", "A5.3", "A6.1"],
            preset="pelagic",
        )
        assert prefs.shape == (3, 3)
        assert np.allclose(prefs, 1.0)

    def test_apply_preset_benthic_varies_by_habitat(self):
        from pypath.io.marine_data import HabitatPreferenceBuilder

        builder = HabitatPreferenceBuilder()
        prefs = builder.apply_preset(
            n_groups=2, habitat_types=["A5.2", "A5.3"], preset="benthic"
        )
        assert prefs.shape == (2, 2)
        assert np.all(prefs >= 0) and np.all(prefs <= 1)

    @pytest.mark.skipif(not _has_geopandas(), reason="geopandas not installed")
    def test_build_preference_matrix_correct_shape(self):
        from pypath.io.marine_data import HabitatPreferenceBuilder
        from pypath.spatial.ecospace_params import EcospaceGrid

        grid = EcospaceGrid.from_regular_grid(bounds=(20, 55, 21, 56), nx=3, ny=3)
        habitat_map = np.array(["A5.2"] * 5 + ["A5.3"] * 4)
        prefs_by_type = np.array([[0.8, 0.2], [0.3, 0.9]])  # 2 groups, 2 types

        builder = HabitatPreferenceBuilder()
        matrix = builder.build_preference_matrix(
            prefs_by_type, ["A5.2", "A5.3"], habitat_map, grid
        )
        assert matrix.shape == (2, grid.n_patches)
        # Patches with A5.2 should have group 0 preference = 0.8
        assert matrix[0, 0] == 0.8
        # Patches with A5.3 should have group 1 preference = 0.9
        assert matrix[1, 5] == 0.9


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.xfail(reason="EMODnet WFS API is flaky and may return 400 Client Error")
def test_fetch_euseamap_real_api():
    """Integration test: fetch real data from EMODnet WFS."""
    import shutil

    from pypath.io.marine_data import EMODnetHabitatsClient, MarineDataCache

    cache_dir = tempfile.mkdtemp()
    cache = MarineDataCache(cache_dir=cache_dir)
    client = EMODnetHabitatsClient(cache=cache)
    # Small area in the Baltic Sea
    gdf = client.fetch_euseamap(bbox=(20.5, 55.5, 21.0, 56.0))
    assert len(gdf) > 0
    assert "EUNIScomb" in gdf.columns
    shutil.rmtree(cache_dir, ignore_errors=True)
