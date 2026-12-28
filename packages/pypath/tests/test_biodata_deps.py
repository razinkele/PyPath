"""Tests for biodiversity database optional dependencies and biodata public API.

Converted from the root verify_biodata_deps.py script.
Uses pytest.importorskip() for optional dependency handling.
"""

import logging
from importlib import metadata

import pytest

logger = logging.getLogger(__name__)


class TestBiodataDependencies:
    """Verify that optional biodiversity dependencies can be imported.

    The version is read from the installed package's metadata: not every
    library sets ``__version__`` (pyworms does not).
    """

    @pytest.mark.parametrize("library", ["pyworms", "pyobis", "requests"])
    def test_the_library_imports_and_has_a_version(self, library):
        pytest.importorskip(library)
        version = metadata.version(library)
        logger.debug("%s version: %s", library, version)
        assert version


REQUIRED_BIODATA_ATTRS = [
    "batch_get_species_info",
    "get_species_info",
]


class TestBiodataModule:
    """Verify that the biodata module exposes the expected public interface."""

    @pytest.mark.parametrize("attr_name", REQUIRED_BIODATA_ATTRS)
    def test_biodata_attribute_exists(self, attr_name):
        from pypath.io import biodata

        assert hasattr(biodata, attr_name), f"Missing biodata attribute: {attr_name}"
