"""Release-discipline checks for version consistency across package metadata and docs."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Package folder -> the folder of its conda recipe
_RECIPE_OF_PACKAGE = {"pypath": "pypath-ewe", "pypath-shiny": "pypath-shiny"}

# The first setuptools that the Python packaging guide lists for a licence
# given as a string (https://packaging.python.org, "Writing your pyproject.toml")
_FIRST_SETUPTOOLS_WITH_LICENCE_STRING = (77, 0, 3)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _project_version(pyproject_path: Path) -> str:
    text = _read_text(pyproject_path)
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project and stripped.startswith("version"):
            return stripped.split("=", 1)[1].strip().strip('"')
    raise AssertionError(f"Could not find [project].version in {pyproject_path}")


def _dunder_version(init_path: Path) -> str:
    text = _read_text(init_path)
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise AssertionError(f"Could not find __version__ in {init_path}")
    return match.group(1)


def _shiny_requires_core_min_version(shiny_pyproject_path: Path) -> str:
    text = _read_text(shiny_pyproject_path)
    match = re.search(r"pypath-ewe\[[^\]]+\]>=([0-9]+\.[0-9]+\.[0-9]+)", text)
    if not match:
        raise AssertionError(
            "Could not find pypath-ewe minimum version in pypath-shiny dependencies"
        )
    return match.group(1)


def _pyproject(package: str) -> dict:
    path = REPO_ROOT / "packages" / package / "pyproject.toml"
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _build_setuptools_floor(package: str) -> str:
    """The ``>=`` floor of setuptools in a package's ``[build-system].requires``."""
    requires = _pyproject(package)["build-system"]["requires"]
    matches = [re.fullmatch(r"setuptools\s*>=\s*([0-9.]+)", item) for item in requires]
    floors = [match.group(1) for match in matches if match]
    if len(floors) != 1:
        raise AssertionError(
            f"Expected one 'setuptools>=...' build requirement in {package}: {requires}"
        )
    return floors[0]


def _recipe_host_setuptools_floor(recipe: str) -> str:
    """The ``>=`` floor of setuptools in the host section of a conda recipe."""
    text = _read_text(REPO_ROOT / "conda-recipes" / recipe / "meta.yaml")
    host = re.search(r"^  host:\n(.*?)^  run:", text, re.M | re.S)
    match = host and re.search(
        r"^    - setuptools\s*>=\s*([0-9.]+)\s*$", host.group(1), re.M
    )
    if not match:
        raise AssertionError(f"No 'setuptools >=...' host requirement in {recipe}")
    return match.group(1)


def test_package_versions_match_dunder_versions():
    core_pyproject = REPO_ROOT / "packages" / "pypath" / "pyproject.toml"
    core_init = REPO_ROOT / "packages" / "pypath" / "src" / "pypath" / "__init__.py"
    shiny_pyproject = REPO_ROOT / "packages" / "pypath-shiny" / "pyproject.toml"
    shiny_init = (
        REPO_ROOT / "packages" / "pypath-shiny" / "src" / "pypath_shiny" / "__init__.py"
    )

    assert _project_version(core_pyproject) == _dunder_version(core_init)
    assert _project_version(shiny_pyproject) == _dunder_version(shiny_init)


def test_shiny_core_dependency_floor_matches_core_version():
    core_version = _project_version(
        REPO_ROOT / "packages" / "pypath" / "pyproject.toml"
    )
    shiny_floor = _shiny_requires_core_min_version(
        REPO_ROOT / "packages" / "pypath-shiny" / "pyproject.toml"
    )

    assert shiny_floor == core_version


def test_readme_core_version_matches_core_package_version():
    core_version = _project_version(
        REPO_ROOT / "packages" / "pypath" / "pyproject.toml"
    )
    readme = _read_text(REPO_ROOT / "README.md")

    assert f"badge/version-{core_version}-blue" in readme
    assert f"### Current Version: {core_version}" in readme


def test_claude_version_table_matches_package_versions():
    core_version = _project_version(
        REPO_ROOT / "packages" / "pypath" / "pyproject.toml"
    )
    shiny_version = _project_version(
        REPO_ROOT / "packages" / "pypath-shiny" / "pyproject.toml"
    )
    claude = _read_text(REPO_ROOT / "CLAUDE.md")

    expected_row = f"| **Version** | {core_version} | {shiny_version} |"
    assert expected_row in claude


def _job_condition(workflow: str, job: str) -> str:
    """The ``if:`` expression of a job in a GitHub workflow, whitespace folded."""
    match = re.search(rf"^  {job}:\n(.*?)^    runs-on:", workflow, re.M | re.S)
    if not match or "    if:" not in match.group(1):
        raise AssertionError(f"No if: condition found for job {job}")
    return " ".join(match.group(1).split("    if:", 1)[1].split())


def test_release_jobs_require_the_package_job_to_succeed():
    """A package job sets ``released`` before it builds, publishes and tags, so
    a later failure (a rejected PyPI upload, say) still leaves it 'true'. The
    GitHub release and the CI/deploy dispatch must also need the job to have
    succeeded, or they release a commit that was never bumped or tagged."""
    workflow = _read_text(REPO_ROOT / ".github" / "workflows" / "release.yml")
    github_release = _job_condition(workflow, "create-github-release")
    assert "needs.release-core.result == 'success'" in github_release
    post_release = _job_condition(workflow, "post-release")
    assert "needs.release-core.result == 'success'" in post_release
    assert "needs.release-shiny.result == 'success'" in post_release


def test_licence_is_a_string_and_no_classifier_repeats_it():
    """setuptools reads ``license`` as an SPDX expression, a plain string. The
    table form (``{text = "MIT"}``) and the ``License ::`` classifiers are
    deprecated: a build warns that it "will no longer be supported" after
    2027-02-18. With the string, the licence classifier has to go as well:
    setuptools refuses a build that has both."""
    for package in _RECIPE_OF_PACKAGE:
        project = _pyproject(package)["project"]
        assert project["license"] == "MIT", package
        licence_classifiers = [
            item for item in project["classifiers"] if item.startswith("License ::")
        ]
        assert licence_classifiers == [], package


def test_recipes_build_with_the_setuptools_the_packages_ask_for():
    """The conda recipes build with ``--no-build-isolation``: pip takes the
    setuptools of the recipe's host environment and installs nothing from
    ``[build-system].requires``; it would check that list only with
    ``--check-build-dependencies``, which the recipes do not pass. So each
    recipe carries the same floor as its package, and the floor is a
    setuptools that reads a licence string."""
    for package, recipe in _RECIPE_OF_PACKAGE.items():
        floor = _build_setuptools_floor(package)
        assert _recipe_host_setuptools_floor(recipe) == floor, recipe
        as_numbers = tuple(int(part) for part in floor.split("."))
        assert as_numbers >= _FIRST_SETUPTOOLS_WITH_LICENCE_STRING, package
