"""Example models shipped with PyPath.

Three EwE-F models from EPath's test cases, each with its Ecopath inputs
(scenario, diet, detritus fate, growth) and its Ecosim settings
(vulnerabilities, group settings, fishing forcing). Each model's folder has a
README with its source and the changes made to it. The Curonian Lagoon model
is also a spatial model: its own Ecospace set-up on a grid of 1 km cells
with a habitat map per group (``example_ecospace``), and as an alternative
grid the 29 boxes of a SHYFEM box model (``example_ecospace_grid``).

Examples
--------
>>> from pypath.examples import list_example_models, load_example_model
>>> [m.name for m in list_example_models()]
['Central_Baltic', 'Curonian_Lagoon', 'Lithuanian_Coast']
>>> params = load_example_model("Central_Baltic")  # RpathParams, for rpath()
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from pypath.core.ecosim import RsimScenario
    from pypath.core.params import RpathParams
    from pypath.spatial import EcospaceGrid, EcospaceParams

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class ExampleModel:
    """An example model: its name, what it is and where it comes from.

    Attributes
    ----------
    name : str
        The name to load it by, also its folder in ``pypath/examples/data``.
    title : str
        A short title.
    description : str
        The food web, its groups and the changes made to the source model.
    source : str
        The publication or institution the model comes from.
    provenance : tuple of (str, str)
        Where the model's data and parameters come from, section by section
        (the food web, the Ecopath data, the changes made to the source, the
        Ecosim parameters, the Ecospace inputs, the files and the checks), as
        (heading, text) pairs. Drawn from the model folder's README files.
    """

    name: str
    title: str
    description: str
    source: str
    provenance: Tuple[Tuple[str, str], ...] = ()

    @property
    def path(self) -> Path:
        """The model's folder."""
        return DATA / self.name

    @property
    def ecopath_path(self) -> Path:
        """The EwE-F Ecopath inputs (folder with the ``filenames.nml``)."""
        return self.path / "ecopath"

    @property
    def ecosim_path(self) -> Path:
        """The EwE-F Ecosim inputs (folder with the ``filenames.nml``)."""
        return self.path / "ecosim"

    @property
    def ecospace_path(self) -> Optional[Path]:
        """The EwE-F Ecospace inputs (grid, depth, habitat maps), or None."""
        folder = self.path / "ecospace"
        return folder if any(folder.glob("*_grid.csv")) else None

    @property
    def grid_path(self) -> Optional[Path]:
        """The model's SHYFEM mesh (``.grd``) for Ecospace, or None."""
        meshes = sorted((self.path / "ecospace").glob("*.grd"))
        return meshes[0] if meshes else None


_CATALOG = (
    ExampleModel(
        name="Central_Baltic",
        title="Central Baltic Sea, 1974",
        description=(
            "Food web of the Baltic Proper, 22 groups, with sprat, herring and "
            "cod as multi-stanza sets. Modified for a stationary baseline: each "
            "set's biomass accumulation is added to its stages' P/B."
        ),
        source=(
            "Tomczak, M. T., Niiranen, S., Hjerne, O., & Blenckner, T. (2012). "
            "Ecosystem flow dynamics in the Baltic Proper: Using a multi-trophic "
            "dataset as a basis for food-web modelling. Ecological Modelling, "
            "230, 123-147. https://doi.org/10.1016/j.ecolmodel.2011.12.014 "
            "(modified)"
        ),
        provenance=(
            (
                "The food web",
                "The Baltic Proper (central Baltic Sea, 240,000 km²) in 1974. 22 "
                "groups in wet weight (t/km²), with three multi-stanza sets "
                "(sprat in 2 stages, herring in 2, cod in 4) and three trawl fleets "
                "(cod, herring and sprat trawls).",
            ),
            (
                "Ecopath data",
                "The EwE 6 model 'Central Baltic Sea' (EcoBase model 608) of "
                "Tomczak et al. (2012), compiled from the multi-trophic dataset "
                "described in that paper. Biomass, P/B, Q/B, diets, detritus fate, "
                "catches and the stanza sets' growth parameters (K, Wmat/Winf, "
                "recruitment power) are the published file's, except for the "
                "changes below.",
            ),
            (
                "Changes to the source",
                "Made for a stationary Ecosim baseline, so results differ from "
                "the published model. Each stanza set's biomass accumulation rate "
                "(BA/B: sprat 0.017, herring -0.009, cod 0.363) is set to 0 and "
                "added to the P/B of its stages; biomasses and Q/B stay the "
                "file's, and the accumulated production becomes other mortality "
                "(adult cod: EE 0.83 to 0.59, P/Q 0.26 to 0.37). The herring "
                "juvenile stage's truncated name is completed, and two diet "
                "columns that summed above 1 (Sprat 0 / Sprat 1 1.0004, "
                "Cod 0 / Cod 1 1.00005) are rescaled to 1.",
            ),
            (
                "Ecosim parameters",
                "The database stores no Ecosim scenario, so every group has EwE's "
                "default settings and every diet link a vulnerability of 2 (EwE's "
                "default). Fishing is held at the Ecopath fishing mortality for 50 "
                "years. Nutrient settings (base free proportion 0.9999, maximum "
                "relative P/B 1.5) and the foraging-time floor (0.1) are EwE-F's "
                "defaults. No time series, forcing shapes or Ecospace scenario.",
            ),
            (
                "Files",
                "EwE-F Ecopath and Ecosim inputs copied from EPath's test cases "
                "(ecopath-f and ecosim-f, Central_Baltic) at EPath commit 8029f8d "
                "(13 November 2026), written by EPath's EwE 6 importer plus the "
                "changes above.",
            ),
            (
                "Checks",
                "PyPath's balance matches Ecopath-F's solution (biomass and EE of "
                "every group). Every EE is at or below 1 and no respiration is "
                "negative. At constant fishing every group stays within 1.1 % of "
                "its start over 50 years (EwE-F).",
            ),
        ),
    ),
    ExampleModel(
        name="Curonian_Lagoon",
        title="Curonian Lagoon pelagic food web, 2005-2007",
        description=(
            "Pelagic food web of the Curonian Lagoon, 19 groups (17 consumers, "
            "phytoplankton and detritus) and one fleet."
        ),
        source=(
            "EwE 6 model 'curonian pelagic', Marine Research Institute, "
            "Klaipeda University (no peer-reviewed reference)"
        ),
        provenance=(
            (
                "The food web",
                "The pelagic food web of the Curonian Lagoon (south-eastern "
                "Baltic), 2005-2007. 19 groups (17 consumers, phytoplankton and "
                "detritus) and one fleet. Group names are the database's own "
                "(e.g. 'Fitoplankton', 'oligochets', 'larus').",
            ),
            (
                "Ecopath data",
                "The EwE 6 database 'curonian pelagic' of the Marine Research "
                "Institute, Klaipeda University. No peer-reviewed reference is "
                "attached to it. Biomass, P/B, Q/B, EE, diets, detritus fate and "
                "catches are the database's.",
            ),
            (
                "Changes to the source",
                "Meiobenthos has both B and EE in the database, one parameter too "
                "many: its B is left for Ecopath to estimate from the EE of 0.95 "
                "(0.536 instead of the entered 0.1685, with which its EE exceeds "
                "1). Seven consumers take part of their diet from outside the "
                "lagoon (the database's ImpVar: Demersal fish 0.345, the five bird "
                "groups 0.2 each, Predatory fish 0.306), carried as diet import. "
                "Groups are reordered consumers, producers, detritus.",
            ),
            (
                "Ecosim parameters",
                "The database holds no Ecosim scenario, time series or fitted "
                "vulnerabilities: EwE's default group settings (maximum relative "
                "P/B 2, feeding-time adjustment 0.5, Q/B max 1000, no switching), "
                "a vulnerability of 2 on every diet link, and fishing held at the "
                "Ecopath fishing mortality for 50 years. Only Demersal fish and "
                "Predatory fish are landed.",
            ),
            (
                "Ecospace inputs",
                "A grid of 94 x 51 cells of about 1 km (0.009° x 0.0158°), 1,576 "
                "of them sea: the lagoon (1,563) and the Klaipeda strait (13), "
                "from a 200 m water mask and the domain of a 29-box hydrodynamic "
                "model. Cell depth is the mean of a filled depth raster (0-5.3 m, "
                "the dredged strait 12 m). Each group's habitat map follows depth "
                "by a stated curve (chironomids and oligochaetes also sediment "
                "organic carbon): assumptions, not fitted. Chosen by PyPath, as "
                "the EwE-F files do not hold them: the 1 km cell side and the "
                "dispersal speeds (300 km a year, detritus 10). The case's "
                "advection field is not shipped. An alternative grid is a SHYFEM "
                "mesh (2,027 elements) whose element types are the 29 boxes of "
                "the box model.",
            ),
            (
                "Files",
                "EwE-F Ecopath, Ecosim and Ecospace inputs copied from EPath's "
                "test cases (Curonian_Lagoon) at EPath commit 5bdbeb9 (24 "
                "November 2026), written by EPath's EwE 6 importer from the "
                "database.",
            ),
            (
                "Checks",
                "PyPath's balance matches Ecopath-F's solution (biomass and EE of "
                "every group). The 50-year Ecosim baseline stays within 0.03 % of "
                "its start. On its own grid the spatial model settles at about "
                "0.6 of its start: under EwE 6's rule phytoplankton cannot sustain "
                "itself where its depth-based habitat capacity is below 0.5 "
                "(43 % of the cells); see the model's README.",
            ),
        ),
    ),
    ExampleModel(
        name="Lithuanian_Coast",
        title="Lithuanian sandy coast",
        description=(
            "Food web of the exposed sandy coast of Lithuania (0-20 m, Nida to "
            "Butinge), 44 groups, with round goby added as a three-stage "
            "multi-stanza set and immigration for 17 groups."
        ),
        source=(
            "Razinkovas-Baziukas, A., Morkune, R., Bacevicius, E., & "
            "Gasiunaite, Z. R. (2017). Trophic network model of exposed sandy "
            "coast: Linking continental and marine water ecosystems. Estuarine, "
            "Coastal and Shelf Science, 195, 110-123. "
            "https://doi.org/10.1016/j.ecss.2017.04.030; round goby from "
            "Skabeikis, A. (2019), doctoral dissertation, Klaipeda University"
        ),
        provenance=(
            (
                "The food web",
                "The exposed sandy coast of Lithuania (south-eastern Baltic, the "
                "0-20 m zone from Nida to Butinge). 44 groups in wet weight (g/m², "
                "= t/km²), with round goby as a three-stage multi-stanza set, "
                "immigration for 17 groups and one fleet, which lands 13 groups "
                "and discards wintering piscivorous birds and diving ducks as "
                "by-catch.",
            ),
            (
                "Ecopath data",
                "The EwE 6 model 'coast' (2017) of Razinkovas-Baziukas et al. "
                "(2017), with round goby added on the way to the model of "
                "Skabeikis (2019). It is a working version: it lacks the thesis's "
                "cod and shorthorn sculpin groups, and several biomasses differ "
                "from the thesis's (its Annex 2).",
            ),
            (
                "Changes to the source",
                "The round goby columns were incomplete, so these come from "
                "Skabeikis (2019): adult Q/B 2.44 (Annex 2); P/B 1 for juveniles "
                "and 0.55 for sub-adults and adults (Annex 2, replacing "
                "placeholders of 2.0); the three stages' diets (Annex 8); "
                "immigration of three-spined stickleback 0.093 and juvenile smelt "
                "4.32 (Annex 2). Detritus import 204 to 210 is not from the "
                "sources: the smallest round value that keeps the detritus EE "
                "below 1 once round goby eats benthos. Long group names are "
                "shortened for EwE-F. Stickleback and juvenile smelt have a "
                "negative EE, as their immigration exceeds what the food web "
                "takes.",
            ),
            (
                "Ecosim parameters",
                "The file's scenario 'New Ecosim scenario', with EwE's default "
                "group settings. It stores no vulnerabilities, so every diet link "
                "has 2 (EwE's default). Fishing is held at the Ecopath fishing "
                "mortality for 50 years. Nutrient settings (base free proportion "
                "0.9999, maximum relative P/B 1.5) and the foraging-time floor "
                "(0.1) are EwE-F's defaults. No time series, applied forcing "
                "shapes or Ecospace scenario.",
            ),
            (
                "Files",
                "EwE-F Ecopath and Ecosim inputs copied from EPath's test cases "
                "(Lithuanian_Coast) at EPath commit 8029f8d (13 November 2026), "
                "written by EPath's EwE 6 importer plus the changes above, "
                "reviewed on 12 November 2026.",
            ),
            (
                "Checks",
                "PyPath's balance matches Ecopath-F's solution (biomass and EE of "
                "every group). Every EE is at or below 1 and no respiration is "
                "negative. At constant "
                "fishing every group ends within 0.1 % of its start over 30 years "
                "(EwE-F).",
            ),
        ),
    ),
)


def list_example_models() -> List[ExampleModel]:
    """The example models shipped with PyPath, in name order."""
    return list(_CATALOG)


def example_model(name: str) -> ExampleModel:
    """The example model of that name (case does not matter).

    Raises
    ------
    ValueError
        If there is no example of that name; the message lists the names.
    """
    wanted = str(name).strip().lower()
    for model in _CATALOG:
        if model.name.lower() == wanted:
            return model
    names = ", ".join(m.name for m in _CATALOG)
    raise ValueError(f"No example model {name!r}; the examples are: {names}")


def load_example_model(name: str) -> "RpathParams":
    """An example model's Ecopath parameters, ready for ``rpath``.

    Parameters
    ----------
    name : str
        An example's name (see :func:`list_example_models`).

    Returns
    -------
    RpathParams
        Read with :func:`pypath.io.ewef.read_ewef`.
    """
    from pypath.io.ewef import read_ewef

    return read_ewef(example_model(name).ecopath_path)


def example_ecosim_scenario(
    name: str,
    years: Optional[range] = None,
    fast_group_rule: Optional[str] = None,
) -> "RsimScenario":
    """An Ecosim scenario with the example's own Ecosim settings.

    Parameters
    ----------
    name : str
        An example's name (see :func:`list_example_models`).
    years : range, optional
        Simulation years; the default is the model's EwE-F run length.
    fast_group_rule : {'ewe', 'rpath'}, optional
        Passed to :func:`pypath.core.ecosim.rsim_scenario`. Default: by the
        model's origin (``compat``): ``'ewe'`` for EwE imports, ``'rpath'``
        otherwise, so ``'ewe'`` for these EwE-F models.

    Returns
    -------
    RsimScenario
        From :func:`pypath.io.ewef.ecosim_scenario_from_ewef`: the balanced
        model with the example's vulnerabilities, group settings and fishing.
    """
    from pypath.io.ewef import ecosim_scenario_from_ewef

    model = example_model(name)
    return ecosim_scenario_from_ewef(
        model.ecopath_path,
        model.ecosim_path,
        years=years,
        fast_group_rule=fast_group_rule,
    )


def example_ecospace(
    name: str, geometry: bool = False, cell_placement: str = "ground"
) -> "EcospaceParams":
    """An example's own Ecospace set-up, ready for a spatial run.

    The grid's water cells as patches, each group's habitat capacity from
    its habitat map, and a dispersal rate per group, with a row for every
    group of the model (fleets included). Use it with
    :func:`example_ecosim_scenario`:

    >>> scenario = example_ecosim_scenario("Curonian_Lagoon")
    >>> ecospace = example_ecospace("Curonian_Lagoon")
    >>> out = rsim_run_spatial(scenario, ecospace=ecospace)  # doctest: +SKIP

    It is PyPath's Ecospace on the case's grid and maps
    (:func:`pypath.io.ewef.read_ewef_ecospace` says what is read and what
    is chosen), not EwE-F's own movement.

    Parameters
    ----------
    name : str
        An example's name (see :func:`list_example_models`).
    geometry : bool
        Keep the cells as polygons, for maps (needs geopandas and shapely).
    cell_placement : {"ground", "ewe"}
        Where the cells are put; the run is the same either way.

    Returns
    -------
    EcospaceParams

    Raises
    ------
    ValueError
        If the example has no Ecospace set-up; the message names those
        that have one.
    """
    from pypath.io.ewef import read_ewef, read_ewef_ecospace

    model = example_model(name)
    if model.ecospace_path is None:
        with_one = ", ".join(m.name for m in _CATALOG if m.ecospace_path is not None)
        raise ValueError(
            f"The example {model.name} has no Ecospace set-up; the examples "
            f"with one are: {with_one}"
        )
    params = read_ewef(model.ecopath_path)
    ecospace = read_ewef_ecospace(
        model.ecospace_path,
        params,
        ecosim_path=model.ecosim_path,
        cell_placement=cell_placement,
        geometry=geometry,
    )
    return ecospace.with_group_rows(len(params.model))


def example_ecospace_grid(
    name: str, patches: str = "type", geometry: bool = False
) -> "EcospaceGrid":
    """An example's alternative grid for Ecospace, from its SHYFEM mesh.

    The boxes of a hydrodynamic box model, not the grid of the example's
    own Ecospace set-up (:func:`example_ecospace`). Only the grid: habitat
    maps and dispersal rates are yours to set (``EcospaceParams``). The element types of the mesh are the boxes of
    the hydrodynamic box model, so the model's box output
    (``pypath.io.shyfem.read_box_series``) fits the grid as it is.

    Parameters
    ----------
    name : str
        An example's name (see :func:`list_example_models`).
    patches : {'type', 'element'}
        One patch per element type (the boxes; default) or per element.
    geometry : bool
        Also make the patches' polygons (needs geopandas and shapely).

    Returns
    -------
    EcospaceGrid
        From :meth:`pypath.spatial.EcospaceGrid.from_shyfem_grd`.

    Raises
    ------
    ValueError
        If the example has no grid; the message names those that have one.
    """
    from pypath.spatial import EcospaceGrid

    model = example_model(name)
    if model.grid_path is None:
        with_grid = ", ".join(m.name for m in _CATALOG if m.grid_path is not None)
        raise ValueError(
            f"The example {model.name} has no spatial grid; the examples with "
            f"one are: {with_grid}"
        )
    return EcospaceGrid.from_shyfem_grd(
        model.grid_path, patches=patches, geometry=geometry
    )
