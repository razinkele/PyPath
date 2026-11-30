"""The Info button beside the Home page's model picker."""

import pytest
from pypath.examples import list_example_models

from pypath_shiny.pages.home import example_info_modal, home_ui

NAMES = [m.name for m in list_example_models()]


def test_info_comes_before_open_in_the_picker():
    html = str(home_ui())
    picker = html[html.index("hero-example-picker") :]
    assert picker.index('id="btn_example_info"') < picker.index(
        'id="btn_load_example_model"'
    )


@pytest.mark.parametrize("name", NAMES)
def test_the_dialog_describes_the_model_and_its_provenance(name):
    model = next(m for m in list_example_models() if m.name == name)
    html = str(example_info_modal(name))
    assert model.title in html
    assert "Data and parameter provenance" in html
    for heading in ("The food web", "Ecopath data", "Changes to the source"):
        assert heading in html
    for heading, _ in model.provenance:
        assert heading in html
    assert 'id="btn_example_info_open"' in html


def test_dois_in_the_source_are_links():
    html = str(example_info_modal("Central_Baltic"))
    assert 'href="https://doi.org/10.1016/j.ecolmodel.2011.12.014"' in html


def test_only_the_curonian_lagoon_has_ecospace_inputs():
    for model in list_example_models():
        headings = [h for h, _ in model.provenance]
        assert ("Ecospace inputs" in headings) == (model.name == "Curonian_Lagoon")
