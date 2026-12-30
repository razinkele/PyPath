"""The browser smoke test must be able to fail, and must click what exists.

The workflow once ran the script with ``|| true`` under ``continue-on-error``
and wrote the exit code down after that, so the step reported success while
the script printed ``SMOKE_FAIL`` for weeks: the page it opens had been
renamed, and nothing said so.

The first mend failed the other way. It ended the step with ``exit``, and the
workflow runs its steps in a login shell: there ``exit`` first runs the
account's ``.bash_logout``, and under ``-e`` a command that fails in that file
ends the shell with its own code. The distribution's file has one
(``clear_console``, which fails where there is no console), so the step failed
while the script passed.
"""

import ast
import shutil
import subprocess
import sys
import textwrap
from html.parser import HTMLParser
from pathlib import Path

import pytest
from shiny import ui

from pypath_shiny import app as app_module

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github" / "workflows" / "ci-shiny-smoke.yml"
SCRIPT = ROOT / "scripts" / "run_headless_smoke.py"
STEP = "Run Shiny smoke script"

pytestmark = pytest.mark.skipif(
    not (WORKFLOW.exists() and SCRIPT.exists()), reason="not run from the repository"
)


def _indent(line):
    return len(line) - len(line.lstrip())


def _nested(lines, start):
    """The lines that belong to ``lines[start]`` by indentation."""
    out = []
    for line in lines[start + 1 :]:
        if line.strip() and _indent(line) <= _indent(lines[start]):
            break
        out.append(line)
    return out


def _step(name):
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    return _nested(lines, lines.index(f"      - name: {name}"))


def _run_script(step):
    start = next(i for i, line in enumerate(step) if line.strip() == "run: |")
    return textwrap.dedent("\n".join(_nested(step, start))) + "\n"


def _shell_command(script_file):
    """The shell line the job gives its steps, with the script for ``{0}``."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    defaults = _nested(lines, lines.index("    defaults:"))
    (shell,) = [line.split(":", 1)[1] for line in defaults if "shell:" in line]
    return [str(script_file) if word == "{0}" else word for word in shell.split()]


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="needs bash as a Linux runner has it",
)
@pytest.mark.parametrize("script_exit", [0, 2])
def test_the_smoke_step_fails_when_the_script_fails(tmp_path, script_exit):
    """Run as the workflow runs it; the artifact says how the script ended."""
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.write_text(f"#!/bin/sh\nexit {script_exit}\n", encoding="utf-8")
    python.chmod(0o755)
    # Stands for the distribution's file, whose clear_console fails there.
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bash_logout").write_text("false\n", encoding="utf-8")
    step = _step(STEP)
    script_file = tmp_path / "step.sh"
    script_file.write_text(_run_script(step), encoding="utf-8")

    assert not any("continue-on-error" in line for line in step)
    done = subprocess.run(
        _shell_command(script_file),
        cwd=tmp_path,
        env={"PATH": f"{python.parent}:/usr/bin:/bin", "HOME": str(home)},
        capture_output=True,
        text=True,
    )
    assert (done.returncode == 0) == (script_exit == 0), (
        done.returncode,
        done.stderr,
    )
    recorded = (tmp_path / "smoke_exit_code.txt").read_text(encoding="utf-8")
    assert recorded.strip() == str(script_exit)


def _constants():
    """The script's module-level names (it runs on import, so it is only read)."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    return {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


# Elements that have no end tag, so nothing can be inside one.
_VOID = frozenset(
    "area base br col embed hr img input link meta source track wbr".split()
)


class _Elements(HTMLParser):
    """Every element of a page, with the ids of the elements it sits in."""

    def __init__(self):
        super().__init__()
        self._open = []  # (tag, id) of the elements not yet closed
        self.found = []  # (tag, attributes, ids of the elements around it)

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        around = {ident for _, ident in self._open if ident}
        self.found.append((tag, attributes, around))
        if tag not in _VOID:
            self._open.append((tag, attributes.get("id")))

    def handle_endtag(self, tag):
        for at in range(len(self._open) - 1, -1, -1):
            if self._open[at][0] == tag:
                del self._open[at:]
                return


def _found_by_the_script(html, navset, page, button):
    """What the script's two selectors find in ``html``: links and buttons.

    The script clicks ``#NAV_ID a[data-value='NAV_VALUE']`` and then
    ``#INFO_BUTTON``. Looking for the three pieces of text anywhere in the
    page is not that: Shiny writes a page's ``data-value`` on its pane as
    well as on its menu link, and the menu's ``data-tabsetid`` ends in the
    same text as its ``id``.
    """
    reader = _Elements()
    reader.feed(html)
    reader.close()
    links = [
        attributes
        for tag, attributes, around in reader.found
        if tag == "a" and attributes.get("data-value") == page and navset in around
    ]
    buttons = [
        attributes
        for _tag, attributes, _around in reader.found
        if attributes.get("id") == button
    ]
    return links, buttons


def test_the_smoke_script_clicks_what_the_page_has():
    """Renaming a page or a button must fail here, not weeks later in CI."""
    names = _constants()
    navset, page, button = (
        names.get("NAV_ID"),
        names.get("NAV_VALUE"),
        names.get("INFO_BUTTON"),
    )
    assert navset and page and button, "the script names what it clicks"

    html = str(ui.TagList(app_module.app_ui).tagify())
    links, buttons = _found_by_the_script(html, navset, page, button)
    assert len(links) == 1, f"#{navset} a[data-value='{page}']"
    assert len(buttons) == 1, f"#{button}"


_MENU_LINK = '<li><a class="nav-link" data-value="Page" href="#tab-4">Page</a></li>'
_PANE = '<div class="tab-pane" data-value="Page" id="tab-4">{}</div>'
_BUTTON = '<button id="info" type="button">i</button>'


@pytest.mark.parametrize(
    "html, links, buttons",
    [
        pytest.param(
            f'<ul id="menu" data-tabsetid="menu">{_MENU_LINK}</ul>'
            + _PANE.format(_BUTTON),
            1,
            1,
            id="as Shiny writes it",
        ),
        pytest.param(
            '<ul id="menu" data-tabsetid="menu"><li><a href="#tab-4">Page</a></li></ul>'
            + _PANE.format(_BUTTON),
            0,
            1,
            id="only the pane has the page's data-value",
        ),
        pytest.param(
            f'<ul data-tabsetid="menu">{_MENU_LINK}</ul>' + _PANE.format(_BUTTON),
            0,
            1,
            id="the menu has no id, only a data-tabsetid",
        ),
        pytest.param(
            f'<ul id="menu"></ul><ul id="other">{_MENU_LINK}</ul>'
            + _PANE.format(_BUTTON),
            0,
            1,
            id="the link is in another menu",
        ),
        pytest.param(
            '<ul id="menu"><li data-value="Page">Page</li></ul>'
            + _PANE.format(_BUTTON),
            0,
            1,
            id="the menu's item is not a link",
        ),
        pytest.param(
            '<ul><li><input id="menu"><a data-value="Page" href="#tab-4">Page</a>'
            "</li></ul>" + _PANE.format(_BUTTON),
            0,
            1,
            id="the id is on an element that holds nothing",
        ),
        pytest.param(
            f'<ul id="menu">{_MENU_LINK}</ul>'
            + _PANE.format('<button data-opens-id="info" type="button">i</button>'),
            1,
            0,
            id="the button's id is only the end of another attribute",
        ),
    ],
)
def test_what_the_scripts_selectors_find(html, links, buttons):
    """The reading of the page that the test above rests on."""
    found_links, found_buttons = _found_by_the_script(html, "menu", "Page", "info")
    assert (len(found_links), len(found_buttons)) == (links, buttons)


def test_the_workflow_installs_the_food_web_network():
    """Without pyvis the Results page's network tests are skipped, not run."""
    install = "\n".join(_step("Install dependencies"))
    assert "'packages/pypath-shiny[network]'" in install
