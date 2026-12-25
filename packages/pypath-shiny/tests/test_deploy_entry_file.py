"""The server's entry file: what a visitor sees when the app cannot start.

The deploy workflow writes ``app.py`` into the server's app folder; Shiny
Server imports it. When importing the app failed, that file made a page
holding the whole traceback, for every visitor: file paths on the server,
library versions and source lines. The traceback belongs to the server's
log, where the file also writes it. (The page was added to diagnose a
startup crash; since then the deploy imports the app with the server's
interpreter before it touches the live folder, and fails with the
traceback in its own log.)

The entry file is tested as the workflow holds it: taken out of
``deploy.yml`` and run in a server folder made for the test.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github" / "workflows" / "deploy.yml"
MARK = "APPENTRY"

DETAIL = "only the log may hold this: /srv/private/settings line 4711"

RUN_ENTRY = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("app", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
app = module.app
page = app.ui["html"] if hasattr(app, "ui") else None
print(json.dumps({"app": type(app).__name__, "page": page, "repr": repr(app)}))
"""


def entry_source() -> str:
    """The ``app.py`` the deploy writes on the server, as Python source."""
    if not WORKFLOW.is_file():
        pytest.skip("not a checkout of the repository")
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    (start,) = [i for i, ln in enumerate(lines) if ln.rstrip().endswith(f"<< '{MARK}'")]
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == MARK)
    return textwrap.dedent("\n".join(lines[start + 1 : end])) + "\n"


def serve(tmp_path, app_module: str):
    """Import the entry file in a server folder whose app is ``app_module``."""
    (tmp_path / "app.py").write_text(entry_source(), encoding="utf-8")
    package = tmp_path / "packages" / "pypath-shiny" / "src" / "pypath_shiny"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "app.py").write_text(app_module, encoding="utf-8")
    (tmp_path / "packages" / "pypath" / "src").mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    done = subprocess.run(
        [sys.executable, "-c", RUN_ENTRY, str(tmp_path / "app.py")],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1]), done.stderr


@pytest.fixture
def failed_start(tmp_path):
    """The entry file where importing the app raises."""
    return serve(tmp_path, f"raise RuntimeError({DETAIL!r})\n") + (tmp_path,)


def test_the_entry_file_is_python(tmp_path):
    compile(entry_source(), "app.py", "exec")


def test_the_entry_file_serves_the_app_from_the_two_source_folders(tmp_path):
    served, _ = serve(tmp_path, "app = 'the app of the folder'\n")
    assert served["repr"] == "'the app of the folder'"


def test_a_failed_start_still_gives_a_page(failed_start):
    served, _, _ = failed_start
    assert served["app"] == "App"
    assert "PyPath failed to start" in served["page"]


def test_the_page_of_a_failed_start_shows_no_traceback(failed_start):
    served, _, folder = failed_start
    page = served["page"]
    assert "Traceback" not in page
    assert "RuntimeError" not in page
    assert DETAIL not in page and "4711" not in page
    assert str(folder) not in page, "a path on the server is in the page"
    assert "<pre" not in page


def test_the_page_says_where_the_error_is(failed_start):
    served, _, _ = failed_start
    assert "server's log" in served["page"].replace("&#x27;", "'")


def test_the_traceback_of_a_failed_start_is_in_the_log(failed_start):
    _, log, folder = failed_start
    assert "Traceback (most recent call last)" in log
    assert f"RuntimeError: {DETAIL}" in log
    assert str(folder / "packages" / "pypath-shiny" / "src") in log
