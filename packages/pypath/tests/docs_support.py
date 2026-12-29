"""The Python in the documentation: finding it, checking it, running it.

Used by ``test_docs_code.py``. A page's blocks are run in order, as a reader
would run them, or checked against the library without being run: that every
import from pypath exists and that every call of an imported name fits its
signature.

A block that cannot be run on a reader's behalf (it needs their own database,
or the network) says so in the page, in a comment on the line above its fence
that the built site does not show::

    <!-- not run: needs an EwE database of your own -->
"""

from __future__ import annotations

import ast
import atexit
import importlib
import inspect
import json
import os
import re
import shutil
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Optional

_FENCE = re.compile(r"^( *)```python[ \t]*\n(.*?)^\1```[ \t]*$", re.S | re.M)
#: any opening fence that names Python, however it is spelled
_PYTHON_FENCE = re.compile(
    r"^ *(?:`{3,}|~{3,})[ \t]*\{?[ .]*(?:python|py)\b", re.M | re.I
)


@dataclass(frozen=True)
class Block:
    """One block of Python: where it is, and why it is not run, if it is not."""

    number: int
    line: int
    code: str
    not_run: Optional[str] = None


def _why_not_run(before: str) -> Optional[str]:
    """The reason in a ``<!-- not run: ... -->`` comment that ends ``before``."""
    before = before.rstrip()
    start = before.rfind("<!--")
    if start == -1 or not before.endswith("-->"):
        return None
    comment = before[start + 4 : -3].strip()
    if not comment.lower().startswith("not run"):
        return None
    return comment[len("not run") :].lstrip(" :").strip()


def markdown_blocks(text: str) -> list[Block]:
    """The page's python blocks, dedented (some sit inside an admonition)."""
    blocks = []
    for number, match in enumerate(_FENCE.finditer(text), 1):
        indent = match.group(1)
        code = "\n".join(
            line[len(indent) :] if line.startswith(indent) else line
            for line in match.group(2).splitlines()
        )
        blocks.append(
            Block(
                number=number,
                line=text.count("\n", 0, match.start()) + 1,
                code=code,
                not_run=_why_not_run(text[: match.start()]),
            )
        )
    return blocks


def python_fences(text: str) -> int:
    """How many fences of a Markdown text name Python, in any spelling."""
    return len(_PYTHON_FENCE.findall(text))


def notebook_blocks(text: str) -> list[Block]:
    """A notebook's code cells. IPython's own lines (``%``, ``!``) are left out.

    A cell whose first line is the comment ``# not run: reason`` is not run.
    """
    blocks = []
    cells = [c for c in json.loads(text)["cells"] if c["cell_type"] == "code"]
    for number, cell in enumerate(cells, 1):
        source = cell["source"]
        source = source if isinstance(source, str) else "".join(source)
        lines = source.splitlines()
        code = "\n".join(
            "" if line.lstrip().startswith(("%", "!")) else line for line in lines
        )
        first = lines[0].strip() if lines else ""
        not_run = None
        if first.startswith("#") and first[1:].strip().lower().startswith("not run"):
            not_run = first[1:].strip()[len("not run") :].lstrip(" :").strip()
        blocks.append(Block(number=number, line=0, code=code, not_run=not_run))
    return blocks


def blocks_of(path: Path) -> list[Block]:
    text = path.read_text(encoding="utf-8")
    return notebook_blocks(text) if path.suffix == ".ipynb" else markdown_blocks(text)


# --- checking without running ---------------------------------------------

_MISSING = object()


def _resolve(node: ast.AST, known: dict):
    """The object a name or a dotted name stands for, if pypath gave it.

    Returns ``(object, dotted name)``; the object is ``_MISSING`` when a
    module has no such attribute, and the result is None when the name did
    not come from a pypath import.
    """
    if isinstance(node, ast.Name):
        return (known[node.id], node.id) if node.id in known else None
    if isinstance(node, ast.Attribute):
        owner = _resolve(node.value, known)
        if owner is None or owner[0] is _MISSING:
            return None
        obj, name = owner
        try:
            return getattr(obj, node.attr), f"{name}.{node.attr}"
        except AttributeError:
            if isinstance(obj, ModuleType):
                return _MISSING, f"{name}.{node.attr}"
            return None  # an attribute an instance may still have
    return None


def _bind_imports(statement: ast.stmt, known: dict) -> list[str]:
    wrong = []
    for node in ast.walk(statement):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] != "pypath":
                    continue
                try:
                    module = importlib.import_module(alias.name)
                except ImportError as error:
                    wrong.append(f"import {alias.name}: {error}")
                    continue
                if alias.asname:
                    known[alias.asname] = module
                else:
                    known["pypath"] = importlib.import_module("pypath")
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module or node.module.split(".")[0] != "pypath":
                continue
            try:
                module = importlib.import_module(node.module)
            except ImportError as error:
                wrong.append(f"from {node.module} import ...: {error}")
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                try:
                    obj = getattr(module, alias.name)
                except AttributeError:
                    try:
                        obj = importlib.import_module(f"{node.module}.{alias.name}")
                    except ImportError:
                        wrong.append(f"{node.module} has no {alias.name!r} to import")
                        continue
                known[alias.asname or alias.name] = obj
    return wrong


def _misfit(obj, call: ast.Call) -> Optional[str]:
    """Why the call cannot be made of ``obj``, judged by its signature alone."""
    only_dots = (
        len(call.args) == 1
        and not call.keywords
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value is Ellipsis
    )
    if only_dots:  # func(...) in a text: the arguments are left out on purpose
        return None
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    unpacked = any(isinstance(a, ast.Starred) for a in call.args) or any(
        k.arg is None for k in call.keywords
    )
    args = [None for a in call.args if not isinstance(a, ast.Starred)]
    kwargs = {k.arg: None for k in call.keywords if k.arg is not None}
    parameters = signature.parameters
    if not any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        unknown = [
            name
            for name in kwargs
            if name not in parameters
            or parameters[name].kind is inspect.Parameter.POSITIONAL_ONLY
        ]
        if unknown:  # said before a missing argument, which is often its cause
            return "takes no argument named " + ", ".join(map(repr, unknown))
    try:
        (signature.bind_partial if unpacked else signature.bind)(*args, **kwargs)
    except TypeError as error:
        return str(error)
    return None


def _check_uses(statement: ast.stmt, known: dict) -> list[str]:
    wrong = []
    for node in ast.walk(statement):
        if isinstance(node, ast.Attribute):
            found = _resolve(node, known)
            if found is not None and found[0] is _MISSING:
                wrong.append(f"{found[1]} does not exist")
        if isinstance(node, ast.Call):
            found = _resolve(node.func, known)
            if found is None or found[0] is _MISSING or not callable(found[0]):
                continue
            misfit = _misfit(found[0], node)
            if misfit:
                wrong.append(f"{found[1]}(...) on line {node.lineno}: {misfit}")
    return wrong


def _forget_rebound(statement: ast.stmt, known: dict) -> None:
    """A name the page assigns to no longer stands for what pypath gave."""
    for node in ast.walk(statement):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            known.pop(node.id, None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            known.pop(node.name, None)


def problems(blocks: list[Block]) -> list[str]:
    """What cannot be right in these blocks, found without running them.

    Every block must be Python; every import from pypath must exist; every
    call of a name imported from pypath (in this block or an earlier one) must
    fit the signature: no unknown keyword, no argument too many or missing.
    """
    known: dict = {}
    found: list[str] = []
    for block in blocks:
        where = f"block {block.number}" + (
            f" (line {block.line})" if block.line else ""
        )
        try:
            tree = ast.parse(block.code)
        except SyntaxError as error:
            found.append(f"{where}: not Python: {error.msg} on its line {error.lineno}")
            continue
        seen = set()
        for statement in tree.body:
            wrong = _bind_imports(statement, known) + _check_uses(statement, known)
            _forget_rebound(statement, known)
            for message in wrong:
                if message not in seen:
                    seen.add(message)
                    found.append(f"{where}: {message}")
    return found


# --- the functions a page names in its prose ---------------------------------

_ANY_FENCE = re.compile(r"^( *)(`{3,}|~{3,})[^\n]*\n.*?^\1\2[ \t]*$", re.S | re.M)
_CALLED = re.compile(r"(?<![\w.])((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*)\(")


def named_functions(text: str) -> list[str]:
    """The names a page's prose writes as calls, in its code spans.

    ``rsim_run()`` or ``NutrientUptake.calculate_uptake()`` between backticks,
    outside the fenced blocks: a reader takes each for a function the library
    has.
    """
    prose = _ANY_FENCE.sub("", text)
    return [
        name
        for span in re.findall(r"`([^`\n]+)`", prose)
        for name in _CALLED.findall(span)
    ]


_defined: set[str] = set()


def library_names() -> set[str]:
    """Every function, method and class that the library's source defines."""
    if not _defined:
        import pypath

        for file in Path(pypath.__file__).parent.rglob("*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    _defined.add(node.name)
    return _defined


# --- running --------------------------------------------------------------


def _no_network(host, *args, **kwargs):
    if host in (None, "", "localhost", "127.0.0.1", "::1"):
        return _real_getaddrinfo(host, *args, **kwargs)
    raise OSError(
        f"a documentation block looked up {host!r}: a block that needs the "
        "network is marked '<!-- not run: ... -->' in its page"
    )


_real_getaddrinfo = socket.getaddrinfo
_ran: dict = {}
_legends: dict = {}
_left: dict = {}


def run(path: Path) -> dict:
    """Run a page's blocks in order and return the names they leave behind.

    As a reader would: one namespace, an empty working folder, no display, no
    network. Blocks the page marks as not run are skipped. A page is run once
    however often it is asked for. A block that fails raises AssertionError
    naming the block.
    """
    path = Path(path).resolve()
    if path in _ran:
        outcome = _ran[path]
        if isinstance(outcome, AssertionError):
            raise outcome
        return outcome
    import matplotlib

    folder = tempfile.mkdtemp(prefix="pypath-docs-")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    namespace = {"__name__": "docs_page"}
    here = os.getcwd()
    backend = matplotlib.get_backend()
    os.chdir(folder)
    matplotlib.use("Agg", force=True)
    socket.getaddrinfo = _no_network
    try:
        for block in blocks_of(path):
            if block.not_run is not None:
                continue
            where = f"{path.name}, block {block.number}" + (
                f" (line {block.line})" if block.line else ""
            )
            try:
                exec(compile(block.code, where, "exec"), namespace)
            except Exception as error:
                outcome = AssertionError(f"{where} fails: {error!r}")
                outcome.__cause__ = error
                _ran[path] = outcome
                raise outcome
    finally:
        socket.getaddrinfo = _real_getaddrinfo
        os.chdir(here)
        _left[path] = sorted(
            file.relative_to(folder).as_posix()
            for file in Path(folder).rglob("*")
            if file.is_file()
        )
        import matplotlib.pyplot as plt

        _legends[path] = [
            [text.get_text() for text in axes.get_legend().get_texts()]
            for number in plt.get_fignums()
            for axes in plt.figure(number).axes
            if axes.get_legend() is not None
        ]
        plt.close("all")
        try:
            matplotlib.use(backend, force=True)
        except ImportError:  # the backend it had cannot be loaded here
            pass
    _ran[path] = namespace
    return namespace


def left_behind(path: Path) -> list[str]:
    """The files the page's blocks left in the folder they were run in.

    That folder stands for the reader's own, where a file a page writes
    replaces the reader's file of the same name.
    """
    run(path)
    return _left[Path(path).resolve()]


def legends(path: Path) -> list[list[str]]:
    """The legend of each plot the page drew, as its list of labels."""
    run(path)
    return _legends[Path(path).resolve()]
