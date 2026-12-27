"""No module of the library defines a function or class twice at one level.

Python takes the later definition and says nothing: every caller of the
first one, anywhere in the module, then gets the second. A helper named
``_link_array`` was added to ``io/ewemdb.py`` for fishing links while
another of that name served the forcing shapes, and an imported scenario
lost its link forcing with a line in the log.
"""

import ast
from collections import defaultdict
from pathlib import Path

import pypath

SOURCE = Path(pypath.__file__).parent
# decorators that repeat a name on purpose
REPEATING = (".setter", ".getter", ".deleter", "overload")


def _defined_twice(path: Path, root: Path = SOURCE) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scopes = [("the module", tree.body)] + [
        (f"class {node.name}", node.body)
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
    ]
    found = []
    for scope, body in scopes:
        lines = defaultdict(list)
        for node in body:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            decorators = [ast.unparse(d) for d in node.decorator_list]
            if any(d.endswith(REPEATING) for d in decorators):
                continue
            lines[node.name].append(node.lineno)
        found += [
            f"{path.relative_to(root)}: {name} is defined in {scope} at lines "
            f"{', '.join(map(str, where))}"
            for name, where in lines.items()
            if len(where) > 1
        ]
    return found


def test_no_name_is_defined_twice_at_one_level():
    modules = sorted(SOURCE.rglob("*.py"))
    assert len(modules) > 50  # the library was found

    found = [line for path in modules for line in _defined_twice(path)]

    assert found == []


TWICE = """\
def helper(a):
    return a


class Box:
    @property
    def size(self):
        return 1

    @size.setter
    def size(self, value):
        pass


def helper(a, b):
    return b
"""


def test_a_second_definition_is_found(tmp_path):
    """The check sees what it is for, and leaves a property's setter alone."""
    module = tmp_path / "twice.py"
    module.write_text(TWICE, encoding="utf-8")

    assert _defined_twice(module, tmp_path) == [
        "twice.py: helper is defined in the module at lines 1, 15"
    ]
