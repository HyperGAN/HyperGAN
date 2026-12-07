"""Detect training started from an unguarded script before spawn workers re-run it.

Torch-free so lightweight installs and tests can import it.
"""
from pathlib import Path
import ast
import sys
import threading
import weakref

from .run_controller import FatalExecutionError

_SAFE_MAIN_SPECS = frozenset({'__main__', 'hypergan.cli'})
_CACHE_LOCK = threading.Lock()
_GUARDED_LINES_BY_CODE = weakref.WeakKeyDictionary()


def _is_main_check(test):
    """``__name__ == "__main__"``, alone or as one operand of an ``and``."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_main_check(value) for value in test.values)
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return False
    sides = [test.left, *test.comparators]
    return (any(isinstance(side, ast.Name) and side.id == '__name__' for side in sides)
            and any(isinstance(side, ast.Constant) and side.value == '__main__' for side in sides))


def _main_guard_lines(path):
    """Line ranges of every ``if __name__ == "__main__":`` body in a script."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'), filename=str(path))
    return [(node.body[0].lineno, node.body[-1].end_lineno) for node in ast.walk(tree)
            if isinstance(node, ast.If) and _is_main_check(node.test)]


def _guarded_lines_for(code, path):
    """Cached ``if __name__ == "__main__":`` line ranges for a live module code object.

    A running ``<module>`` frame keeps its startup bytecode line numbers even if
    the source file on disk is edited mid-run. Caching per live code object
    prevents re-parsing a mutated file and comparing stale bytecode ``f_lineno``
    values against shifted AST line ranges.
    """
    key = str(path)
    with _CACHE_LOCK:
        by_path = _GUARDED_LINES_BY_CODE.get(code)
        if by_path is not None and key in by_path:
            return by_path[key]
    guarded = tuple(_main_guard_lines(path))
    with _CACHE_LOCK:
        by_path = _GUARDED_LINES_BY_CODE.setdefault(code, {})
        return by_path.setdefault(key, guarded)


def unguarded_main_call():
    """``(path, line)`` when this call came from a script's unguarded top level, else None.

    Previews and evaluations run in ``spawn`` worker processes. Spawn re-imports
    a script run as ``python script.py`` (or ``-m module``) in every worker, so
    module-level code outside the main guard, such as ``hg.train`` itself or an
    ``rmtree`` before it, would run again inside each worker.
    """
    main = sys.modules.get('__main__')
    spec_name = getattr(getattr(main, '__spec__', None), 'name', None)
    if spec_name is not None and (spec_name in _SAFE_MAIN_SPECS or spec_name.endswith('.__main__')):
        return None  # spawn skips package __main__ (python -m pkg) and hypergan.cli is guarded.
    path = getattr(main, '__file__', None)
    if main is None or path is None:
        return None  # Interactive sessions and ``python -c`` have nothing to re-run.
    frame, calls = sys._getframe(1), []
    while frame is not None:
        if frame.f_globals is main.__dict__ and frame.f_code.co_name == '<module>':
            calls.append((frame.f_code, frame.f_lineno))
        frame = frame.f_back
    if not calls:
        return None
    for code, line in calls:
        try:
            guarded = _guarded_lines_for(code, path)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        if not any(start <= line <= end for start, end in guarded):
            return path, line
    return None


def require_main_guard(purpose):
    """Fail before any worker is spawned instead of re-running the caller's script."""
    caller = unguarded_main_call()
    if caller is not None:
        path, line = caller
        raise FatalExecutionError(
            f'{purpose} run in spawned worker processes, which re-import the main script. '
            f'{path}:{line} starts training from module level without a main guard, so every '
            'worker would run that script again. Move the training code under '
            '`if __name__ == "__main__":`.')
