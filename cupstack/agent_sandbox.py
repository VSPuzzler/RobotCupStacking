"""Check and run a robot program written by the agent (the `agent_code` baseline).

The program gets three names: `robot` (the four calls of `robot_api.RobotHandle`), `scene`
(the task description it was shown) and `math`, plus a short allow-list of builtins.

This guards against accidents (an import, a stray file write, a runaway loop). It is NOT a
security boundary: the program runs in this process with the user's privileges. That is
acceptable only because its sole inputs are our own prompt and scene description.
"""
import ast
import builtins
from dataclasses import asdict, dataclass
import math
import signal
import threading
import traceback

from .robot_api import BudgetExceeded

FILENAME = "<agent_program>"
MAX_CODE_CHARS = 20000
MAX_STDOUT_CHARS = 4000
_ALLOWED_BUILTINS = (
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance",
    "len", "list", "map", "max", "min", "range", "repr", "reversed", "round", "set", "sorted",
    "str", "sum", "tuple", "zip",
    "Exception", "ArithmeticError", "IndexError", "KeyError", "RuntimeError", "TypeError",
    "ValueError", "ZeroDivisionError",
)
_FORBIDDEN_NODES = {
    ast.Import: "imports are not allowed (math, robot and scene are predefined)",
    ast.ImportFrom: "imports are not allowed (math, robot and scene are predefined)",
    ast.Global: "global is not allowed", ast.Nonlocal: "nonlocal is not allowed",
    ast.ClassDef: "class definitions are not allowed",
    ast.AsyncFunctionDef: "async is not allowed", ast.Await: "async is not allowed",
    ast.AsyncFor: "async is not allowed", ast.AsyncWith: "async is not allowed",
    ast.With: "with statements are not allowed",
}


class ProgramError(ValueError):
    """The program was rejected before running."""


class ProgramTimeout(BaseException):
    """Wall-clock limit hit (BaseException so `except Exception` cannot swallow it)."""


@dataclass
class ProgramResult:
    completed: bool               # ran to its end without an exception
    error: str | None = None      # "ZeroDivisionError: ... (line 12: `x = 1 / d`)"
    stopped: str | None = None    # "budget" or "timeout" if we stopped it
    stdout: str = ""

    def to_dict(self):
        return asdict(self)


def check_program(code):
    """Static check. Returns the parsed tree or raises ProgramError with a message the
    agent can act on."""
    if not isinstance(code, str) or not code.strip():
        raise ProgramError("program is empty")
    if len(code) > MAX_CODE_CHARS:
        raise ProgramError(f"program is longer than {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(code, FILENAME)
    except SyntaxError as exc:
        raise ProgramError(f"syntax error on line {exc.lineno}: {exc.msg}") from exc
    for node in ast.walk(tree):
        for kind, message in _FORBIDDEN_NODES.items():
            if isinstance(node, kind):
                raise ProgramError(f"line {node.lineno}: {message}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ProgramError(f"line {node.lineno}: names starting with '_' are not allowed ({node.id})")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ProgramError(f"line {node.lineno}: attributes starting with '_' are not allowed (.{node.attr})")
        if isinstance(node, (ast.FunctionDef, ast.arg)) and \
                (node.name if isinstance(node, ast.FunctionDef) else node.arg).startswith("_"):
            raise ProgramError(f"line {node.lineno}: names starting with '_' are not allowed")
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            raise ProgramError(f"line {node.lineno}: bare 'except:' is not allowed; use 'except Exception:'")
    return tree


def _describe(exc, code):
    lines = code.splitlines()
    lineno = next((f.lineno for f in reversed(traceback.extract_tb(exc.__traceback__))
                   if f.filename == FILENAME), None)
    where = ""
    if lineno is not None and 1 <= lineno <= len(lines):
        where = f" (line {lineno}: `{lines[lineno - 1].strip()[:120]}`)"
    return f"{type(exc).__name__}: {str(exc)[:300]}{where}"


def run_program(code, robot, scene, wall_limit=900.0):
    """Check then execute `code`. Never raises for anything the program does."""
    tree = check_program(code)
    out = []

    def _print(*args, sep=" ", end="\n", **_):
        if sum(map(len, out)) < MAX_STDOUT_CHARS:
            out.append(sep.join(str(a) for a in args) + end)

    env = {"__builtins__": {**{n: getattr(builtins, n) for n in _ALLOWED_BUILTINS}, "print": _print},
           "robot": robot, "scene": scene, "math": math}

    def _alarm(signum, frame):
        raise ProgramTimeout(f"program exceeded {wall_limit:g} s of wall time")

    use_alarm = threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")
    if use_alarm:
        previous = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, wall_limit)
    result = ProgramResult(True)
    try:
        exec(compile(tree, FILENAME, "exec"), env)
    except BudgetExceeded as exc:
        result = ProgramResult(False, f"stopped: {exc}", "budget")
    except ProgramTimeout as exc:
        result = ProgramResult(False, f"stopped: {exc}", "timeout")
    except Exception as exc:                # the program's own bug
        result = ProgramResult(False, _describe(exc, code))
    except BaseException as exc:            # e.g. SystemExit / KeyboardInterrupt raised inside
        if isinstance(exc, KeyboardInterrupt):
            raise
        result = ProgramResult(False, f"{type(exc).__name__}: {str(exc)[:200]}")
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    result.stdout = "".join(out)[:MAX_STDOUT_CHARS]
    return result
