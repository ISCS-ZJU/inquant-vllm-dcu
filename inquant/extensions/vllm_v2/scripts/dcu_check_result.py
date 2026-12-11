"""Capture failed DCU checks without losing the rest of the report."""

from contextlib import contextmanager
from traceback import format_exc


@contextmanager
def record_check(rows, error_kinds, *, required=True, **details):
    row = {"required": required, **details}
    try:
        yield row
    except Exception as error:
        kind = next((name for cls, name in error_kinds if isinstance(error, cls)), "unexpected_error")
        row.update(passed=False, error_kind=kind, error=f"{type(error).__name__}: {error}",
                   traceback=format_exc())
    else:
        row["passed"] = True
    rows.append(row)


def checks_passed(rows):
    return all(row["passed"] or (not row["required"] and row.get("error_kind") != "unexpected_error")
               for row in rows)
