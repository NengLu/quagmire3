"""``view()`` and ``describe()``, as underworld3 has them.

``quagmire3.view(x)`` shows the documentation of a class, function, method or module (maths
typeset in a notebook), or, for an object with ``describe()``, what that object is: its
equations, inputs and settings. The classes get the same as a ``view`` method: on the class it
shows the documentation, on an object its description. A description is a record in
underworld3's form (``kind``, ``name``, ``summary``, ``facts``, ``forms``, ``terms``), shown with
underworld3's renderer where underworld3 has one and with the small one here otherwise.
"""

import inspect
import re

import numpy as np
import sympy


def view(obj=None, format=None):
    """Show the documentation of ``obj`` (the package by default), or what ``obj`` is.

    ``view(Quagmire)``, ``view(Quagmire.upstream_integral)``, ``view(quagmire3.DelaunayMesh)``:
    the documentation, as Markdown with mathematics in a notebook and as text elsewhere.
    ``view(sp)``, ``view(network)``: the object's :meth:`describe`. ``format`` is ``"markdown"``
    or ``"text"`` (and, with underworld3's renderer, ``"latex"``, ``"yaml"``, ``"json"`` for a
    description).
    """
    if obj is None:
        import quagmire3 as obj
    if not inspect.isclass(obj) and callable(getattr(obj, "describe", None)):
        _show(obj.describe(), format)
    else:
        _show_documentation(obj, format)


class _ClassOrInstanceView:
    def __get__(self, obj, cls):
        target = cls if obj is None else obj

        def view_(format=None):
            """On the class, its documentation; on an object, :meth:`describe` (see :func:`quagmire3.view`)."""
            view(target, format)
        return view_


class Viewable:
    """``view()`` and a default ``describe()`` (the class and the first line of its documentation)."""

    view = _ClassOrInstanceView()

    def describe(self):
        """What this object is, as a record in underworld3's form; shown by ``view()``."""
        return record(type(self).__name__, None, (inspect.getdoc(type(self)) or "").split("\n")[0])


def record(kind, name, summary, facts=None, forms=None, terms=None):
    """A description: what sort of object, its name (may be None), one line, and the rest if any."""
    out = {"kind": kind, "name": name, "summary": summary}
    for key, value in (("facts", facts), ("forms", forms), ("terms", terms)):
        if value:
            out[key] = value
    return out


def form(symbol, latex, text, description=""):
    return {"symbol": symbol, "latex": latex, "text": text, "description": description, "where": []}


def term(name, value, description="", symbol=None):
    """One input: a number, an expression, a variable, an array, a callable or seasons."""
    if hasattr(value, "sym") and hasattr(value, "symbol") and not hasattr(value, "mesh"):
        symbol = symbol or str(value.symbol)               # a uw.expression: show what it holds
        value = value.sym
    latex, text = _value(value)
    return {"name": name, "symbol": symbol or name, "latex": latex, "text": text,
            "units": None, "description": description, "where": []}


def _value(value):
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return f"{float(value):.6g}", f"{float(value):.6g}"
    if hasattr(value, "mesh") and hasattr(value, "sym"):   # a MeshVariable
        return sympy.latex(value.sym[0]), f"the mesh variable {value.name}"
    if isinstance(value, np.ndarray):
        return r"\text{array}", f"an array of {value.size} values"
    if isinstance(value, (list, tuple)):                    # seasons: (P, fraction) pairs
        return r"\text{seasons}", f"{len(value)} seasons"
    if callable(value) and not isinstance(value, sympy.Basic):
        return r"P(t)", "a function of time"
    try:
        expr = sympy.sympify(value)
        return sympy.latex(expr), str(expr)
    except (sympy.SympifyError, TypeError):
        return None, str(value)


# --- showing ----------------------------------------------------------------

def _rank0():
    import underworld3 as uw
    return uw.mpi.rank == 0


def _in_notebook():
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


def _out(markdown, text, format):
    if not _rank0():
        return
    if format is None and _in_notebook():
        from IPython.display import Markdown, display
        display(Markdown(markdown))
    else:
        print(markdown if format == "markdown" else text, end="")


def _show(description, format):
    try:
        from underworld3.utilities.describe import view as uw_view
    except ImportError:                      # an underworld3 without describe(): render here
        uw_view = None
    if uw_view is not None:
        uw_view(description, format=format)
    elif format in (None, "markdown", "text"):
        _out(render(description, "markdown"), render(description, "text"), format)
    else:
        raise ValueError(f"format must be 'markdown' or 'text' without underworld3's renderer, not {format!r}")


def _show_documentation(obj, format):
    if format not in (None, "markdown", "text"):
        raise ValueError(f"documentation is shown as 'markdown' or 'text', not {format!r}")
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None) or type(obj).__name__
    try:
        signature = str(inspect.signature(obj)) if callable(obj) else ""
    except (TypeError, ValueError):          # builtins and some extension types have none
        signature = ""
    # Sphinx roles have no Markdown form: :class:`x` reads as `x`
    doc = re.sub(r":(?:class|func|meth|mod|attr|obj|data):`~?([^`]+)`", r"`\1`",
                 inspect.getdoc(obj) or "(no documentation)")
    try:
        from underworld3.utilities.docstring_utils import render_docstring
        markdown, text = render_docstring(doc, "jupyter"), render_docstring(doc, "terminal")
    except ImportError:
        markdown = text = doc
    title = f"{name}{signature}"
    _out(f"### `{title}`\n\n{markdown}\n", f"{title}\n{'=' * min(len(title), 100)}\n{text}\n", format)


def render(description, format="markdown"):
    """A description as Markdown or text (underworld3's renderer also gives latex, yaml, json)."""
    md = format == "markdown"
    title = " ".join(str(p) for p in (description["kind"], description.get("name")) if p)
    out = [f"## {title}" if md else f"{title}\n{'-' * len(title)}", description["summary"]]
    if description.get("facts"):
        out.append("")
        out += [f"- {k}: {v}" if md else f"  {k}: {v}" for k, v in description["facts"].items()]
    for f in description.get("forms", {}).values():
        out.append("")
        out.append(f"$${f['symbol']} = {f['latex']}$$" if md else f"  {f['text']}")
        if f["description"]:
            out.append(f"*{f['description']}*" if md else f"      {f['description']}")
    if description.get("terms"):
        out += ["", "**Given**" if md else "Given"]
        for t in description["terms"]:
            what = f", {t['description']}" if t["description"] else ""
            out.append(f"- `{t['name']}` ${t['symbol']} = {t['latex']}${what}" if md
                       else f"    {t['name']} = {t['text']}{what}")
    return "\n".join(out) + "\n"
