"""Force a backend row of ACOM orientation refinement in a test.

The fast routes of ACOM refinement are rows in
``scatterem.reconstruction._backends_acom``. :func:`force` patches
``resolve_backend`` in every module that resolves one of them, so a test can
run the reference route and compare.
"""

from __future__ import annotations

from scatterem.reconstruction.crystallography.acom import _refine_budget, refine
from scatterem.utils import env

#: Every module that calls ``resolve_backend`` for an ACOM refine row.
MODULES = (refine, _refine_budget)

#: The real resolver, taken once, so a second :func:`force` replaces the first.
_REAL = env.resolve_backend


def force(monkeypatch, choices: dict[str, str]) -> None:
    """Make the rows named in ``choices`` (row name -> impl) return that impl.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The test's monkeypatch fixture.
    choices : dict of str to str
        Row name to the implementation it must return.
    """

    def fake(kernel, requested=None, *args):
        name = kernel if isinstance(kernel, str) else kernel.name
        if name in choices:
            return choices[name]
        return _REAL(kernel, requested, *args)

    for module in MODULES:
        monkeypatch.setattr(module, "resolve_backend", fake)
