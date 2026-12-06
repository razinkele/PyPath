"""Fill in the Rpath fields a hand-built MagicMock model leaves out."""

from unittest.mock import MagicMock

import numpy as np


def complete_rpath_mock(rpath):
    """Give a MagicMock Rpath the arrays a balanced Rpath always carries.

    Only attributes still MagicMock are set: ``M0 = PB (1 - EE)`` on living
    groups, every living group's detritus to the first pool, group names,
    ``compat="rpath"`` and zero biomass accumulation, migration and detritus
    import. Returns the mock.
    """
    n = rpath.NUM_LIVING + rpath.NUM_DEAD

    def unset(name):
        return isinstance(getattr(rpath, name), MagicMock)

    if unset("M0"):
        m0 = np.zeros(n)
        living = slice(0, rpath.NUM_LIVING)
        m0[living] = (rpath.PB[living] * (1.0 - rpath.EE[living])).astype(float)
        rpath.M0 = m0
    if unset("DetFate"):
        fate = np.zeros((n, max(rpath.NUM_DEAD, 0)))
        if rpath.NUM_DEAD > 0:
            fate[: rpath.NUM_LIVING, 0] = 1.0
        rpath.DetFate = fate
    if unset("Group"):
        rpath.Group = np.array([f"G{i}" for i in range(n)])
    if unset("compat"):
        rpath.compat = "rpath"
    for name in ("BA", "DetInput", "Immigration", "Emigration", "EmigRate"):
        if unset(name):
            setattr(rpath, name, np.zeros(n))
    return rpath
