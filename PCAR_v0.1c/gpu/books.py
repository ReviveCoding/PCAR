"""Use the v0.1c configured replay cache."""
from inputs import inputs
from pcar_common.books import data as _data


def data(i):
    return _data(i, inputs)
