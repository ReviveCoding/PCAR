"""Read the v0.1c books from the configured input directory."""
from inputs import inputs
from pcar_common.books import data as _data


def data(i):
    return _data(i, inputs)
