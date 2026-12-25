"""Keep the v0.1b replay cache relative to its working directory."""
from pcar_common.books import data as _data


def data(i):
    return _data(i, '../inputs')
