"""Read the v0.1b book cache relative to the replay directory."""
from pcar_common.books import data as _data


def data(i):
    return _data(i, '../inputs')
