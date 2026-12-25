import os
from pathlib import Path
import sys
root = Path(__file__).resolve().parent.parent.parent
if (root/'pcar_common').is_dir() and str(root) not in sys.path:
    sys.path.insert(0, str(root))
from pcar_common.integrity import token_rows
inputs = Path(os.environ.get('PCAR_INPUTS', root / 'inputs')).resolve()
def find_input(name):
    p = Path(name)
    return p if p.is_file() else inputs / name

def pair_features():
    p = Path('features12.safetensors')
    if p.is_file():
        return p
    # The shared input directory holds the different single-order features.
    return Path(os.environ.get('PCAR_B_FEATURES', root / 'PCAR_v0.1b' / p))

def paired_rows(path=None):
    """Read the original v0.1b test pairs, in original-then-swapped order."""
    path = find_input('pairs15.tmp') if path is None else path
    return token_rows(path, 'dfa14eb8bef8c6a60d57eea3f6664b3eca269b981b74268e5344917eff0aa1e6', 2304)
