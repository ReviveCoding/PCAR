"""Preserve the study's corpus builder entry point."""
from pathlib import Path as _release_path
import sys as _sys
_root = _release_path(__file__).resolve().parent.parent.parent
if (_root / 'pcar_common').is_dir() and str(_root) not in _sys.path:
    _sys.path.insert(0, str(_root))

from pcar_common.corpus import build, main, norm, sha

if __name__ == '__main__':
    main()
