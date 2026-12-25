"""Build the Qwen input cache used by the v0.1b readouts."""
from pathlib import Path as _Path
import sys as _sys
_project_root = _Path(__file__).resolve().parent.parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

from pcar_common.corpus import build, main, norm, sha

if __name__ == '__main__':
    main()
