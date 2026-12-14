"""Make the scripts run with the project's .venv, whatever interpreter started them.

PyCharm (or a double click) may start main.py with a global Python that does not have
ultralytics installed. In that case we restart the same command with .venv's Python.
Import this module before any third-party import.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_venv() -> None:
    try:
        import ultralytics  # noqa: F401  (gerekli paket bu yorumlayıcıda var mı?)
        return
    except ImportError:
        pass
    # Zaten .venv içindeysek tekrar başlatmanın anlamı yok: kurulum eksik
    if not VENV_PYTHON.exists() or Path(sys.executable).resolve() == VENV_PYTHON.resolve():
        sys.exit("Missing packages. Run:  py -3.12 -m venv .venv  and  "
                 ".venv\\Scripts\\python -m pip install -r requirements.txt")
    print(f"Restarting with the project interpreter: {VENV_PYTHON}")
    sys.exit(subprocess.call([str(VENV_PYTHON), *sys.argv], cwd=str(ROOT)))


ensure_venv()
# Ultralytics bazı model dosyalarını (ör. mobileclip) çalışma dizinine indirir: hep proje klasörü olsun
os.chdir(ROOT)
