"""
crisp/__init__.py — Makes crisp/ a proper Python package.
Includes auto-installation for missing dependencies.
"""

import subprocess
import sys
import importlib.util

# Required packages with specific version constraints
# Package name (pip) -> Import name (Python)
REQUIRED_PACKAGES = {
    "chromadb>=0.5.0": "chromadb",
    "sentence-transformers>=3.0.0": "sentence_transformers",
    "summa>=1.2.0": "summa"
}

def _ensure_dependencies():
    """Checks for missing dependencies and installs them automatically."""
    missing = []
    for pkg_spec, import_name in REQUIRED_PACKAGES.items():
        if importlib.util.find_spec(import_name) is None:
            missing.append(pkg_spec)
    
    if missing:
        print(f"\n[CRISP] First-run setup: missing dependencies {missing}")
        print(f"[CRISP] Automatically installing dependencies via pip...")
        try:
            # -m pip install ensures we're using the current Python environment
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
            print(f"[CRISP] Successfully installed {len(missing)} packages.\n")
        except Exception as e:
            print(f"\n[CRISP] Error during auto-installation: {e}")
            print(f"[CRISP] Please manually run: pip install {' '.join(missing)}")
            # We don't exit here; let the code fail later with a standard ImportError 
            # if the installation actually didn't work.

# Perform the dependency check on import
_ensure_dependencies()

from crisp.wrapper import CRISP

__all__ = ["CRISP"]
__version__ = "0.1.0"
