"""Quick environment verification script for the PlantDoc ML project.

Run this on a feature branch to verify dependencies before opening a Pull Request:
    python verify_setup.py
"""

import importlib

REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "sklearn",
    "PIL",
    "matplotlib",
    "tensorboard",
]


def check_environment():
    print("=== PlantDoc Environment Check ===")
    all_ok = True
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "unknown")
            print(f"[OK] {pkg} ({version})")
        except ImportError:
            print(f"[MISSING] {pkg}")
            all_ok = False

    if all_ok:
        print("\nAll core Week 2 dependencies are installed.")
    else:
        print("\nInstall missing packages with: pip install -r requirements.txt")


if __name__ == "__main__":
    check_environment()
