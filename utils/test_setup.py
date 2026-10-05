#!/usr/bin/env python3
"""Check Python version, packages and model files."""

import os
import sys
import importlib


def check_python_version():
    version = sys.version_info
    if version.major == 3 and version.minor == 11:
        print("ok    Python 3.11")
        return True
    else:
        print(f"FAIL  Python is {version.major}.{version.minor}, 3.11 is required")
        return False


def check_dependencies():
    required_packages = [
        'torch', 'numpy', 'scipy', 'matplotlib', 'pandas',
        'wandb', 'botorch', 'gpytorch', 'sklearn'
    ]

    missing = []
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"ok    {package}")
        except ImportError:
            print(f"FAIL  {package} not found")
            missing.append(package)

    return len(missing) == 0


def check_model_files():
    # repo root is one level up from utils/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)

    required_files = [
        'UAV/subsystems/wing_model/wing_generator.pth',
        'UAV/subsystems/fuselage_model/fuselage_vae.pth',
        'UAV/subsystems/fuselage_model/fuselage_vae_noSN.pth',
        'UAV/subsystems/internals_model/box_arrangement_model.pth',
        'UAV/subsystems/fuselage_model/fuselage_norm_params.json',
        'UAV/subsystems/fuselage_model/fuselage_norm_params_noSN.json',
        'UAV/subsystems/fuselage_model/fuselage_norm_params_legacy.json',
    ]

    optional_files = [
        ('UAV/subsystems/airfoil_model/cebgan.tar',
         'run utils/test_functionality.py to download it from Hugging Face'),
    ]

    missing = []
    for file_path in required_files:
        full_path = os.path.join(base_dir, file_path)
        if os.path.exists(full_path):
            print(f"ok    {file_path}")
        else:
            print(f"FAIL  {file_path} not found")
            missing.append(file_path)

    for file_path, note in optional_files:
        full_path = os.path.join(base_dir, file_path)
        if os.path.exists(full_path):
            print(f"ok    {file_path}")
        else:
            print(f"warn  {file_path} not found ({note})")

    return len(missing) == 0


def check_cached_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    cache_dirs = [
        'UAV/experiments_postprocess/wandb_cache/alm_gd',
        'UAV/experiments_postprocess/wandb_cache/joint_model',
    ]

    found_any = False
    for cache_dir in cache_dirs:
        full_path = os.path.join(base_dir, cache_dir)
        if os.path.exists(full_path) and os.listdir(full_path):
            print(f"ok    cached data: {cache_dir}")
            found_any = True

    if not found_any:
        print("warn  no cached W&B data found, the paper scripts will need W&B access")

    return True  # optional


def main():
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Model Files", check_model_files),
        ("Cached Data", check_cached_data),
    ]

    results = []
    for name, check_func in checks:
        print(f"\n[{name}]")
        result = check_func()
        results.append((name, result))

    print("\nSummary")
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")
        if not passed and name != "Cached Data":
            all_passed = False

    print()
    if all_passed:
        print("setup ok")
        return 0
    else:
        print("Some checks failed. Install missing packages with")
        print("pip install -r requirements.txt and get cebgan.tar via utils/test_functionality.py.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
