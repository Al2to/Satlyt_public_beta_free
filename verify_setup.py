"""
Setup verification script.

Run this to check if your environment is properly configured.

Usage:
    python verify_setup.py
"""
import sys
from pathlib import Path

print("=" * 80)
print("SATELLITE ROUTING SYSTEM - SETUP VERIFICATION")
print("=" * 80)
print()

# Check Python version
print("1. Python Version")
print("-" * 40)
version = sys.version_info
print(f"   Python {version.major}.{version.minor}.{version.micro}")
if version.major == 3 and version.minor >= 8:
    print("   ✅ Compatible (3.8+)")
else:
    print("   ❌ Requires Python 3.8 or higher")
    sys.exit(1)
print()

# Check required packages
print("2. Required Packages")
print("-" * 40)

required_packages = {
    'streamlit': '1.28.0',
    'pandas': '2.0.0',
    'numpy': '1.24.0',
    'pyarrow': '13.0.0',
    'sklearn': '1.3.0',
    'torch': '2.0.0',
    'plotly': '5.17.0',
    'networkx': '3.1',
    'pytest': '7.4.0',
}

missing = []
outdated = []

for package, min_version in required_packages.items():
    try:
        if package == 'sklearn':
            import sklearn
            pkg = sklearn
        else:
            pkg = __import__(package)

        if hasattr(pkg, '__version__'):
            version = pkg.__version__
            print(f"   ✅ {package}: {version}")
        else:
            print(f"   ✅ {package}: installed (version unknown)")
    except ImportError:
        print(f"   ❌ {package}: NOT FOUND")
        missing.append(package)

if missing:
    print()
    print(f"   ⚠️  Missing packages: {', '.join(missing)}")
    print(f"   Run: pip install -r requirements.txt")
    print()
else:
    print()
    print("   ✅ All packages installed")
    print()

# Check directory structure
print("3. Directory Structure")
print("-" * 40)

expected_dirs = [
    'core',
    'scripts',
    'tests',
    'artifacts',
]

expected_files = [
    'app.py',
    'requirements.txt',
    'README.md',
    'core/config.py',
    'core/data_loader.py',
    'core/router.py',
    'scripts/quick_profile.py',
    'tests/test_baselines.py',
]

all_exist = True

for dirname in expected_dirs:
    path = Path(dirname)
    if path.exists() and path.is_dir():
        print(f"   ✅ {dirname}/")
    else:
        print(f"   ❌ {dirname}/ NOT FOUND")
        all_exist = False

for filename in expected_files:
    path = Path(filename)
    if path.exists() and path.is_file():
        print(f"   ✅ {filename}")
    else:
        print(f"   ❌ {filename} NOT FOUND")
        all_exist = False

print()

# Run tests
print("4. Running Tests")
print("-" * 40)

try:
    import pytest
    result = pytest.main(['tests/', '-v', '--tb=short'])

    if result == 0:
        print()
        print("   ✅ All tests passed!")
    else:
        print()
        print("   ⚠️  Some tests failed (see above)")
except Exception as e:
    print(f"   ❌ Error running tests: {e}")

print()

# Summary
print("=" * 80)
print("SUMMARY")
print("=" * 80)

if not missing and all_exist:
    print("✅ Setup verified! You're ready to run:")
    print()
    print("   streamlit run app.py")
    print()
else:
    print("⚠️  Setup incomplete. Please:")
    if missing:
        print("   1. Install missing packages: pip install -r requirements.txt")
    if not all_exist:
        print("   2. Ensure you're in the sat-routing-streamlit/ directory")
    print()

print("=" * 80)
