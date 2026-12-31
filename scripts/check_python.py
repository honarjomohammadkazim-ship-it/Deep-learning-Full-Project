"""Stop setup early with a clear message if this Python cannot run the app."""
import struct
import sys

v = sys.version_info
bits = struct.calcsize("P") * 8
print(f"Using Python {v.major}.{v.minor}.{v.micro}, {bits}-bit, at {sys.executable}")
if bits != 64 or not ((3, 10) <= (v.major, v.minor) <= (3, 13)):
    print()
    print("This Python cannot install PyTorch and the other AI packages.")
    print("Please install Python 3.12 (64-bit) from https://www.python.org/downloads/release/python-3128/")
    print('  -> "Windows installer (64-bit)", and tick "Add python.exe to PATH".')
    print("Then delete the .venv folder here and run setup.bat again.")
    sys.exit(1)
