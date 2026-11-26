"""Entry point of the packaged desktop app (UniversalConvert.exe)."""

import os
import sys

# A windowed program has no console: give stray prints somewhere harmless to go.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from universalconvert.app.shell import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
