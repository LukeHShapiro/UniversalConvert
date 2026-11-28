"""Entry point of the packaged desktop app (UniversalConvert.exe)."""

import os
import sys

# A windowed program has no console: give stray prints somewhere harmless to go.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

# ``startup`` uses the standard library only. The window and everything heavy
# are loaded from inside it, after the checks that must come first.
from universalconvert.startup import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
