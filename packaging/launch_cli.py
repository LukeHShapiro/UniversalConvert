"""Entry point of the packaged batch command (uconvert.exe)."""

import sys

from universalconvert.cli import main

if __name__ == "__main__":
    sys.exit(main())
