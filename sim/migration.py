"""Exercise 37-bit DDR spill, page reuse and restore to different pages."""
from pathlib import Path
import sys
from sim.paged_attention import generate


if __name__ == '__main__':
    generate(Path(sys.argv[1]), migrate=True)
