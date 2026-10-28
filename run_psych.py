#!/usr/bin/env python
import sys

import run

if __name__ == "__main__":
    sys.exit(run.main(["--domain", "psychiatry"] + sys.argv[1:]))
