#!/usr/bin/env python3
"""Mutation tester for src/Linear.h."""
import sys
from mutate_all import SUITES, run_suite

if __name__ == "__main__":
    killed, tested = run_suite("linear", *SUITES["linear"])
    sys.exit(0 if tested and killed == tested else 1)
