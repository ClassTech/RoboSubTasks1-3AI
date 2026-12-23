#!/usr/bin/env python3
"""Prints the policy whose mission log completed the most missions: pick_best.py LOG=POLICY ..."""
import re
import sys

best = max(((int(m.group(1)) if (m := re.search(r"^(\d+)/300", open(log).read(), re.M)) else -1, pol)
            for log, pol in (a.split("=", 1) for a in sys.argv[1:])))
print(best[1])
