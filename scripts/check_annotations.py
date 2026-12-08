"""Validate an annotation GeoPackage and print progress. Exit code 1 if problems.

  python scripts/check_annotations.py data/annotations/DS1110-2221DF004.gpkg
"""

import sys

from khettara.data.annotations import check, summary

if __name__ == "__main__":
    path = sys.argv[1]
    errs = check(path)
    s = summary(path)
    print(f"windows done: {s['windows_done']}/{s['windows_total']}, shafts checked: {s['shafts_checked']}, "
          f"unchecked baseline: {s['shafts_unchecked']}")
    for e in errs:
        print("PROBLEM:", e)
    print("OK" if not errs else f"{len(errs)} problem(s)")
    sys.exit(1 if errs else 0)
