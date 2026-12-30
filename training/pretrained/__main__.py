"""Download only missing upstream files. Existing checkpoints must match their digest."""

import argparse

from . import WEIGHTS, ensure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=WEIGHTS, action="append", help="default: all")
    parser.add_argument("--check", action="store_true", help="offline verification only")
    args = parser.parse_args()
    for key in args.model or WEIGHTS:
        path = ensure(key, download=not args.check)
        print(WEIGHTS[key].name, path.name, "SHA-256 OK")


if __name__ == "__main__":
    main()
