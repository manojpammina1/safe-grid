"""Retired one-time benchmark publisher.

The current repository distributes source code. Existing dataset records are
separate publications and are not renamed or republished by this command.
"""

from __future__ import annotations

import argparse

REPOSITORY_URL = "https://github.com/manojpammina1/safe-grid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-approved", action="store_true")
    parser.parse_args()
    parser.error(
        "The historical one-time publisher is retired. This repository hosts source code. "
        "A new dataset release requires a separately verified archive, citation metadata "
        "and explicit publication instructions. No files were uploaded."
    )


if __name__ == "__main__":
    main()
