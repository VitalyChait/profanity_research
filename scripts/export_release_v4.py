"""Write the split-licence release of the corpus (v4 roadmap Q10): native text plus public references.

This exports corpus v3, the training and dev source. The v4 *test set* the paper evaluates (475 prompts, digest
``e27e55ec7b45f859``) is released with ``python -m minorsafe.testset_release`` (export, rebuild, manifest, verify).

Usage, from the project root: ``python scripts/export_release_v4.py --out release_v4 [--native-license CC-BY-4.0]``.
See ``minorsafe.release`` for the format; ``python -m minorsafe.release rebuild`` rebuilds the public rows.
"""

import sys

from minorsafe.release import main

if __name__ == "__main__":
    main(["export", *sys.argv[1:]])
