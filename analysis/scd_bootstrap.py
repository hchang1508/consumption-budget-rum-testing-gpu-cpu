"""The old name of existing_methods/scd_test.py (SCD's bootstrap test, ported step by step from their C++), kept so
that the analysis scripts (`import scd_bootstrap as B`) and the commands in README.md still work: importing this
module gives that module itself, and running it runs that module's command line.

Usage (from analysis/): python -I scd_bootstrap.py <input_dir> <out_json> [the options of existing_methods/scd_test.py]
"""
import sys

sys.path.insert(0, "..")
from existing_methods import scd_test as _scd_test  # noqa: E402

if __name__ == "__main__":
    _scd_test.main()
else:
    sys.modules[__name__] = _scd_test
