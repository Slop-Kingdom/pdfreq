import re

import pdfreq


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", pdfreq.__version__)
