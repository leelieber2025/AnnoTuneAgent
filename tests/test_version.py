from annotuneagent._version import __version__, version_tuple


def test_version_tuple():
    assert __version__ == "0.2.2"
    assert version_tuple == (0, 2, 2)
