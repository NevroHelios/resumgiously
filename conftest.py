"""Public-repo test setup. The job corpus, derived features, gold labels and real resumes are not in this repository,
so tests that read them are skipped (with the reason) instead of failing. Everything else runs as is."""
import inspect
import os

import pytest

# path that must exist -> words in a test's source that show it reads that path
NEEDS = {
    "eval/users/real_demo.txt": ("real_demo", "STUDENT", "def test_demo_", "(demo)", "(demo,", "demo, "),
    "eval/golden": ("eval/golden", "hand_labels(", "load_labels(\"eval/golden"),
}
DATA_DIRS = ("features/", "corpus/", "cache/", "raw/", "eval/golden", "eval/users/real_")


def pytest_collection_modifyitems(config, items):
    for it in items:
        try:
            src = inspect.getsource(it.function)
        except (OSError, TypeError):
            continue
        for path, words in NEEDS.items():
            if not os.path.exists(path) and any(w in src for w in words):
                it.add_marker(pytest.mark.skip(reason=f"needs {path}, which is not in the public repo"))
                break


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    e = call.excinfo.value if call.excinfo else None
    if isinstance(e, FileNotFoundError) and any(d in str(e).replace("\\", "/") for d in DATA_DIRS):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, f"needs local data: {str(e)[:160]}")
