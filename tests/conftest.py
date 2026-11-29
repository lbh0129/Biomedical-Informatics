"""Standalone pytest configuration for the three-branch course package."""
import pytest

COURSE_GPU_TESTS = {
    "tests/test_course_gated.py::test_gpu_learns_and_reload",
    "tests/test_course_refinement.py::test_gpu_fit_reload",
}

def pytest_addoption(parser):
    try:
        parser.addoption(
            "--public-only",
            action="store_true",
            default=False,
            help="Deselect CUDA GPU integration tests in CPU-only CI environments.",
        )
    except ValueError:
        pass

@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if not config.getoption("--public-only", default=False):
        return
    excluded = [item for item in items if item.nodeid in COURSE_GPU_TESTS]
    if excluded:
        items[:] = [item for item in items if item.nodeid not in COURSE_GPU_TESTS]
        config.hook.pytest_deselected(items=excluded)
        print("\nCourse GPU integration (not executed in --public-only mode): " + ", ".join(item.nodeid for item in excluded))
