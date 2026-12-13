"""Supply the scenario and baseline parameters when tests run via pytest."""
def pytest_generate_tests(metafunc):
    if "cls_name" in metafunc.fixturenames:
        metafunc.parametrize("cls_name", ["global", "dtaci", "nexcp"])
    if {"kind", "d", "seed"} <= set(metafunc.fixturenames):
        metafunc.parametrize("kind,d,seed",
                             [(k, d, 1) for k in ("mean", "var") for d in (2, 8)])
