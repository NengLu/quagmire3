def pytest_configure(config):
    for marker in ("level_1", "level_2", "level_3", "tier_a", "tier_b", "tier_c"):
        config.addinivalue_line("markers", f"{marker}: underworld3 test classification")
