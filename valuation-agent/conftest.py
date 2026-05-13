"""pytest 配置：注册 marker，让 ``-m 'not network'`` 可以跳过联网测试。"""

from __future__ import annotations


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "network: 需要外网访问 akshare / 行情接口的测试"
    )
