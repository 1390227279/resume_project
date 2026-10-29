"""Inspect/execute only bind expressions; never start a service or model."""
import ast
import os
import re
import subprocess
from pathlib import Path

import pytest
from test_gateway_contract import gateway


@pytest.mark.parametrize("configured,expected", [(None, "127.0.0.1"), ("", "127.0.0.1"), ("0.0.0.0", "0.0.0.0")])
def test_python_and_shell_bind_defaults_match_without_launch(monkeypatch, configured, expected):
    if configured is None:
        monkeypatch.delenv("RESUME_GATEWAY_HOST", raising=False)
    else:
        monkeypatch.setenv("RESUME_GATEWAY_HOST", configured)
    assert gateway.gateway_bind_host() == expected
    root = Path(gateway.__file__).parents[2]
    script = (root / "scripts/start_integrated.sh").read_text()
    match = re.search(r'--host "(\$\{RESUME_GATEWAY_HOST:-[0-9.]+\})"', script)
    assert match is not None
    actual = subprocess.check_output(["bash", "-c", 'printf %s "' + match.group(1) + '"'], env=dict(os.environ), text=True)
    assert actual == expected
    subprocess.run(["bash", "-n", str(root / "scripts/start_integrated.sh")], check=True)


def test_direct_entry_uses_the_verified_bind_function():
    tree = ast.parse(Path(gateway.__file__).read_text())
    launch = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                  and node.func.value.id == "uvicorn" and node.func.attr == "run")
    host = next(keyword.value for keyword in launch.keywords if keyword.arg == "host")
    assert isinstance(host, ast.Call) and isinstance(host.func, ast.Name)
    assert host.func.id == "gateway_bind_host"
