"""Exercise the offline and filesystem boundaries used by the test suite."""

import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


def test_external_dns_is_blocked():
    with pytest.raises(PermissionError, match="AAAIM offline test guard"):
        socket.getaddrinfo("example.invalid", 443)


def test_external_ip_is_blocked_before_connecting():
    with socket.socket() as client:
        with pytest.raises(PermissionError, match="AAAIM offline test guard"):
            client.connect(("192.0.2.1", 443))


def test_loopback_connections_are_available():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with socket.create_connection(listener.getsockname(), timeout=2) as client:
            connection, _ = listener.accept()
            with connection:
                client.sendall(b"x")
                assert connection.recv(1) == b"x"


def test_frozen_artifact_cannot_be_opened_for_writing():
    manifest = Path(__file__).resolve().parents[1] / "benchmark" / "PHASE2_MANIFEST.json"
    assert manifest.is_file()
    with pytest.raises(RuntimeError, match="AAAIM tests protect scientific artifacts"):
        fd = os.open(manifest, os.O_WRONLY)
        os.close(fd)


@pytest.mark.parametrize("filename", ["artifact.json", "fixture.cpython-312.pyc"])
def test_protected_cache_paths_cannot_be_modified(tmp_path, monkeypatch, pytestconfig, filename):
    tree = tmp_path / "benchmark"
    cache = tree / "nested" / "__pycache__"
    cache.mkdir(parents=True)
    artifact = cache / filename
    artifact.write_bytes(b"frozen")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"replacement")
    suite = pytestconfig.pluginmanager.get_plugin("aaaim-suite")
    monkeypatch.setattr(suite, "protected", (*suite.protected, tree))

    with pytest.raises(RuntimeError, match="AAAIM tests protect scientific artifacts"):
        artifact.write_bytes(b"modified")
    with pytest.raises(RuntimeError, match="AAAIM tests protect scientific artifacts"):
        replacement.replace(artifact)
    with pytest.raises(RuntimeError, match="AAAIM tests protect scientific artifacts"):
        (tree / "__pycache__").mkdir()
    assert artifact.read_bytes() == b"frozen"
    assert replacement.read_bytes() == b"replacement"


def test_python_imports_from_protected_tree_without_writing_bytecode(tmp_path, monkeypatch, pytestconfig):
    tree = tmp_path / "benchmark"
    tree.mkdir()
    source = tree / "fixture.py"
    source.write_text("VALUE = 42\n", encoding="utf-8")
    suite = pytestconfig.pluginmanager.get_plugin("aaaim-suite")
    monkeypatch.setattr(suite, "protected", (*suite.protected, tree))

    spec = importlib.util.spec_from_file_location("aaaim_guard_fixture", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.VALUE == 42
    assert list(tree.iterdir()) == [source]


def test_subprocess_audit_and_hosted_network_namespace():
    # An artificial audit event makes this check independent of DNS and network access.
    with pytest.raises(PermissionError, match="AAAIM offline test guard"):
        sys.audit("socket.getaddrinfo", "example.invalid", 443, 0, 0, 0)

    script = """
import os
import socket
import sys

sys.audit("socket.getaddrinfo", "example.invalid", 443, 0, 0, 0)
host_namespace = os.environ.get("AAAIM_HOST_NETWORK_NAMESPACE")
if host_namespace:
    assert os.readlink("/proc/self/ns/net") != host_namespace
    assert [name for _, name in socket.if_nameindex()] == ["lo"]
"""
    child = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10)
    assert child.returncode == 0, child.stderr
