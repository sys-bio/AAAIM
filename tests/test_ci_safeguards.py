"""Exercise the offline and filesystem boundaries used by the test suite."""

import os
from pathlib import Path
import socket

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
