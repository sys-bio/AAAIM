"""Select AAAIM's pytest suite and guard collection and execution."""

import ipaddress
import os
from pathlib import Path
import socket
import sys

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("AAAIM suites")
    group.addoption("--suite", choices=("automatic", "extended", "external", "study"),
                    default="automatic", help="Primary execution group (default: automatic)")
    group.addoption("--study", help="Study identifier for --suite=study")
    group.addoption("--allow-external-api", action="store_true",
                    help="Authorize external services for selected external_api tests")
    group.addoption("--allow-local-artifacts", action="store_true",
                    help="Use preinstalled local artifacts for selected local_artifacts tests")
    group.addoption("--allow-gpu", action="store_true", help="Enable a locally provisioned GPU")


def _study_name(marker):
    if len(marker.args) == 1 and not marker.kwargs and isinstance(marker.args[0], str):
        if marker.args[0].strip():
            return marker.args[0]
    raise pytest.UsageError("study_specific requires one nonempty study identifier")


def _is_loopback(host):
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if host in (None, "localhost", "localhost."):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


class Suite:
    def __init__(self, config):
        self.config = config
        self.group = config.getoption("suite")
        self.study = config.getoption("study")
        self.active = True
        self.external = False
        self.deselected = 0
        self.selected = 0
        self.environment = pytest.MonkeyPatch()
        self.protected = tuple(config.rootpath / name for name in ("benchmark", "data"))
        self.protected += tuple(
            Path(value).resolve()
            for name in ("AAAIM_TEST_ENCODER_DIR", "AAAIM_PHASE5_SOURCE_ROOT")
            if (value := os.environ.get(name))
        )

    def pytest_sessionstart(self, session):
        for name, value in {
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "ANONYMIZED_TELEMETRY": "False", "DO_NOT_TRACK": "1",
        }.items():
            self.environment.setenv(name, value)
        if not self.config.getoption("allow_gpu"):
            self.environment.setenv("CUDA_VISIBLE_DEVICES", "")
        # Python imports and pytest assertion rewriting can run without bytecode caches.
        self.environment.setattr(sys, "dont_write_bytecode", True)
        sys.addaudithook(self.audit)

    def pytest_unconfigure(self, config):
        self.active = False
        self.environment.undo()

    def audit(self, event, args):
        if not self.active:
            return
        if event == "open":
            path, _, flags = args
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                self.check_write(path)
        elif event in {"os.rename", "os.link", "os.symlink"}:
            self.check_write(args[0])
            self.check_write(args[1])
        elif event in {"os.remove", "os.mkdir", "os.rmdir", "os.truncate", "os.chmod", "os.utime"}:
            self.check_write(args[0])
        elif event.startswith("socket.") and not self.external:
            self.check_network(event, args)

    def check_write(self, raw_path):
        if isinstance(raw_path, (str, bytes, os.PathLike)):
            path = Path(os.path.abspath(os.fsdecode(raw_path)))
            resolved = path.resolve()
            if any(path.is_relative_to(root) or resolved.is_relative_to(root) for root in self.protected):
                raise RuntimeError(f"AAAIM tests protect scientific artifacts: {path}")

    @staticmethod
    def check_network(event, args):
        if event in {"socket.connect", "socket.sendto", "socket.sendmsg", "socket.bind"}:
            sock, address = args
            if sock.family == getattr(socket, "AF_UNIX", None):
                return
            host = address[0] if isinstance(address, tuple) else address
        elif event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex",
                       "socket.gethostbyaddr", "socket.getnameinfo"}:
            host = args[0][0] if event == "socket.getnameinfo" else args[0]
        else:
            return
        if not _is_loopback(host):
            raise PermissionError(f"AAAIM offline test guard blocked {event} for {host!r}")

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, config, items):
        selected, deselected = [], []
        studies = set()
        for item in items:
            study_mark = item.get_closest_marker("study_specific")
            study = _study_name(study_mark) if study_mark else None
            if study:
                studies.add(study)
                matches = self.group == "study" and self.study == study
            elif item.get_closest_marker("external_api"):
                matches = self.group == "external"
            elif any(item.get_closest_marker(mark) for mark in ("slow", "local_artifacts", "gpu")):
                matches = self.group == "extended"
            else:
                matches = self.group == "automatic"
            (selected if matches else deselected).append(item)
        if self.group == "study" and self.study not in studies:
            raise pytest.UsageError(f"Study {self.study!r} not in collection. Available: {', '.join(sorted(studies))}")
        items[:] = selected
        if deselected:
            config.hook.pytest_deselected(items=deselected)

    def pytest_deselected(self, items):
        self.deselected += len(items)

    def pytest_collection_finish(self, session):
        self.selected = len(session.items)
        if self.config.getoption("collectonly"):
            return
        for marker, option in (
            ("external_api", "allow_external_api"),
            ("local_artifacts", "allow_local_artifacts"),
            ("gpu", "allow_gpu"),
        ):
            if not self.config.getoption(option):
                for item in session.items:
                    if item.get_closest_marker(marker):
                        flag = option.replace("_", "-")
                        raise pytest.UsageError(f"{item.nodeid} requires --{flag}")

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item):
        # Live access is scoped to an authorized marked test, including its fixtures.
        self.external = bool(item.get_closest_marker("external_api")
                             and self.config.getoption("allow_external_api"))
        try:
            return (yield)
        finally:
            self.external = False

    def pytest_terminal_summary(self, terminalreporter):
        stats = terminalreporter.stats
        counts = ", ".join(
            f"{label}={len(stats.get(key, []))}"
            for label, key in (("passed", "passed"), ("failed", "failed"),
                               ("skipped", "skipped"), ("errors", "error"))
        )
        terminalreporter.write_line(
            f"AAAIM suite {self.group}: collected={self.selected + self.deselected}, "
            f"selected={self.selected}, deselected={self.deselected}, {counts}"
        )


def pytest_configure(config):
    group, study = config.getoption("suite"), config.getoption("study")
    if (group == "study") != bool(study):
        raise pytest.UsageError("--study is required with --suite=study and only valid in that suite")
    if config.getoption("allow_external_api") and group not in {"external", "study"}:
        raise pytest.UsageError("--allow-external-api requires --suite=external or --suite=study")
    if config.getoption("allow_gpu") and group not in {"extended", "study", "external"}:
        raise pytest.UsageError("--allow-gpu requires an explicitly selected on-demand suite")
    config.pluginmanager.register(Suite(config), "aaaim-suite")
