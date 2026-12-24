"""Fail-closed network guard for the Modal communication process and its CLI children.

Loaded before the Modal SDK. CPython raises an audit event BEFORE every socket connect,
datagram send and name lookup, and an installed hook cannot be removed. Anything that is not
the selected proxy therefore terminates the process before a packet leaves it. This is a leak
barrier for our own dependencies, not a sandbox against hostile code.
"""
import base64
import functools
import ipaddress
import json
import os
import re
import shlex
import socket
import subprocess
import sys
from urllib.parse import quote, unquote, urlsplit

EXIT_BLOCKED = 97
installed = False
PROXY_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY")
# These have their own C network stack and would not raise socket audit events.
_NATIVE_NETWORK = {"uvloop", "pycares", "aiodns", "grpc", "pycurl"}
# These start a fresh interpreter without this hook, and without a subprocess audit event on POSIX.
_UNGUARDED_SPAWN = {"multiprocessing.popen_spawn_posix", "multiprocessing.popen_spawn_win32",
                    "multiprocessing.popen_forkserver"}
# Local, read-only commands the SDK uses for commit metadata and platform detection.
_LOCAL_GIT = {"rev-parse", "log", "status", "config", "diff", "describe", "branch",
              "rev-list", "symbolic-ref", "show", "ls-files", "diff-index"}


class UnsafeEnvironment(RuntimeError):
    """The process environment would let some traffic avoid the selected proxy."""


def is_bypass_var(name: str) -> bool:
    return name.upper() in ("NO_PROXY", "MODAL_DISABLE_API_PROXY") or name.lower().endswith("_proxy")


def check_environment(env=None) -> str:
    """Return the one configured proxy URL, or refuse. Never put the URL in the message."""
    env = os.environ if env is None else env
    for name, value in env.items():
        if name.lower() == "no_proxy" and value.strip():
            raise UnsafeEnvironment("NO_PROXY is set")
        if name.upper() == "MODAL_DISABLE_API_PROXY" and value.strip().lower() not in ("", "0", "false"):
            raise UnsafeEnvironment("the Modal API proxy is disabled")
    urls = {env.get(v) for name in PROXY_VARS for v in (name, name.lower())}
    if len(urls) != 1 or not all(urls):
        raise UnsafeEnvironment("the proxy is missing or inconsistent")
    url = urls.pop()
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname or not parts.port:
        raise UnsafeEnvironment("the proxy is not an HTTP CONNECT endpoint")
    return url


def proxy_auth(url: str):
    parts = urlsplit(url)
    if parts.username is None:
        return None
    return unquote(parts.username), unquote(parts.password or "")


@functools.lru_cache(maxsize=32)
def _secret_pattern(values):
    forms = set()
    for value in values:
        for form in (value, quote(value), quote(value, safe=""), repr(value)[1:-1], json.dumps(value)[1:-1]):
            forms.add(form)
    # Short values are hidden only as separate words: replacing every "a" would destroy the message.
    parts = [re.escape(f) if len(f) >= 4 else rf"(?<![A-Za-z0-9]){re.escape(f)}(?![A-Za-z0-9])"
             for f in sorted(forms, key=len, reverse=True)]
    return re.compile("|".join(parts))


def redact(text, proxy_url: str, secrets=()) -> str:
    """Remove the proxy URL, its user name and password, and the given secrets (Modal token id / secret)."""
    text, values = str(text), {str(s) for s in secrets if s}
    if proxy_url:
        netloc = urlsplit(proxy_url).netloc
        text = text.replace(proxy_url, "<proxy>").replace(netloc, "<proxy>")
        auth = proxy_auth(proxy_url)
        if auth:
            pair = ":".join(auth)
            values |= {v for v in (*auth, pair, base64.b64encode(pair.encode()).decode()) if v}
    return _secret_pattern(tuple(sorted(values))).sub("***", text) if values else text


def _text(host):
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    return str(host).strip("[]").rstrip(".").lower()


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        return True
    except ValueError:
        return False


class Guard:
    def __init__(self, host: str, port: int):
        self.host, self.port = _text(host), port
        self.addresses = {self.host} if _is_ip(self.host) else set()

    def _refresh(self):
        # Container DNS may move the proxy to another address while we are running.
        self.addresses = {_text(item[4][0]) for item in
                          socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)}

    def allows(self, address) -> bool:
        if not isinstance(address, tuple) or len(address) < 2 or address[1] != self.port:
            return False
        host = _text(address[0])
        if host == self.host or host in self.addresses:
            return True
        if _is_ip(self.host):
            return False
        try:
            self._refresh()
        except OSError:
            return False
        return host in self.addresses

    def allows_command(self, argv) -> bool:
        # Our own guarded CLI: <python> <child.py> --cli ...
        cli = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "child.py"), "--cli"]
        if isinstance(argv, str) and sys.platform == "win32":   # the event carries the final command line
            if argv.startswith(subprocess.list2cmdline(cli) + " "):
                return True
            argv = [a.strip('"') for a in shlex.split(argv, posix=False)]
        argv = [os.fsdecode(a) for a in argv] if isinstance(argv, (list, tuple)) else []
        if not argv:
            return False
        if argv[:3] == cli:
            return True
        name = os.path.basename(argv[0])
        if name == "uname":
            return True
        if name in ("git", "git.exe"):
            words = iter(argv[1:])
            for word in words:
                if word == "-C":
                    next(words, None)
                elif word == "remote":          # `git remote show/update` would use the network
                    return next(words, None) == "get-url"
                elif not word.startswith("-"):
                    return word in _LOCAL_GIT
        return False

    def hook(self, event, args):
        if event == "socket.connect":
            address = args[1]
            if not self.allows(address) and not _windows_socketpair(address):
                _abort("direct connection")
        elif event in ("socket.sendto", "socket.sendmsg"):
            if args[1] is not None and not self.allows(args[1]):
                _abort("direct datagram")
        elif event == "socket.getaddrinfo":
            host = args[0]
            if host is not None and _text(host) != self.host and not _is_ip(_text(host)):
                _abort("local DNS lookup")
        elif event in ("socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"):
            host = args[0][0] if isinstance(args[0], tuple) else args[0]
            if _text(host) != self.host:
                _abort("local DNS lookup")
        elif event == "import":
            if args[0] in _NATIVE_NETWORK or args[0] in _UNGUARDED_SPAWN:
                raise ImportError(f"{args[0]} is disabled in the Modal communication process")
        elif event in ("subprocess.Popen", "os.posix_spawn", "os.exec"):
            if not self.allows_command(args[1]):
                raise PermissionError("subprocess is not allowed in the Modal communication process")
        elif event == "os.system":
            raise PermissionError("shell is not allowed in the Modal communication process")


def _windows_socketpair(address) -> bool:
    # Windows emulates socketpair() for the event loop through loopback; it never leaves the host.
    return (sys.platform == "win32" and isinstance(address, tuple)
            and _text(address[0]) in ("127.0.0.1", "::1"))


def _abort(what: str):
    # Exit instead of raising: SDK retry loops must not turn this into a second attempt.
    try:
        os.write(2, f"[modal_comm] blocked {what} outside the selected proxy; aborted\n".encode())
    finally:
        os._exit(EXIT_BLOCKED)


def _guard_iocp(guard):
    """Windows only: the proactor loop connects through _overlapped.ConnectEx, which has no audit event."""
    from asyncio import windows_events
    connect = windows_events.IocpProactor.connect

    def checked(self, conn, address):
        guard.hook("socket.connect", (conn, address))
        return connect(self, conn, address)
    windows_events.IocpProactor.connect = checked


def install() -> str:
    """Validate the environment, arm the hook and return the proxy URL."""
    url = check_environment()
    parts = urlsplit(url)
    for name in _NATIVE_NETWORK & set(sys.modules):
        raise UnsafeEnvironment(f"{name} is already loaded")
    guard = Guard(parts.hostname, parts.port)
    if sys.platform == "win32":
        _guard_iocp(guard)
    sys.addaudithook(guard.hook)
    global installed
    installed = True
    return url
