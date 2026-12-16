from concurrent.futures import ThreadPoolExecutor
import ipaddress
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

import pyvisa

DEFAULT_LAN_OUI_HINTS = ("00-19-af", "00-13-43")

# Global registry of open VISA resources and thread-safe shared ResourceManager
_OPEN_PORTS = {}
_registry_lock = threading.RLock()
_usb_scan_lock = threading.Lock()
_SHARED_RM = None

_IPV4_RE = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3})(?::(\d{1,5}))?$")
_ARP_ROW_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3}){3})\s+([0-9a-fA-F:-]{17})\s+(\S+)")
_TCPIP_HOST_RE = re.compile(r"^TCPIP\d*::([^:]+)::", re.IGNORECASE)


def _get_rm():
    """Returns the NI-VISA ResourceManager singleton thread-safely (not closed)."""
    global _SHARED_RM
    with _registry_lock:
        if _SHARED_RM is None:
            _SHARED_RM = pyvisa.ResourceManager()
        return _SHARED_RM


def _is_usb_resource(resource_name: str) -> bool:
    return (resource_name or "").strip().upper().startswith("USB")


def _safe_clear(instr, resource_name: str):
    """Calls clear() only on TCPIP/LAN resources because viClear can hang some USBTMC firmware."""
    if instr is None or _is_usb_resource(resource_name):
        return
    try:
        instr.clear()
    except Exception:
        pass


def normalize_resource(resource: str) -> str:
    """Converts a raw IP or VISA address into a standard VISA resource string."""
    s = (resource or "").strip()
    if not s:
        return ""
    m = _IPV4_RE.match(s)
    if m:
        ip_str, port = m.group(1), m.group(2)
        try:
            ipaddress.IPv4Address(ip_str)
        except ValueError:
            return s
        if port:
            return f"TCPIP0::{ip_str}::{port}::SOCKET"
        return f"TCPIP0::{ip_str}::INSTR"
    return s


def extract_ip(resource: str) -> str:
    """Extracts the IP/host from a TCPIP VISA resource, or returns an empty string."""
    m = _TCPIP_HOST_RE.match((resource or "").strip())
    return m.group(1) if m else ""


def parse_ieee_block(data: bytes) -> bytes:
    """Strips an IEEE 488.2 binary block header (#N<len>...) and returns raw payload bytes."""
    if not data:
        return b""
    if len(data) >= 2 and data[0:1] == b"#" and 48 <= data[1] <= 57:
        ndig = data[1] - 48
        if ndig == 0:
            return data[2:].rstrip(b"\r\n")
        if len(data) >= 2 + ndig:
            try:
                blen = int(data[2:2 + ndig].decode("ascii"))
                start = 2 + ndig
                return data[start:start + blen]
            except ValueError:
                pass
    return data


def _probe_lan_ip(ip: str, timeout: float = 0.35):
    """Probes SCPI (5555) or VXI-11 (111) port on a single IP."""
    res = f"TCPIP0::{ip}::INSTR"
    try:
        with socket.create_connection((ip, 5555), timeout=timeout) as sock:
            sock.settimeout(timeout)
            try:
                sock.sendall(b"*IDN?\n")
                resp = sock.recv(512).decode("utf-8", errors="replace").strip()
                if resp:
                    return (res, resp)
            except Exception:
                pass
            return (res, "")
    except Exception:
        pass

    try:
        with socket.create_connection((ip, 111), timeout=timeout):
            return (res, "")
    except Exception:
        return None


def _arp_candidate_ips():
    """Collects candidate instrument IPs from the Windows ARP table."""
    try:
        kw = {"capture_output": True, "text": True, "timeout": 2.0}
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        out = subprocess.run(["arp", "-a"], **kw).stdout
    except Exception:
        return []

    oui_hints = DEFAULT_LAN_OUI_HINTS

    priority_ips = []
    linklocal_ips = []
    seen = set()
    for line in out.splitlines():
        m = _ARP_ROW_RE.match(line)
        if not m:
            continue
        ip_str = m.group(1)
        mac_raw = m.group(2).lower().replace(":", "-")
        if ip_str in seen:
            continue
        try:
            ip_obj = ipaddress.IPv4Address(ip_str)
        except ValueError:
            continue
        if ip_obj.is_multicast or ip_obj.is_loopback or ip_str.endswith(".255") or ip_str.endswith(".0"):
            continue
        if mac_raw == "ff-ff-ff-ff-ff-ff":
            continue
        seen.add(ip_str)
        if any(mac_raw.startswith(oui) for oui in oui_hints):
            priority_ips.append(ip_str)
        elif ip_obj.is_link_local:
            linklocal_ips.append(ip_str)
    return priority_ips + linklocal_ips


def discover_lan_devices(saved_resources=None, timeout: float = 0.35):
    """Discovers LAN VISA instruments via ARP table and saved IP addresses."""
    candidates = []
    seen = set()
    for ip in _arp_candidate_ips():
        if ip not in seen:
            seen.add(ip)
            candidates.append(ip)

    for raw in (saved_resources or ()):
        norm = normalize_resource(raw)
        ip = extract_ip(norm)
        if ip and ip not in seen:
            seen.add(ip)
            candidates.append(ip)

    if not candidates:
        return []

    found = []
    with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
        for item in pool.map(lambda ip: _probe_lan_ip(ip, timeout=timeout), candidates):
            if item is not None:
                found.append(item)
    return found


def _python_exe_for_probe() -> str:
    """Selects python.exe for windowless subprocess probes when launched via pythonw.exe."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        alt = exe.with_name("python.exe")
        if alt.exists():
            return str(alt)
    return str(exe)


def _safe_non_usb_list() -> list[str]:
    """Lists only TCPIP and serial resources (avoids triggering NI-VISA USB lockups)."""
    found = []
    try:
        rm = _get_rm()
    except Exception:
        return found
    for pat in ("TCPIP?*::INSTR", "ASRL?*::INSTR"):
        try:
            for item in rm.list_resources(pat):
                if item not in found:
                    found.append(item)
        except Exception:
            pass
    return found


def _bounded_usb_list(timeout_s: float = 3.0):
    """Runs VISA list_resources() inside an isolated subprocess.

    Prevents NI-VISA USBTMC hangs in the main process; falls back to TCPIP/ASRL on timeout.
    """
    with _usb_scan_lock:
        if not getattr(sys, "frozen", False):
            kw = {"capture_output": True, "text": True, "timeout": timeout_s}
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kw["creationflags"] = subprocess.CREATE_NO_WINDOW
            try:
                p = subprocess.run(
                    [
                        _python_exe_for_probe(),
                        "-c",
                        "import json, pyvisa; print(json.dumps(list(pyvisa.ResourceManager().list_resources())))",
                    ],
                    **kw,
                )
                if p.returncode == 0 and p.stdout and p.stdout.strip():
                    parsed = json.loads(p.stdout.strip())
                    if isinstance(parsed, list):
                        return [str(x) for x in parsed if isinstance(x, str)]
            except Exception:
                pass
            return _safe_non_usb_list()

        box = []
        try:
            rm = _get_rm()
        except Exception:
            return box

        def _run():
            try:
                box.extend(rm.list_resources())
            except Exception:
                pass

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout_s)
        return list(box) if box else _safe_non_usb_list()


class VisaDevice:
    """Common VISA transport class (USB + Ethernet/LAN VXI-11 & Socket)."""

    def __init__(self):
        self.rm = None
        self.instr = None
        self._lock = threading.RLock()
        self._resource = None
        self.last_error = ""
        self.idn = ""
        self.model_name = ""

    @staticmethod
    def list_devices_with_info(include_lan: bool = True, saved_resources=None, usb_timeout: float = 3.0):
        """Returns (resource_name, idn_hint) pairs (USB + discovered LAN)."""
        items = []
        seen_res = set()
        seen_ips = set()

        for r in _bounded_usb_list(timeout_s=usb_timeout):
            if "INSTR" in r or "SOCKET" in r:
                norm = normalize_resource(r)
                if norm not in seen_res:
                    seen_res.add(norm)
                    ip = extract_ip(norm)
                    if ip:
                        seen_ips.add(ip)
                    items.append((norm, ""))

        if include_lan:
            for res, idn in discover_lan_devices(saved_resources=saved_resources):
                ip = extract_ip(res)
                if res in seen_res or (ip and ip in seen_ips):
                    if idn:
                        items = [
                            (r, idn if (r == res or (ip and extract_ip(r) == ip)) else hint)
                            for r, hint in items
                        ]
                    continue
                seen_res.add(res)
                if ip:
                    seen_ips.add(ip)
                items.append((res, idn))
        return items

    @staticmethod
    def list_devices(include_lan: bool = True):
        return [r for r, _ in VisaDevice.list_devices_with_info(include_lan=include_lan)]

    def connect(self, resource_name: str) -> bool:
        self.last_error = ""
        resource_name = normalize_resource(resource_name)
        if not resource_name:
            self.last_error = "Invalid resource address"
            return False

        with self._lock:
            if self._resource == resource_name and self.instr is not None:
                return True

            if self.instr is not None or self._resource:
                self.disconnect()

            with _registry_lock:
                holder = _OPEN_PORTS.get(resource_name)
                if holder is not None and holder is not self:
                    self.last_error = (
                        "This resource is already open by another device "
                        "(disconnect it there first)"
                    )
                    return False
                _OPEN_PORTS[resource_name] = self

            try:
                self.rm = _get_rm()
                try:
                    self.instr = self.rm.open_resource(resource_name, open_timeout=3000)
                except Exception:
                    if resource_name.upper().startswith("TCPIP"):
                        time.sleep(0.2)
                        self.instr = self.rm.open_resource(resource_name, open_timeout=3000)
                    else:
                        raise
                self.instr.timeout = 5000
                self.instr.chunk_size = 10 * 1024 * 1024
                if resource_name.upper().endswith("::SOCKET"):
                    self.instr.read_termination = "\n"
                    self.instr.write_termination = "\n"
                self._resource = resource_name
                self.idn = self.query("*IDN?")
                if self.idn:
                    parts = [p.strip() for p in self.idn.split(",") if p.strip()]
                    if len(parts) >= 2:
                        brand = "Rigol" if "RIGOL" in parts[0].upper() else parts[0]
                        self.model_name = f"{brand} {parts[1]}"
                return True
            except Exception as e:
                if self.instr is not None:
                    try:
                        self.instr.close()
                    except Exception:
                        pass
                    self.instr = None
                self.rm = None
                self._resource = None
                with _registry_lock:
                    if _OPEN_PORTS.get(resource_name) is self:
                        _OPEN_PORTS.pop(resource_name, None)
                self.last_error = f"Connection failed: {e}"
                return False

    def _reopen(self) -> bool:
        with self._lock:
            res = self._resource
            if not res:
                return False
            try:
                self.disconnect()
                if not self.connect(res):
                    return False
                _safe_clear(self.instr, res)
                return True
            except Exception:
                return False

    def disconnect(self):
        with self._lock:
            res = self._resource
            self._resource = None
            if res:
                with _registry_lock:
                    if _OPEN_PORTS.get(res) is self:
                        _OPEN_PORTS.pop(res, None)
            if self.instr is not None:
                _safe_clear(self.instr, res or "")
                try:
                    self.instr.close()
                except Exception:
                    pass
                self.instr = None
            self.rm = None
            self.idn = ""
            self.model_name = ""

    @property
    def is_connected(self) -> bool:
        return self.instr is not None

    @property
    def resource_name(self) -> str:
        return self._resource or ""

    def write(self, command: str):
        with self._lock:
            if self.instr is None:
                raise ConnectionError("Device not connected")
            try:
                self.instr.write(command)
                return
            except Exception:
                pass
            if self._reopen():
                self.instr.write(command)
                return
            raise ConnectionError(self.last_error or f"Write error: {command}")

    def write_raw(self, data: bytes):
        with self._lock:
            if self.instr is None:
                raise ConnectionError("Device not connected")
            try:
                self.instr.write_raw(data)
                return
            except Exception:
                pass
            if self._reopen():
                self.instr.write_raw(data)
                return
            raise ConnectionError(self.last_error or "Raw write error")

    def query(self, command: str) -> str:
        with self._lock:
            if self.instr is None:
                return ""
            try:
                return self.instr.query(command).strip()
            except Exception:
                pass
            if not _is_usb_resource(self._resource or ""):
                _safe_clear(self.instr, self._resource or "")
                try:
                    return self.instr.query(command).strip()
                except Exception:
                    pass
            if self._reopen():
                try:
                    return self.instr.query(command).strip()
                except Exception:
                    return ""
            return ""

    def query_binary(self, command: str, timeout: int = 10000) -> bytes:
        """Reads response as raw binary (screenshots, waveforms, etc.)."""
        with self._lock:
            if self.instr is None:
                return b""
            prev_timeout = self.instr.timeout
            try:
                self.instr.chunk_size = 10 * 1024 * 1024
                self.instr.timeout = timeout
                self.instr.write(command)
                return self.instr.read_raw()
            except Exception:
                pass
            finally:
                if self.instr is not None:
                    try:
                        self.instr.timeout = prev_timeout
                    except Exception:
                        pass

            if self._reopen():
                prev_timeout = self.instr.timeout
                try:
                    self.instr.chunk_size = 10 * 1024 * 1024
                    self.instr.timeout = timeout
                    self.instr.write(command)
                    return self.instr.read_raw()
                except Exception:
                    return b""
                finally:
                    if self.instr is not None:
                        try:
                            self.instr.timeout = prev_timeout
                        except Exception:
                            pass
            return b""

    def query_ieee_block(self, command: str, timeout: int = 10000) -> bytes:
        raw = self.query_binary(command, timeout=timeout)
        return parse_ieee_block(raw)
