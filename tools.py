"""Safe, read-only hardware inspection tools for the Linux Hardware Q&A Assistant.

Security model (the part that matters most)
-------------------------------------------
* The LLM never supplies a command, a flag, a path or any other string that
  reaches the operating system.  Every tool takes ZERO arguments.
* All external commands live in ``ALLOWED_COMMANDS`` (an immutable mapping of
  key -> hard-coded argv template).  ``_run`` is the single place that touches
  ``subprocess`` and it always uses an explicit argument list with
  ``shell=False``, a timeout, a scrubbed environment and ``stdin=DEVNULL``.
* ``dmidecode`` is the only command that may be wrapped in ``sudo`` and only
  as ``sudo -n`` (never prompts).  Privilege is *probed first*; if we are not
  privileged the command is not executed at all and a structured
  ``permission_denied`` result is returned so the LLM can say so honestly.
* Output is normalised into plain dictionaries.  Everything returned to the
  model passes through ``execute_tool`` which sanitises strings (device model
  names are untrusted data -> possible prompt injection) and adds
  human-readable sizes so the model does not have to do unit arithmetic.
* Missing tools / files degrade to /proc and /sys fallbacks, or to an explicit
  ``tool_missing`` / ``unavailable`` status - never to a guess.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

__all__ = [
    "ALLOWED_COMMANDS",
    "TOOL_FUNCTIONS",
    "TOOL_SPECS",
    "execute_tool",
    "get_cpu_info",
    "get_memory_info",
    "get_storage_info",
    "get_gpu_and_pci_info",
    "get_system_board_info",
    "get_privilege_level",
]

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Filesystem locations (module-level so tests can point them at tmp dirs)
# --------------------------------------------------------------------------- #
PROC_CPUINFO = Path("/proc/cpuinfo")
PROC_MEMINFO = Path("/proc/meminfo")
SYS_DMI_DIR = Path("/sys/devices/virtual/dmi/id")
SYS_DRM = Path("/sys/class/drm")
SYS_BLOCK = Path("/sys/block")

# --------------------------------------------------------------------------- #
# Command allow-list.  This is the ONLY source of executable argv templates.
# --------------------------------------------------------------------------- #
_NVIDIA_QUERY = (
    "--query-gpu=name,memory.total,memory.used,driver_version,"
    "temperature.gpu,utilization.gpu"
)

ALLOWED_COMMANDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "lscpu": ("lscpu", "-J"),
        "free": ("free", "-b"),
        # -b => sizes in bytes (numeric) so we never parse "476.9G" strings.
        "lsblk": ("lsblk", "-J", "-b", "-o", "NAME,SIZE,TYPE,TRAN,MODEL,ROTA"),
        "lspci": ("lspci", "-mm"),
        "nvidia_smi": ("nvidia-smi", _NVIDIA_QUERY, "--format=csv,noheader,nounits"),
        "lshw_memory": ("lshw", "-quiet", "-json", "-class", "memory"),
        "dmidecode_memory": ("dmidecode", "-t", "memory"),
        # Privilege probes (read-only, non-interactive).
        "sudo_probe": ("sudo", "-n", "true"),
        "sudo_probe_dmidecode": ("sudo", "-n", "-l", "dmidecode", "-t", "memory"),
    }
)

# Only these keys may ever be prefixed with `sudo -n`.
SUDO_ALLOWED_KEYS = frozenset({"dmidecode_memory"})

COMMAND_TIMEOUT_S = 15
_SAFE_ENV = MappingProxyType(
    {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C", "LANG": "C"}
)
# Unprivileged users on Debian-like distros often lack */sbin in PATH.
_EXTRA_SEARCH_DIRS = ("/usr/local/sbin", "/usr/sbin", "/sbin")

_PERMISSION_MARKERS = (
    "permission denied",
    "must be root",
    "operation not permitted",
    "a password is required",
    "may not run sudo",
    "not allowed to execute",
    "not allowed to run",
    "/dev/mem",
)

DMIDECODE_HOWTO = (
    "Run the assistant as root (sudo python cli.py), or add a scoped sudoers rule "
    "'<user> ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory' (see README)."
)


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    # None | not_allowed | tool_missing | permission_denied | timeout | failed
    error: str | None = None


def _which(name: str) -> str | None:
    """shutil.which with a fallback to sbin directories for unprivileged users."""
    found = shutil.which(name)
    if found:
        return found
    return shutil.which(name, path=os.pathsep.join(_EXTRA_SEARCH_DIRS))


def _looks_like_permission_problem(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _PERMISSION_MARKERS)


def _run(key: str, *, via_sudo: bool = False) -> CommandResult:
    """Run one allow-listed command.  The ONLY function that calls subprocess.

    ``key`` is looked up in ``ALLOWED_COMMANDS``; anything else is rejected.
    No part of the argv can be influenced by LLM output.
    """
    template = ALLOWED_COMMANDS.get(key)
    if template is None:
        return CommandResult(False, error="not_allowed", stderr=f"command key {key!r} is not allow-listed")
    if via_sudo and key not in SUDO_ALLOWED_KEYS:
        return CommandResult(False, error="not_allowed", stderr=f"{key!r} may not be run via sudo")

    exe = _which(template[0])
    if exe is None:
        return CommandResult(False, error="tool_missing", stderr=f"{template[0]} is not installed")

    argv = [exe, *template[1:]]
    if via_sudo:
        sudo = _which("sudo")
        if sudo is None:
            return CommandResult(False, error="tool_missing", stderr="sudo is not installed")
        argv = [sudo, "-n", *argv]  # -n: never prompt for a password

    try:
        proc = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
            env=dict(_SAFE_ENV),
        )
    except FileNotFoundError:
        return CommandResult(False, error="tool_missing", stderr=f"{template[0]} not found")
    except PermissionError as exc:
        return CommandResult(False, error="permission_denied", stderr=str(exc))
    except subprocess.TimeoutExpired:
        return CommandResult(False, error="timeout", stderr=f"timed out after {COMMAND_TIMEOUT_S}s")
    except OSError as exc:
        return CommandResult(False, error="failed", stderr=str(exc))

    stdout, stderr = proc.stdout or "", proc.stderr or ""
    if proc.returncode != 0:
        error = "permission_denied" if _looks_like_permission_problem(stderr + stdout) else "failed"
        return CommandResult(False, stdout, stderr, proc.returncode, error)
    return CommandResult(True, stdout, stderr, 0, None)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _read_text_ex(path: Path) -> tuple[str | None, str | None]:
    """Return (text, error) where error in {None, missing, permission_denied, error}."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace"), None
    except FileNotFoundError:
        return None, "missing"
    except PermissionError:
        return None, "permission_denied"
    except (OSError, ValueError):
        return None, "error"


def _read_text(path: Path) -> str | None:
    return _read_text_ex(path)[0]


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        match = re.match(r"\s*(\d+)", value)
        if match:
            return int(match.group(1))
    return None


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.match(r"\s*(\d+(?:\.\d+)?)", value)
        if match:
            return float(match.group(1))
    return None


def _to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes"}:
            return True
        if lowered in {"0", "false", "no"}:
            return False
    return None


_SIZE_SUFFIX = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4, "p": 1024**5}


def _parse_size_string(value: Any) -> int | None:
    """Parse ints, numeric strings and lsblk-style '476.9G' strings to bytes."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([KMGTP]?)i?B?\s*$", value, re.IGNORECASE)
        if match:
            return int(float(match.group(1)) * _SIZE_SUFFIX[match.group(2).lower()])
    return None


def _human_bytes(n: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    value, idx = float(n), 0
    while value >= 1024 and idx < len(units) - 1:
        value /= 1024
        idx += 1
    return f"{int(value)} B" if idx == 0 else f"{value:.1f} {units[idx]}"


def _human_decimal(n: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB", "PB")
    value, idx = float(n), 0
    while value >= 1000 and idx < len(units) - 1:
        value /= 1000
        idx += 1
    return f"{int(value)} B" if idx == 0 else f"{value:.1f} {units[idx]}"


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_MAX_STRING_LEN = 500


def _sanitize_str(value: str) -> str:
    """Strip control chars/newlines and cap length (device strings are untrusted)."""
    return " ".join(_CONTROL_CHARS.sub(" ", value).split())[:_MAX_STRING_LEN]


def _finalize(obj: Any) -> Any:
    """Sanitise strings and add ``*_human`` companions for every ``*_bytes`` int."""
    if isinstance(obj, str):
        return _sanitize_str(obj)
    if isinstance(obj, (list, tuple)):
        return [_finalize(item) for item in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            key = _sanitize_str(str(key))
            out[key] = _finalize(value)
            if key.endswith("_bytes") and isinstance(value, int) and not isinstance(value, bool):
                out[key[: -len("_bytes")] + "_human"] = _human_bytes(value)
        return out
    return obj


# --------------------------------------------------------------------------- #
# Privilege detection
# --------------------------------------------------------------------------- #
def get_privilege_level() -> str:
    """Return one of: root | sudo_passwordless | sudo_scoped | unprivileged.

    * ``os.geteuid() == 0``           -> root
    * ``sudo -n true`` succeeds        -> passwordless sudo for everything
    * ``sudo -n -l dmidecode -t memory`` succeeds -> a *scoped* sudoers rule
      (``sudo -n true`` fails for these, so a second probe avoids false negatives)
    Nothing here ever prompts for a password.
    """
    if os.geteuid() == 0:
        return "root"
    if _run("sudo_probe").ok:
        return "sudo_passwordless"
    if _run("sudo_probe_dmidecode").ok:
        return "sudo_scoped"
    return "unprivileged"


# --------------------------------------------------------------------------- #
# CPU
# --------------------------------------------------------------------------- #
_NOTABLE_CPU_FLAGS = ("sse4_2", "avx", "avx2", "avx512f", "fma", "aes", "vmx", "svm", "sha_ni")


def _flatten_lscpu(entries: Any, out: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {} if out is None else out
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        field = str(entry.get("field", "")).strip().rstrip(":").strip()
        if field:
            out.setdefault(field, entry.get("data"))
        _flatten_lscpu(entry.get("children"), out)
    return out


def _cpu_from_lscpu(stdout: str) -> dict[str, Any] | None:
    try:
        data = json.loads(stdout)
        fields = _flatten_lscpu(data.get("lscpu", []))
    except (ValueError, AttributeError):
        return None
    if not fields:
        return None

    sockets = _to_int(fields.get("Socket(s)"))
    cores_per_socket = _to_int(fields.get("Core(s) per socket"))
    flags = set(str(fields.get("Flags") or fields.get("Features") or "").split())
    virtualization = fields.get("Virtualization")
    if not virtualization:
        virtualization = "VT-x" if "vmx" in flags else "AMD-V" if "svm" in flags else None

    return {
        "source": "lscpu -J",
        "model_name": fields.get("Model name"),
        "vendor_id": fields.get("Vendor ID"),
        "architecture": fields.get("Architecture"),
        "sockets": sockets,
        "cores_per_socket": cores_per_socket,
        "physical_cores": sockets * cores_per_socket if sockets and cores_per_socket else None,
        "threads_per_core": _to_int(fields.get("Thread(s) per core")),
        "logical_cpus": _to_int(fields.get("CPU(s)")),
        "max_mhz": _to_float(fields.get("CPU max MHz")),
        "min_mhz": _to_float(fields.get("CPU min MHz")),
        "caches": {
            k: fields.get(k) for k in ("L1d cache", "L1i cache", "L2 cache", "L3 cache") if fields.get(k)
        },
        "virtualization": virtualization,
        "notable_flags": [f for f in _NOTABLE_CPU_FLAGS if f in flags],
    }


def _cpu_from_proc(text: str) -> dict[str, Any] | None:
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    processors: list[dict[str, str]] = []
    for block in blocks:
        fields: dict[str, str] = {}
        for line in block.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                fields.setdefault(key.strip(), value.strip())
        if "processor" in fields:
            processors.append(fields)
    if not processors:
        return None

    first = processors[0]
    phys_ids = {p.get("physical id") for p in processors if p.get("physical id") is not None}
    core_pairs = {
        (p.get("physical id"), p.get("core id")) for p in processors if p.get("core id") is not None
    }
    flags = set((first.get("flags") or first.get("Features") or "").split())
    return {
        "source": "/proc/cpuinfo (fallback; lscpu unavailable)",
        "model_name": first.get("model name") or first.get("Model") or first.get("cpu model") or first.get("Hardware"),
        "vendor_id": first.get("vendor_id"),
        "architecture": None,
        "sockets": len(phys_ids) or None,
        "cores_per_socket": None,
        "physical_cores": len(core_pairs) or None,
        "threads_per_core": None,
        "logical_cpus": len(processors),
        "max_mhz": None,
        "min_mhz": None,
        "current_mhz_sample": _to_float(first.get("cpu MHz")),
        "caches": {"cache_size": first["cache size"]} if first.get("cache size") else {},
        "virtualization": "VT-x" if "vmx" in flags else "AMD-V" if "svm" in flags else None,
        "notable_flags": [f for f in _NOTABLE_CPU_FLAGS if f in flags],
    }


def get_cpu_info() -> dict[str, Any]:
    """CPU model, topology, frequency, caches. Uses ``lscpu -J``; falls back to /proc/cpuinfo."""
    notes: list[str] = []
    result = _run("lscpu")
    if result.ok:
        parsed = _cpu_from_lscpu(result.stdout)
        if parsed:
            return {"tool": "get_cpu_info", "permission_denied": False, **parsed, "notes": notes}
        notes.append("lscpu output could not be parsed; used /proc/cpuinfo instead.")
    else:
        notes.append(f"lscpu unavailable ({result.error}); used /proc/cpuinfo instead.")

    text = _read_text(PROC_CPUINFO)
    parsed = _cpu_from_proc(text) if text else None
    if parsed is None:
        return {
            "tool": "get_cpu_info",
            "status": "unavailable",
            "permission_denied": False,
            "notes": notes + ["Neither lscpu nor /proc/cpuinfo could be read."],
        }
    return {"tool": "get_cpu_info", "permission_denied": False, **parsed, "notes": notes}


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
def _parse_free(text: str) -> dict[str, int] | None:
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        label = parts[0].rstrip(":").lower()
        nums = [_to_int(p) for p in parts[1:]]
        if any(n is None for n in nums):
            continue
        if label == "mem" and len(nums) >= 5:
            out.update(total=nums[0], used=nums[1], free=nums[2], shared=nums[3], buff_cache=nums[4])
            if len(nums) >= 6:
                out["available"] = nums[5]
        elif label == "swap" and len(nums) >= 2:
            out.update(swap_total=nums[0], swap_used=nums[1])
    return out if "total" in out else None


def _parse_meminfo(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"^([^:]+):\s+(\d+)\s*(kB)?", line)
        if match:
            out[match.group(1)] = int(match.group(2)) * (1024 if match.group(3) else 1)
    return out


def _memory_usage() -> dict[str, Any] | None:
    free_res = _run("free")
    free = _parse_free(free_res.stdout) if free_res.ok else None
    meminfo_text = _read_text(PROC_MEMINFO)
    info = _parse_meminfo(meminfo_text) if meminfo_text else {}
    if free is None and not info:
        return None

    def pick(free_key: str, info_value: int | None) -> int | None:
        return free.get(free_key) if free and free_key in free else info_value

    total = pick("total", info.get("MemTotal"))
    available = pick("available", info.get("MemAvailable"))
    buff_cache = pick(
        "buff_cache",
        (info["Buffers"] + info["Cached"] + info.get("SReclaimable", 0))
        if "Buffers" in info and "Cached" in info
        else None,
    )
    used = pick("used", (total - available) if total is not None and available is not None else None)
    swap_total = pick("swap_total", info.get("SwapTotal"))
    swap_used = pick(
        "swap_used",
        (info["SwapTotal"] - info["SwapFree"]) if "SwapTotal" in info and "SwapFree" in info else None,
    )
    in_use_pct = (
        round(100.0 * (total - available) / total, 1) if total and available is not None else None
    )
    return {
        "source": " + ".join(s for s, present in (("free -b", free), ("/proc/meminfo", info)) if present),
        "total_bytes": total,
        "used_bytes": used,
        "free_bytes": pick("free", info.get("MemFree")),
        "available_bytes": available,
        "shared_bytes": pick("shared", info.get("Shmem")),
        "buff_cache_bytes": buff_cache,
        "swap_total_bytes": swap_total,
        "swap_used_bytes": swap_used,
        "in_use_percent_excluding_reclaimable": in_use_pct,
    }


def _parse_dmi_size(value: str | None) -> int | None:
    """dmidecode sizes ('8192 MB', '16 GB') are binary units."""
    if not value:
        return None
    match = re.match(r"^\s*(\d+)\s*(B|kB|MB|GB|TB)\b", value, re.IGNORECASE)
    if not match:
        return None
    mult = {"b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3, "tb": 1024**4}[match.group(2).lower()]
    return int(match.group(1)) * mult


def _parse_dmidecode_memory(text: str) -> dict[str, Any] | None:
    arrays: list[dict[str, Any]] = []
    devices: list[dict[str, Any]] = []
    for block in re.split(r"\n\s*\n", text):
        stripped = [line.strip() for line in block.splitlines()]
        if "Physical Memory Array" in stripped:
            kind = "array"
        elif "Memory Device" in stripped:
            kind = "device"
        else:
            continue
        fields: dict[str, str] = {}
        for line in stripped:
            key, sep, value = line.partition(":")
            if sep:
                fields[key.strip()] = value.strip()
        if kind == "array":
            arrays.append(
                {
                    "use": fields.get("Use", "System Memory"),
                    "max_bytes": _parse_dmi_size(fields.get("Maximum Capacity")),
                    "slots": _to_int(fields.get("Number Of Devices")),
                }
            )
        else:
            size = _parse_dmi_size(fields.get("Size"))
            devices.append(
                {
                    "locator": fields.get("Locator"),
                    "size_bytes": size or 0,
                    "installed": bool(size and size > 0),
                    "type": fields.get("Type"),
                    "form_factor": fields.get("Form Factor"),
                    "speed_mts": _to_int(fields.get("Speed")),
                    "configured_speed_mts": _to_int(
                        fields.get("Configured Memory Speed") or fields.get("Configured Clock Speed")
                    ),
                    "manufacturer": fields.get("Manufacturer"),
                    "part_number": fields.get("Part Number"),
                }
            )
    if not arrays and not devices:
        return None

    system_arrays = [a for a in arrays if str(a["use"]).lower() == "system memory"]
    maxima = [a["max_bytes"] for a in system_arrays if a["max_bytes"] is not None]
    array_slots = [a["slots"] for a in system_arrays if a["slots"] is not None]
    total_slots = len(devices) if devices else (sum(array_slots) if array_slots else None)
    modules = [d for d in devices if d["installed"]]
    installed_total = sum(d["size_bytes"] for d in modules)
    max_capacity = sum(maxima) if maxima else None
    return {
        "total_slots": total_slots,
        "occupied_slots": len(modules),
        "empty_slots": (total_slots - len(modules)) if total_slots is not None else None,
        "max_supported_capacity_bytes": max_capacity,
        "installed_total_bytes": installed_total,
        "upgrade_headroom_bytes": max(max_capacity - installed_total, 0) if max_capacity is not None else None,
        "installed_modules": [
            {k: v for k, v in d.items() if k != "installed"} for d in modules
        ],
    }


def _lshw_nodes(node: Any):
    if isinstance(node, list):
        for item in node:
            yield from _lshw_nodes(item)
    elif isinstance(node, dict):
        yield node
        yield from _lshw_nodes(node.get("children"))


def _parse_lshw_memory(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except ValueError:
        try:  # some lshw versions print comma-separated objects without brackets
            data = json.loads("[" + text.strip().rstrip(",") + "]")
        except ValueError:
            return None
    banks = [n for n in _lshw_nodes(data) if str(n.get("id", "")).startswith("bank")]
    if not banks:
        return None
    modules = []
    for bank in banks:
        size = _to_int(bank.get("size"))
        if size and size > 0:
            modules.append(
                {
                    "locator": bank.get("slot") or bank.get("id"),
                    "size_bytes": size,
                    "description": bank.get("description"),
                    "clock_hz": _to_int(bank.get("clock")),
                }
            )
    return {
        "source": "lshw -class memory (unprivileged, partial)",
        "total_slots": len(banks),
        "occupied_slots": len(modules),
        "installed_modules": modules,
        "max_supported_capacity_bytes": None,
        "caveat": "lshw without root exposes limited SMBIOS data; max supported capacity is NOT available.",
    }


def _machine_model() -> str | None:
    vendor = _read_text(SYS_DMI_DIR / "sys_vendor")
    product = _read_text(SYS_DMI_DIR / "product_name")
    parts = [p.strip() for p in (vendor, product) if p and p.strip()]
    return " ".join(parts) if parts else None


def _try_dmidecode() -> dict[str, Any]:
    """Run dmidecode only when privileged. Always returns a structured status."""
    unavailable = ["total_slots", "occupied_slots", "max_supported_capacity_bytes", "installed_modules"]

    if _which("dmidecode") is None:
        return {
            "status": "tool_missing",
            "source": None,
            "privilege": None,
            "unavailable_fields": unavailable,
            "how_to_enable": "Install dmidecode (apt/dnf/pacman install dmidecode) and run with sufficient privileges.",
        }

    level = get_privilege_level()
    if level == "unprivileged":
        return {
            "status": "permission_denied",
            "source": None,
            "privilege": level,
            "unavailable_fields": unavailable,
            "how_to_enable": DMIDECODE_HOWTO,
        }

    result = _run("dmidecode_memory", via_sudo=(level != "root"))
    if not result.ok:
        return {
            "status": "permission_denied" if result.error == "permission_denied" else "error",
            "source": None,
            "privilege": level,
            "error": result.error,
            "detail": result.stderr.strip()[:200],
            "unavailable_fields": unavailable,
            "how_to_enable": DMIDECODE_HOWTO if result.error == "permission_denied" else None,
        }

    parsed = _parse_dmidecode_memory(result.stdout)
    if parsed is None:
        # Older dmidecode exits 0 but prints nothing useful when it cannot read the tables.
        denied = _looks_like_permission_problem(result.stderr)
        return {
            "status": "permission_denied" if denied else "no_data",
            "source": "dmidecode",
            "privilege": level,
            "unavailable_fields": unavailable,
            "how_to_enable": DMIDECODE_HOWTO if denied else None,
            "detail": None if denied else "Firmware exposed no SMBIOS memory records (common in VMs/containers).",
        }
    return {
        "status": "ok",
        "source": "dmidecode -t memory",
        "privilege": level,
        **parsed,
        "caveat": (
            "Slot counts and maximum capacity come from firmware (SMBIOS) and can be inaccurate on "
            "some laptops. This does not prove the RAM is upgradeable or which modules are compatible."
        ),
    }


def get_memory_info() -> dict[str, Any]:
    """Live RAM usage (free -b + /proc/meminfo) and physical layout (dmidecode, only if privileged)."""
    usage = _memory_usage()
    physical = _try_dmidecode()

    if physical["status"] != "ok":
        # Best-effort unprivileged fallback; clearly labelled as partial.
        lshw = _run("lshw_memory")
        fallback = _parse_lshw_memory(lshw.stdout) if lshw.ok else None
        if fallback:
            physical["fallback_partial"] = fallback
        model = _machine_model()
        if model:
            physical["machine_model"] = model

    return {
        "tool": "get_memory_info",
        "usage": usage if usage else {"status": "unavailable"},
        "physical_memory": physical,
        "permission_denied": physical["status"] == "permission_denied",
    }


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
_IGNORED_BLOCK_PREFIXES = ("loop", "ram", "zram", "dm-", "sr", "fd", "nbd", "md")
_TRANSPORT_LABELS = {
    "nvme": "NVMe",
    "sata": "SATA",
    "ata": "ATA",
    "sas": "SAS",
    "usb": "USB",
    "scsi": "SCSI",
    "iscsi": "iSCSI",
    "fc": "Fibre Channel",
    "mmc": "MMC",
}


def _classify_media(name: str, tran: str | None, rota: bool | None) -> tuple[str, str]:
    """Return (media_type, interface). NVMe is always flash."""
    if tran == "nvme" or name.startswith("nvme"):
        return "SSD", "NVMe"
    if name.startswith("mmcblk"):
        return "Flash (eMMC/SD)", "MMC"
    interface = _TRANSPORT_LABELS.get(tran or "", tran.upper() if tran else "unknown")
    if rota is True:
        return "HDD", interface
    if rota is False:
        return "SSD", interface
    return "unknown", interface


def _storage_entry(name: str, model: Any, size: int | None, tran: str | None, rota: bool | None,
                   partitions: list[dict[str, Any]]) -> dict[str, Any]:
    media, interface = _classify_media(name, tran, rota)
    return {
        "name": name,
        "model": (str(model).strip() if model else None),
        "size_bytes": size,
        "size_decimal": _human_decimal(size) if size else None,
        "transport": tran,
        "interface": interface,
        "rotational": rota,
        "media_type": media,
        "partitions": partitions,
    }


def _storage_from_lsblk(stdout: str) -> list[dict[str, Any]] | None:
    try:
        data = json.loads(stdout)
        devices = data["blockdevices"]
    except (ValueError, KeyError, TypeError):
        return None
    out = []
    for dev in devices:
        if not isinstance(dev, dict) or dev.get("type") != "disk":
            continue
        name = str(dev.get("name", ""))
        if not name or name.startswith(_IGNORED_BLOCK_PREFIXES):
            continue
        tran = str(dev["tran"]).lower() if dev.get("tran") else None
        partitions = [
            {"name": c.get("name"), "size_bytes": _parse_size_string(c.get("size"))}
            for c in (dev.get("children") or [])
            if isinstance(c, dict) and c.get("type") == "part"
        ]
        out.append(
            _storage_entry(name, dev.get("model"), _parse_size_string(dev.get("size")), tran,
                           _to_bool(dev.get("rota")), partitions)
        )
    return out


def _infer_transport_from_sysfs(name: str) -> str | None:
    if name.startswith("nvme"):
        return "nvme"
    try:
        real = os.path.realpath(SYS_BLOCK / name)
    except OSError:
        return None
    if "/usb" in real:
        return "usb"
    if "/ata" in real:
        return "sata"
    return None


def _storage_from_sysfs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        entries = sorted(Path(SYS_BLOCK).iterdir())
    except OSError:
        return out
    for entry in entries:
        name = entry.name
        if name.startswith(_IGNORED_BLOCK_PREFIXES):
            continue
        sectors = _to_int(_read_text(entry / "size"))
        model = _read_text(entry / "device" / "model")
        rota = _to_bool((_read_text(entry / "queue" / "rotational") or "").strip())
        partitions = []
        try:
            for child in sorted(entry.iterdir()):
                if child.name.startswith(name) and (child / "partition").exists():
                    psec = _to_int(_read_text(child / "size"))
                    partitions.append({"name": child.name, "size_bytes": psec * 512 if psec else None})
        except OSError:
            pass
        out.append(
            _storage_entry(name, model, sectors * 512 if sectors else None,
                           _infer_transport_from_sysfs(name), rota, partitions)
        )
    return out


def get_storage_info() -> dict[str, Any]:
    """Physical disks with SSD/HDD and NVMe/SATA classification via ``lsblk -J``; /sys/block fallback."""
    notes = [
        "media_type is derived from the kernel 'rotational' flag; it can be unreliable for virtual "
        "disks and some USB bridges."
    ]
    result = _run("lsblk")
    devices = _storage_from_lsblk(result.stdout) if result.ok else None
    if devices is not None:
        return {"tool": "get_storage_info", "source": "lsblk -J", "permission_denied": False,
                "devices": devices, "notes": notes}

    notes.insert(0, f"lsblk unavailable or unparsable ({result.error or 'bad output'}); used /sys/block instead "
                    "(interface detection is less precise).")
    devices = _storage_from_sysfs()
    if not devices:
        return {"tool": "get_storage_info", "status": "unavailable", "permission_denied": False,
                "devices": [], "notes": notes + ["No block devices could be read."]}
    return {"tool": "get_storage_info", "source": "/sys/block (fallback)", "permission_denied": False,
            "devices": devices, "notes": notes}


# --------------------------------------------------------------------------- #
# GPU / PCI
# --------------------------------------------------------------------------- #
_GPU_CLASSES = {"vga compatible controller", "3d controller", "display controller"}
_PCI_VENDORS = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x1022": "AMD", "0x8086": "Intel", "0x1af4": "Red Hat (virtio)"}
_MAX_PCI_DEVICES = 60


def _parse_lspci_mm(text: str) -> list[dict[str, Any]]:
    devices = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            tokens = shlex.split(line)  # parsing only; nothing here is ever executed
        except ValueError:
            continue
        if len(tokens) < 4:
            continue
        slot, klass, vendor, device = tokens[:4]
        subsystem = [t for t in tokens[4:] if not re.match(r"^-[a-z]", t)]
        entry = {"slot": slot, "class": klass, "vendor": vendor, "device": device}
        if len(subsystem) >= 2:
            entry["subsystem"] = f"{subsystem[0]} {subsystem[1]}"
        devices.append(entry)
    return devices


def _parse_nvidia_smi(text: str) -> list[dict[str, Any]]:
    gpus = []
    for row in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(row) < 6:
            continue
        name, mem_total, mem_used, driver, temp, util = (c.strip() for c in row[:6])
        total, used = _to_int(mem_total), _to_int(mem_used)  # reported in MiB
        gpus.append(
            {
                "name": name,
                "vram_total_bytes": total * 1024**2 if total is not None else None,
                "vram_used_bytes": used * 1024**2 if used is not None else None,
                "driver_version": driver,
                "temperature_c": _to_int(temp),
                "utilization_percent": _to_int(util),
            }
        )
    return gpus


def _read_drm_cards() -> list[dict[str, Any]]:
    cards = []
    try:
        entries = sorted(Path(SYS_DRM).iterdir())
    except OSError:
        return cards
    for entry in entries:
        if not re.fullmatch(r"card\d+", entry.name):
            continue
        dev = entry / "device"
        vendor_id = (_read_text(dev / "vendor") or "").strip().lower() or None
        driver = None
        try:
            driver = os.path.basename(os.readlink(dev / "driver"))
        except OSError:
            pass
        vram = _to_int(_read_text(dev / "mem_info_vram_total"))
        cards.append(
            {
                "card": entry.name,
                "vendor": _PCI_VENDORS.get(vendor_id or "", vendor_id),
                "vendor_id": vendor_id,
                "device_id": (_read_text(dev / "device") or "").strip().lower() or None,
                "driver": driver,
                "vram_total_bytes": vram,
            }
        )
    return cards


def get_gpu_and_pci_info() -> dict[str, Any]:
    """GPUs and PCI devices: ``lspci -mm``, plus ``nvidia-smi`` and /sys/class/drm when present."""
    notes: list[str] = []
    lspci = _run("lspci")
    gpus: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    pci_count: int | None = None
    if lspci.ok:
        devices = _parse_lspci_mm(lspci.stdout)
        pci_count = len(devices)
        gpus = [d for d in devices if d["class"].lower() in _GPU_CLASSES]
        others = [d for d in devices if d["class"].lower() not in _GPU_CLASSES]
        if len(others) > _MAX_PCI_DEVICES:
            notes.append(f"PCI device list truncated to {_MAX_PCI_DEVICES} of {len(others)} non-GPU devices.")
            others = others[:_MAX_PCI_DEVICES]
    else:
        notes.append(f"lspci unavailable ({result_label(lspci)}); GPU detection relies on /sys/class/drm only "
                     "(install pciutils for full PCI info).")

    smi = _run("nvidia_smi")
    if smi.ok:
        nvidia: dict[str, Any] = {"status": "ok", "gpus": _parse_nvidia_smi(smi.stdout)}
    elif smi.error == "tool_missing":
        nvidia = {"status": "tool_missing",
                  "note": "nvidia-smi not found (expected if there is no NVIDIA proprietary driver)."}
    else:
        nvidia = {"status": smi.error or "failed", "detail": smi.stderr.strip()[:200]}

    drm = _read_drm_cards()
    if not lspci.ok and not drm and nvidia["status"] != "ok":
        return {"tool": "get_gpu_and_pci_info", "status": "unavailable", "permission_denied": False,
                "notes": notes + ["No GPU information source could be read."]}

    return {
        "tool": "get_gpu_and_pci_info",
        "permission_denied": False,
        "gpus_from_lspci": gpus,
        "nvidia_smi": nvidia,
        "drm_cards": drm,
        "pci_device_count": pci_count,
        "other_pci_devices": others,
        "notes": notes,
    }


def result_label(result: CommandResult) -> str:
    return result.error or "unknown error"


# --------------------------------------------------------------------------- #
# System board / BIOS (no root needed)
# --------------------------------------------------------------------------- #
_DMI_FILES = (
    ("sys_vendor", "system_vendor"),
    ("product_name", "product_name"),
    ("product_version", "product_version"),
    ("product_family", "product_family"),
    ("board_vendor", "board_vendor"),
    ("board_name", "board_name"),
    ("board_version", "board_version"),
    ("bios_vendor", "bios_vendor"),
    ("bios_version", "bios_version"),
    ("bios_date", "bios_date"),
)
_DMI_PLACEHOLDERS = {
    "", "none", "default string", "to be filled by o.e.m.", "system product name",
    "system manufacturer", "system version", "not specified", "unknown", "n/a",
}
_CHASSIS_TYPES = {
    "3": "Desktop", "4": "Low Profile Desktop", "7": "Tower", "8": "Portable", "9": "Laptop",
    "10": "Notebook", "11": "Handheld", "13": "All-in-One", "14": "Sub Notebook",
    "30": "Tablet", "31": "Convertible", "32": "Detachable",
}


def get_system_board_info() -> dict[str, Any]:
    """Vendor, product, board and BIOS details from /sys/devices/virtual/dmi/id (no root needed).

    Serial numbers and UUIDs are deliberately NOT read: they are root-only and privacy sensitive.
    """
    if not Path(SYS_DMI_DIR).is_dir():
        return {
            "tool": "get_system_board_info",
            "status": "unavailable",
            "permission_denied": False,
            "notes": ["DMI data is not exposed on this system (typical for ARM boards, containers and some VMs)."],
        }

    info: dict[str, Any] = {}
    unavailable: list[str] = []
    permission_problem = False
    for filename, key in _DMI_FILES:
        text, err = _read_text_ex(Path(SYS_DMI_DIR) / filename)
        value = text.strip() if text else None
        if value is None or value.lower() in _DMI_PLACEHOLDERS:
            info[key] = None
            unavailable.append(key)
            permission_problem = permission_problem or err == "permission_denied"
        else:
            info[key] = value

    chassis_raw = (_read_text(Path(SYS_DMI_DIR) / "chassis_type") or "").strip()
    info["chassis_type"] = _CHASSIS_TYPES.get(chassis_raw, chassis_raw or None)

    notes = []
    if permission_problem:
        notes.append("Some DMI fields were not readable by the current user.")
    return {
        "tool": "get_system_board_info",
        "source": str(SYS_DMI_DIR),
        **info,
        "unavailable_fields": unavailable,
        "permission_denied": permission_problem,
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# Tool registry + executor (the only entry point the agent uses)
# --------------------------------------------------------------------------- #
TOOL_FUNCTIONS: Mapping[str, Callable[[], dict[str, Any]]] = MappingProxyType(
    {
        "get_cpu_info": get_cpu_info,
        "get_memory_info": get_memory_info,
        "get_storage_info": get_storage_info,
        "get_gpu_and_pci_info": get_gpu_and_pci_info,
        "get_system_board_info": get_system_board_info,
    }
)

_NO_PARAMS = {"type": "object", "properties": {}, "additionalProperties": False}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_cpu_info",
        "description": "CPU model, vendor, architecture, sockets, physical cores, logical CPUs/threads, "
                       "frequency, caches, virtualization support. Read-only; takes no arguments.",
        "parameters": _NO_PARAMS,
    },
    {
        "name": "get_memory_info",
        "description": "Current RAM/swap usage plus physical memory layout: total slots, occupied slots, "
                       "installed modules and maximum supported capacity. The physical layout needs root; "
                       "if unavailable the result says so (permission_denied / unavailable_fields). "
                       "Use for RAM usage, upgrade and 'can I add more RAM' questions. Takes no arguments.",
        "parameters": _NO_PARAMS,
    },
    {
        "name": "get_storage_info",
        "description": "Physical disks: model, size, SSD vs HDD, NVMe vs SATA/USB interface, partitions. "
                       "Takes no arguments.",
        "parameters": _NO_PARAMS,
    },
    {
        "name": "get_gpu_and_pci_info",
        "description": "GPUs (integrated and discrete), NVIDIA VRAM/driver when nvidia-smi exists, DRM cards, "
                       "and other PCI devices (network, audio, etc.). Takes no arguments.",
        "parameters": _NO_PARAMS,
    },
    {
        "name": "get_system_board_info",
        "description": "Laptop/system vendor, product name, motherboard and BIOS version/date, chassis type. "
                       "Takes no arguments.",
        "parameters": _NO_PARAMS,
    },
]


def execute_tool(name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate and run a tool by name. Never raises; always returns a JSON-serialisable dict.

    * Unknown tool names are rejected (no dynamic dispatch, no getattr).
    * Any supplied argument is rejected: the tools accept none, so there is no
      LLM-controlled input anywhere near a command line.
    """
    func = TOOL_FUNCTIONS.get(name) if isinstance(name, str) else None
    if func is None:
        return {
            "error": "unknown_tool",
            "message": "That tool does not exist. Use one of the available tools.",
            "available_tools": sorted(TOOL_FUNCTIONS),
        }
    if arguments:
        return {
            "error": "invalid_arguments",
            "tool": name,
            "message": "This tool takes no arguments. Call it again with an empty argument object.",
        }
    try:
        result = func()
    except Exception as exc:  # noqa: BLE001 - boundary: the agent loop must never crash on a tool
        log.exception("tool %s failed", name)
        return {"error": "tool_failed", "tool": name,
                "message": f"{type(exc).__name__} occurred while collecting this data."}
    result["collected_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return _finalize(result)
