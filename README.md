# Linux Hardware Q&A Assistant

A CLI chatbot that answers natural-language questions about **the machine it runs on**
("How much RAM do I have?" → "Can I add more?" → "And what about the GPU?") using
**LLM tool calling over a small set of safe, read-only, zero-argument Python tools**.

The design priorities, in order: **(1) the model can never make the host run anything it chose,
(2) the model only sees parsed, structured data, (3) missing privileges are reported honestly
instead of guessed around, (4) it runs on any mainstream distro, (5) it can run 100% locally.**

```
 you ──► cli.py ──► agent.py (HardwareAgent: history + tool loop)
                        │  neutral Message history, converted per provider
                        ▼
              Backend: Ollama (local) │ OpenAI │ Gemini
                        │ tool_call: name only, NO arguments
                        ▼
              tools.execute_tool(name)        ◄── validates name, rejects any argument,
                        │                         sanitises output, never raises
                        ▼
        get_cpu_info · get_memory_info · get_storage_info
        get_gpu_and_pci_info · get_system_board_info
                        │
                        ▼
              tools._run(KEY)  ◄── the ONLY subprocess call site
                        │         ALLOWED_COMMANDS[KEY] → argv list, shell=False
                        ▼
          lscpu -J · free -b · lsblk -J · lspci -mm · nvidia-smi · lshw · dmidecode (guarded)
          + fallbacks: /proc/cpuinfo · /proc/meminfo · /sys/block · /sys/class/drm · /sys/.../dmi/id
```

## Quick start

Requires Python 3.10+ (Linux only).

```bash
cd hw-assistant
python -m venv .venv && source .venv/bin/activate
pip install rich pytest            # rich is optional; add openai / google-genai only for cloud mode
cp .env.example .env               # then edit
python cli.py
```

### Option A — 100% local and private with Ollama (default)

No hardware data leaves the laptop and no extra Python packages are needed (the Ollama backend
uses only the standard library).

```bash
# 1. install Ollama: https://ollama.com/download
ollama pull llama3.1:8b            # any tool-calling model works: llama3.1/3.2, qwen2.5, qwen3
ollama serve                       # skip if it already runs as a service (listens on localhost:11434)

# 2. run the assistant
python cli.py                      # LLM_PROVIDER defaults to ollama
python cli.py --model qwen2.5:7b   # pick another local model
```

The startup banner and `/privacy` state where data goes. If `OLLAMA_HOST` points to a non-local
host the banner warns you, because then data *does* leave the machine.

### Option B — Cloud models

```bash
pip install openai                 # or: pip install google-genai
# .env
LLM_PROVIDER=gemini                # or openai
GEMINI_API_KEY=...                 # or OPENAI_API_KEY=...
python cli.py
```

Flags: `--provider`, `--model`, `--ollama-host`, `--once "question"` (non-interactive),
`--show-tool-output` (prints the JSON each tool returned — useful for demos).
Slash commands: `/help`, `/tools`, `/privacy`, `/reset`, `/exit`.

### Example session (illustrative)

```
you> Can I add more RAM?
  [Tool: get_memory_info]
  [Tool: get_system_board_info]
Your laptop has 2 memory slots, 1 occupied by a 16 GiB DDR4 SODIMM, so 1 slot is free. The firmware
reports a 64 GiB maximum (48 GiB headroom). This comes from SMBIOS and doesn't confirm which modules
are compatible - check the specification for the model name shown above.

you> And what about the GPU?
  [Tool: get_gpu_and_pci_info]
...
```

Without root, the same question yields: *"I can't determine the slot count or maximum capacity —
that requires reading SMBIOS via `dmidecode`, which needs root. Here's what I can tell you: …"*
plus the `how_to_enable` hint. It will not guess.

## Tools

All tools take **no arguments**, are read-only, return JSON-serialisable dicts, and add `*_human`
size strings so the model doesn't do unit conversions.

| Tool | Sources (in order) | Notes |
|---|---|---|
| `get_cpu_info` | `lscpu -J` → `/proc/cpuinfo` | Model, sockets/cores/threads, MHz, caches, virtualization, notable ISA flags (not the 100-flag wall). |
| `get_memory_info` | `free -b` + `/proc/meminfo` for live usage; `dmidecode -t memory` for slots / max capacity | Slot data only if privileged (see below). Unprivileged fallback: `lshw` (partial) + board model from DMI sysfs. |
| `get_storage_info` | `lsblk -J -b -o NAME,SIZE,TYPE,TRAN,MODEL,ROTA` → `/sys/block` | `TRAN=nvme` ⇒ NVMe SSD; `ROTA` ⇒ HDD vs SSD; loop/zram/dm devices skipped. |
| `get_gpu_and_pci_info` | `lspci -mm`, `nvidia-smi --query-gpu … csv`, `/sys/class/drm/card*` | Each source reported separately with its own status. PCI list capped to bound token usage. |
| `get_system_board_info` | `/sys/devices/virtual/dmi/id/*` | No root. Serials/UUIDs are deliberately never read. |

## Security, Permissions & Portability Design

### 1. How command injection is prevented

There is no point in the program where model-generated text becomes part of a command line.
Defence in depth:

| Layer | Mechanism |
|---|---|
| **No free-form input** | Every tool has an empty parameter schema. `execute_tool` *rejects any supplied argument* (`invalid_arguments`) and any tool name not in the registry (`unknown_tool`) — no `getattr`, no dynamic dispatch. |
| **Strict allow-list** | `tools.ALLOWED_COMMANDS` is an immutable `MappingProxyType` of `key → hard-coded argv tuple`. `_run(key)` is the only function that calls `subprocess`, and it refuses unknown keys. |
| **`shell=False`, argv lists** | Always `subprocess.run([exe, *fixed_args], shell=False, …)`. Metacharacters have no meaning because no shell exists. |
| **Hardening of the call** | 15 s timeout, `stdin=DEVNULL`, scrubbed environment (`PATH`, `LC_ALL=C` only — also stabilises parser output), `check=False`, all `OSError`/timeout cases mapped to structured errors. |
| **Constrained `sudo`** | Only the `dmidecode_memory` key may be wrapped, only as `sudo -n <abs path> -t memory` (non-interactive). Enforced in `_run` via `SUDO_ALLOWED_KEYS`. |
| **Output is data, not instructions** | Device strings (disk models, PCI names) are attacker-influenceable. `execute_tool` strips control characters/newlines and caps string length; the system prompt tells the model to treat tool output as untrusted data. |
| **Fail-safe boundary** | `execute_tool` never raises; exceptions become `{"error": "tool_failed"}` with no internals leaked. |
| **Tested** | `test_tools.py` asserts `shell is False`, list-typed argv, allow-list rejection, immutability, rejection of arguments/odd tool names, and that the fake `subprocess.run` raises on *any* unscripted command. |

Parsing note: `shlex.split` is used on `lspci -mm` *output* purely as a tokenizer; nothing parsed is ever executed.

### 2. Privilege separation for `dmidecode`

`dmidecode -t memory` needs root to read SMBIOS tables. The assistant **never blindly calls `sudo`**:

```
os.geteuid() == 0                     → "root": run dmidecode directly
`sudo -n true` succeeds               → "sudo_passwordless": run `sudo -n dmidecode -t memory`
`sudo -n -l dmidecode -t memory` ok   → "sudo_scoped": same, via a narrow sudoers rule
otherwise                             → "unprivileged": dmidecode is NOT executed
```

(`sudo -n true` gives a false negative for a rule scoped to dmidecode only, hence the second probe.
Both probes are non-interactive; note that a failed probe may still be logged by `sudo`'s audit log.)

When unprivileged, `get_memory_info` returns a structured result rather than silence:

```json
{"permission_denied": true,
 "physical_memory": {"status": "permission_denied", "privilege": "unprivileged",
   "unavailable_fields": ["total_slots", "occupied_slots", "max_supported_capacity_bytes", "installed_modules"],
   "how_to_enable": "Run the assistant as root … or add a scoped sudoers rule …",
   "machine_model": "Dell Inc. XPS 13 9370",
   "fallback_partial": {"source": "lshw …", "total_slots": 2, "occupied_slots": 1}}}
```

The system prompt requires the model to say what it doesn't know, name the missing permission,
and relay `how_to_enable`. Partial fallback data is labelled partial.

**Your options, from least to most privileged:**

1. **Run unprivileged (default, recommended for a demo).** Everything works except slot count /
   max capacity. Safest: the process never gains privilege.
2. **Scoped sudoers rule (recommended for full answers).** Allow exactly one command with exact arguments:
   ```bash
   command -v dmidecode             # use this path below (e.g. /usr/sbin/dmidecode)
   echo 'alice ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory' | sudo tee /etc/sudoers.d/hw-assistant
   sudo chmod 440 /etc/sudoers.d/hw-assistant && sudo visudo -c
   ```
   **Do not** write `NOPASSWD: /usr/sbin/dmidecode` without arguments: `dmidecode --dump-file` /
   `--dump-bin` can write files as root, which is a privilege-escalation primitive. Pinning the
   arguments makes sudo reject anything else.
3. **Run the whole assistant as root (`sudo python cli.py`).** Works, but widest blast radius. The
   allow-list and zero-argument tools still limit what can execute, but prefer option 2.

### 3. Anti-hallucination

* System prompt: answer **only** from tool output; say "I don't know" for missing/blocked data;
  name the missing permission; never guess compatibility or maximum capacity.
* Structured honesty flags in the data itself (`permission_denied`, `status`, `unavailable_fields`,
  `how_to_enable`) so the model doesn't have to infer absence from silence.
* Arithmetic is done in Python (`upgrade_headroom_bytes`, `*_human`, SSD/HDD classification), not by the LLM.
* Temperature 0 where the provider allows it.
* Follow-ups reuse static facts from earlier tool results but must re-call tools for live values.

### 4. Portability (Ubuntu, Fedora, Arch, …)

* Every external binary is resolved via `shutil.which` (plus `/usr/sbin`, `/sbin` for Debian users
  whose `PATH` lacks them). Missing → `tool_missing`, never a crash.
* Fallbacks: `lscpu`→`/proc/cpuinfo`; `free`→`/proc/meminfo`; `lsblk`→`/sys/block`;
  `lspci`/`nvidia-smi`→`/sys/class/drm`; board info is sysfs-only.
* Quirks handled: `lsblk` `rota` as bool or `"0"/"1"`, sizes as ints or numeric strings, lscpu nested
  `children`, older `dmidecode` exiting 0 with permission errors on stderr, `lshw` JSON without
  brackets, ARM/VM/container systems with no DMI.
* Optional packages: `pciutils` (`lspci`), `util-linux` (`lscpu`, `lsblk`), `dmidecode`, `lshw`.
  Debian/Ubuntu: `sudo apt install pciutils dmidecode lshw` · Fedora: `sudo dnf install pciutils dmidecode lshw` ·
  Arch: `sudo pacman -S pciutils dmidecode lshw`.

### 5. Privacy trade-offs: cloud API vs. local Ollama

| | Local (Ollama) | Cloud (OpenAI / Gemini) |
|---|---|---|
| What leaves the machine | **Nothing** (HTTP to `localhost`) | Your questions **and full tool output**: CPU/GPU/disk models, board vendor/model, BIOS version, RAM layout, partition sizes |
| Not collected either way | Serial numbers, UUIDs, MAC addresses, hostnames, IPs, file contents | same |
| Answer quality / tool-calling reliability | Depends on model size; small models may mis-call tools or ignore rules | Generally stronger |
| Speed / cost | Needs RAM/GPU; first call loads the model | Fast; per-token cost, subject to provider retention policy and terms |
| Offline | Yes | No |

Hardware inventory data is low-sensitivity compared to personal data, but board model + BIOS
version can aid fingerprinting or targeted exploits, which is why local mode is the default and the
banner always states which mode you're in. API keys come from `.env`/environment only and are never
logged. Conversation history lives in memory only; nothing is written to disk.

## Tests

```bash
pip install pytest
pytest -v
```

* `test_tools.py` — mocks `subprocess.run` and `shutil.which` and redirects `/proc` and `/sys` to
  temp dirs: parser correctness (lscpu, free, meminfo, dmidecode, lsblk, lspci, nvidia-smi, DRM, DMI),
  missing tools, timeouts, `PermissionError` and permission-text handling for `dmidecode`, proof that
  dmidecode is *not executed* when unprivileged, `shell=False`, allow-list and executor guardrails.
* `test_agent.py` — scripted fake LLM: tool loop, multi-turn history, rollback on failure, tool-budget
  exhaustion, history trimming, provider message conversion.

The suite needs no network, hardware or root. Cloud providers and a real Ollama model are not
exercised by the tests (they need keys / a model); the Ollama HTTP path was checked against a local
stub server during development.

## Project layout

```
tools.py        safe tool functions, allow-list, privilege probing, executor
agent.py        agent loop, history, Ollama/OpenAI/Gemini adapters, config
cli.py          interactive chat UI (rich or plain)
test_tools.py   unit tests for tools and guardrails
test_agent.py   unit tests for the agent loop
requirements.txt · .env.example · .gitignore
```

## Known limitations

* Max RAM capacity and slot counts are firmware-reported (SMBIOS) and sometimes wrong or absent;
  they never prove an upgrade is possible, and soldered RAM isn't always distinguishable.
* `rotational` can mislead on VMs and some USB bridges (surfaced in the tool notes).
* Intentionally no tool for temperatures, fans, battery or network details; adding one means adding
  one allow-listed command + one zero-argument function + tests.
* Small local models sometimes ignore tool results; use a ≥7B tool-capable model.
