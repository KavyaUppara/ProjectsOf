# Run the Linux Hardware Q&A Assistant on Windows (via WSL + VS Code)

The project only gives real answers on **Linux**, so on Windows we run it inside **WSL**
(a free Linux system inside Windows). Follow the steps in order.

---

## 1. Extract the project (Windows)

Right-click `2_problem.zip` -> **Extract All**. Open the folder so you can see
`cli.py`, `agent.py`, `tools.py`, etc.

## 2. Fix the file layout (Command Prompt, inside the project folder)

```bat
mkdir .vscode
move launch.json .vscode\
move tasks.json .vscode\
move settings.json .vscode\
move extensions.json .vscode\
ren _.env.example .env.example
```

Skip any command that says the file was already moved or renamed.

## 3. Install WSL (PowerShell as Administrator)

```
wsl --install
```

Restart your PC. Ubuntu opens and asks you to create a username and password
(the password stays invisible while typing - that is normal).

## 4. Install the VS Code WSL extension

In VS Code: `Ctrl+Shift+X` -> search **WSL** (by Microsoft) -> Install.

## 5. Open the project from Ubuntu (Ubuntu window)

```bash
cd "/mnt/c/Users/LENOVO/Downloads/2 problem"
code .
```

Check that the bottom-left corner of VS Code says **WSL: Ubuntu**.
Change the path if your folder is somewhere else.

## 6. Install and set up (VS Code terminal, press Ctrl+`)

```bash
sudo apt update
sudo apt install -y python3-venv pciutils
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
pip install rich google-genai pytest
cp .env.example .env
```

## 7. Add your Gemini API key

1. Go to https://aistudio.google.com -> **Get API key** -> **Create API key** -> copy it.
2. Open `.env` in VS Code and set:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
```

3. Save with `Ctrl+S`.

## 8. Test and run

```bash
pytest -v
python cli.py
```

Ask something like: `How much RAM do I have?`
Type `/exit` to quit.

---

## Next time (only these 3 commands)

```bash
cd "/mnt/c/Users/LENOVO/Downloads/2 problem"
source .venv-wsl/bin/activate
python cli.py
```

Run the `source` line every time you open a new terminal.

## Useful extras

```bash
python cli.py --show-tool-output                   # show raw data each tool returned
python cli.py --once "How much RAM do I have?"     # ask one question, then exit
pytest -v                                          # run the tests
```

In the chat: `/help` lists commands, `/exit` quits.

## Notes

- WSL shows Linux's *virtual* view of your PC: CPU and RAM look right, but RAM slot
  count and motherboard details may be unavailable.
- Using a local model instead of Gemini: install Ollama from https://ollama.com on Windows,
  run `ollama pull llama3.1:8b`, and keep `LLM_PROVIDER=ollama` in `.env`.
- Tests on plain Windows need one fix: in `test_tools.py` line 78, use
  `monkeypatch.setattr(tools.os, "geteuid", lambda: 1000, raising=False)`.
  (Not needed inside WSL.)
