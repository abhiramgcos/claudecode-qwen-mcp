# claudecode-qwen-mcp

An MCP server that lets **Claude Code** hand tasks to **Qwen 3.5 9B** running locally on an
NVIDIA **Jetson Orin Nano Super (8 GB)** through `llama.cpp`'s `llama-server`. It runs at
about 12–13 tokens/s with a 64K context.

Claude stays the main agent and can send self-contained sub-tasks to the local model.
That suits summaries, extraction, rewording, boilerplate, and anything you'd rather keep
off the cloud.

## Tools

| Tool | What it does |
|---|---|
| `ask_qwen(prompt, system, max_tokens, temperature, agent)` | Sends the prompt and **waits** for the answer. Best for short tasks. |
| `submit_qwen(...)` (same arguments) | Queues the prompt and **returns a job id at once**. The answer is saved when it's ready. |
| `qwen_result(job_id, wait_seconds)` | Returns a job's status or answer. It can wait up to 600 s for it. |
| `qwen_queue()` | Shows which request is running, which are waiting, and recent jobs. |
| `qwen_status()` | Shows whether the server is up, the model, the context size, and the local queue length. |

Qwen sees **only the prompt**: no conversation history and no files. Claude has to put
everything it needs into the prompt.

### Agents take turns
Every request from one computer goes through one **first-in-first-out queue** in
`~/.cache/jetson-qwen/queue`. That covers all Claude sessions, agents and subagents.
Only one request runs at a time, and the rest wait in arrival order.

- Waiting callers get progress messages such as `waiting for turn: 2 ahead (agent-B, agent-C)`.
- The answer shows the time spent waiting, for example `waited 2s for turn`.
- Pass `agent="reviewer-2"` to give a caller a readable name in the queue.
- If a waiting process crashes, its place is dropped after 30 s, so it can't block the queue.

Requests from *different computers* are queued by the Jetson itself, which runs one at a
time (`--parallel 1`).

### Waking Claude up when an answer is ready
For long jobs Claude can call `submit_qwen` and keep working. The result includes a
command like:

```
"<venv python>" "<path>/server.py" wait <job_id>
```

Claude runs this as a **background** shell command. The command exits and prints the
answer when the job finishes, and Claude Code then notifies Claude. Exit codes:

| Code | Meaning |
|---|---|
| 0 | Done |
| 1 | The model returned an error |
| 2 | Unknown job |
| 3 | The job was abandoned because its session closed |
| 4 | Timed out (`--timeout`, default 3600 s) |

Example prompts:
- "Check qwen_status"
- "Use ask_qwen to summarize this log: …"
- "Submit to the Jetson model: write docstrings for these 10 functions… then wait for it in the background while you review the tests"
- "Run 3 subagents that each ask_qwen about one file; they'll take turns"

## Server setup (Jetson)

Tested on a Jetson Orin Nano Super with JetPack R39.2 (CUDA 13.2).

1. **Build llama.cpp.** Run this on the Jetson:

   ```bash
   git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp-latest
   cd ~/llama.cpp-latest
   cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA_F16=ON \
         -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_OPENSSL=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j 4 --target llama-server
   ```

   `GGML_CUDA_FA_ALL_QUANTS=ON` is required for the mixed `q8_0`/`q4_0` KV cache.
   Without it, flash attention falls back to the CPU.

2. **Download the model.** Get
   [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) →
   `Qwen3.5-9B-IQ4_XS.gguf` (5.17 GB) and save it as `~/models/Qwen3.5-9B-IQ4_XS.gguf`.

3. **Create an API key:**

   ```bash
   mkdir -p ~/.config/llama-agent && chmod 700 ~/.config/llama-agent
   echo "sk-jetson-$(openssl rand -hex 24)" > ~/.config/llama-agent/api-key
   chmod 600 ~/.config/llama-agent/api-key
   ```

4. **Install the service.** Copy [`jetson/llama-agent.service`](jetson/llama-agent.service)
   to `/etc/systemd/system/`, replace `YOUR_USER`, then run:

   ```bash
   sudo systemctl daemon-reload && sudo systemctl enable --now llama-agent
   ```

   On 8 GB the model takes about 6.4 GB. The settings that fit are:
   - `-ub 256`: with `-ub 512` the compute buffer ran out of memory.
   - `--load-mode none`: this replaces the removed `--no-mmap` flag.
   - Run the Jetson headless (`multi-user.target`) to leave the most room.

## Client install

**Linux / macOS:**

```bash
git clone https://github.com/abhiramgcos/claudecode-qwen-mcp && cd claudecode-qwen-mcp
JETSON_SSH=user@kuka-jetson.local ./install.sh
```

The script does four things:
1. Creates a virtual environment in `~/.local/share/jetson-qwen-mcp`.
2. Fetches the API key over ssh. If `JETSON_SSH` is unset, it asks you to paste the key.
3. Checks that the server is reachable.
4. Runs `claude mcp add --scope user jetson-qwen …`.

If `kuka-jetson.local` doesn't resolve on that machine, either install mDNS
(`sudo apt install avahi-daemon libnss-mdns`) or run the installer with
`JETSON_QWEN_URL=http://<jetson-ip>:8080`.

**Windows (PowerShell):**

```powershell
git clone https://github.com/abhiramgcos/claudecode-qwen-mcp; cd claudecode-qwen-mcp
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
New-Item -ItemType Directory -Force "$env:USERPROFILE\.config\jetson-qwen" | Out-Null
ssh user@kuka-jetson.local "cat ~/.config/llama-agent/api-key" | Set-Content -NoNewline "$env:USERPROFILE\.config\jetson-qwen\api-key"
claude mcp add --scope user jetson-qwen -- "$PWD\.venv\Scripts\python.exe" "$PWD\server.py"
```

Start a **new** Claude Code session afterwards. Tools load when a session starts.

### Configuration (environment variables)

| Variable | Default |
|---|---|
| `JETSON_QWEN_URL` | `http://kuka-jetson.local:8080` |
| `JETSON_QWEN_FALLBACK` | (none). A second URL to try if the first can't connect. |
| `JETSON_QWEN_KEY_FILE` | `~/.config/jetson-qwen/api-key` |
| `JETSON_QWEN_MODEL` | `qwen3.5-9b` |
| `JETSON_QWEN_STATE_DIR` | `~/.cache/jetson-qwen` (queue and job results) |

## CLI

```
python server.py queue                  # show the queue
python server.py wait <job_id>          # block until a job finishes
```

## Remove

```
claude mcp remove jetson-qwen -s user
```

Then delete the install folder, `~/.config/jetson-qwen`, and `~/.cache/jetson-qwen`.
