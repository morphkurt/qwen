# agent

One program for all the models, with a chat editor and an agent mode. The model code is the
same as in [`../qwen2`](../qwen2), [`../qwen3`](../qwen3) and [`../qwen4`](../qwen4)
([`qwen4.h`](qwen4.h)); [`agent.c`](agent.c) adds the app around it.

```sh
make                       # from the repository root
make sandbox               # Docker image for agent mode
./agent/agent qwen3-8b.bin
./agent/agent qwen4-35b-a3b.q4 --tools
./agent/agent -h           # all options
```

## Chat keys

| Key | Action |
|---|---|
| Enter | Send the message |
| Ctrl+J or Alt+Enter | Add a new line |
| Up, Down | Show the previous or next message |
| Ctrl+U | Clear the line |
| Ctrl+D | Quit |

## Agent mode

With `--tools`, the model has four tools:

| Tool | Action |
|---|---|
| `write_file` | Make or replace a file |
| `edit_file` | Replace one part of a file |
| `read_file` | Show a file with line numbers |
| `run_shell` | Run a shell command |

The tools run in a Docker container from the `qwen-sandbox` image. The container has no
network access. It can only access the workspace folder (default `./workspace`), which is
`/work` inside the container. The program asks for your approval before each command and each
file change, unless you pass `--auto`.

> **Caution:** With `--auto`, the model runs all commands without your approval. The commands
> stay in the container, but they can change or delete all files in the workspace folder.

### Internet access

With `--web`, the model also has the `fetch_url` tool. It sends HTTP and HTTPS GET requests
from the host computer, never to private or local addresses, and asks for approval before each
request. `--allow-domain <domain>` approves all requests to one domain; `--auto-fetch` approves
all requests.

> **Caution:** Web pages can contain text that tries to control the model. Fetched content is
> marked as untrusted data, but this does not give full protection. Do not use `--auto-fetch`
> with `--auto`.

### Tool call formats

- Qwen2.5 and Qwen3 write JSON in `<tool_call>` tags. The results go back in a user message.
- Qwen4 writes `<function=…>` and `<parameter=…>` tags. The results go back in `tool` messages.

## OpenAI-compatible server

`--serve <port>` keeps the model resident and turns the program into a worker on
`127.0.0.1:<port>`: one request per connection (a raw, fully rendered prompt in; the token
stream out), with the context reset for each request. The worker is loopback-only.

[`openai_server.py`](openai_server.py) is a stdlib-only HTTP shim in front of the worker. It
renders OpenAI `messages` into the chat template, forwards to the worker, and exposes
`POST /v1/chat/completions` (stream and non-stream) and `GET /v1/models`.

```sh
./agent/agent qwen4-35b-a3b.q4 --serve 8081          # resident worker (localhost)
./agent/openai_server.py --port 8080 --worker 8081   # OpenAI API, LAN-facing
```

While a reply is streaming, Ctrl-C stops that reply instead of quitting; at the prompt it quits.

## Benchmark

[`bench_q8.c`](bench_q8.c) measures the int8 matmul kernel (`q8_dot` in [`qwen4.h`](qwen4.h)):
correctness plus weight-streaming throughput, with an AVX-512-VNNI path on x86-64.

```sh
make bench
./agent/bench_q8
```
