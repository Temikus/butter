<p align="center">
  <img src="assets/logo.jpg" alt="Butter logo" width="200">
</p>

<p align="center">
  <img src="assets/comic.jpg" alt="Butter comic" width="1024">
</p>

<p align="center">
  <a href="https://github.com/Temikus/butter/releases"><img src="https://img.shields.io/github/v/release/Temikus/butter" alt="Release"></a> <a href="https://github.com/Temikus/butter/actions/workflows/ci.yml"><img src="https://github.com/Temikus/butter/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a> <a href="https://github.com/Temikus/butter/actions/workflows/security.yml"><img src="https://github.com/Temikus/butter/actions/workflows/security.yml/badge.svg?branch=main" alt="Security"></a> <a href="https://goreportcard.com/report/github.com/temikus/butter"><img src="https://goreportcard.com/badge/github.com/temikus/butter" alt="Go Report Card"></a> <a href="https://github.com/Temikus/butter/blob/main/go.mod"><img src="https://img.shields.io/github/go-mod/go-version/Temikus/butter" alt="Go Version"></a> <a href="https://github.com/Temikus/butter/blob/main/LICENSE"><img src="https://img.shields.io/github/license/Temikus/butter" alt="License"></a>
</p>

A blazingly fast AI proxy gateway written in Go. Butter sits between your application and AI providers, offering a unified OpenAI-compatible API with minimal latency overhead.

Inspired by [Bifrost](https://github.com/maximhq/bifrost), but with a focus on simplicity, extensibility via WASM plugins, and raw performance.

```
Your App ──▶ Butter ──▶ OpenAI / Anthropic / Bedrock / Gemini / Groq / Mistral / ...
                │
                ├── Unified OpenAI-compatible API
                ├── Automatic failover & retries
                ├── Weighted key rotation
                └── Plugin hooks (Go + WASM)
```

## Features

- OpenAI-compatible API — `/v1/chat/completions` (streaming & non-streaming), `/v1/embeddings`, `/v1/models`
- Anthropic Messages API — `POST /v1/messages` (streaming & non-streaming), with failover across Anthropic-native providers
- **12 providers**: OpenAI, Anthropic, AWS Bedrock, Azure OpenAI, Gemini, Google Cloud Vertex AI, OpenRouter, Groq, Mistral, Together.ai, Fireworks, Perplexity — shared `openaicompat` base for OpenAI-compatible APIs; `AnthropicNativeHandler` interface for Anthropic-format providers (Anthropic, Bedrock, Vertex AI)
- Anthropic & Gemini format translation (OpenAI requests automatically converted to/from native formats)
- Multi-provider routing with model-specific provider lists and priority/round-robin strategies
- Weighted random key selection with per-key model allowlists
- Multi-provider failover with configurable retry-on status codes and exponential backoff
- **WASM plugin sandbox** via [Extism](https://extism.org/)/wazero — load external `.wasm` plugins with zero CGo, full sandbox isolation
- **Prompt injection guard** WASM plugin — scans requests for ~60 injection patterns across 7 categories (instruction override, jailbreak, prompt extraction, etc.) with Unicode bypass detection; block, log, or tag modes
- Plugin system with ordered hook chains (`pre_http`, `post_http`, `pre_llm`, `post_llm`, stream chunks, observability traces)
- Plugin short-circuit support (plugins can reject or rewrite requests before they reach the provider)
- Built-in rate limiter plugin (token bucket, global or per-IP, configurable RPM)
- Built-in request logging plugin (structured slog, provider/model/status/duration)
- Built-in Prometheus metrics plugin (OTel SDK instruments, `/metrics` endpoint)
- Built-in distributed tracing plugin (OTel SDK, OTLP HTTP export)
- Response caching (in-memory LRU or Redis backend; SHA256 cache key; temperature=0 non-streaming only)
- Config hot-reload (mtime polling, atomic engine swap — no restart required)
- **Application keys** for usage tracking and attribution — vend `btr_` tokens, track per-key request/token counts, optional enforcement via `require_key`, key lifecycle (revoke/rotate/expiry), per-key rate limiting, per-key Prometheus metrics, streaming token extraction (Anthropic), structured audit log, and per-key scopes (model/provider restrictions with 403 enforcement)
- Per-provider `credential_mode` — `stored` (default, inject managed keys) or `passthrough` (forward client's own auth headers unchanged)
- Request body size cap (`server.max_request_bytes`, default 32 MiB) — bounds inbound bodies against memory-exhaustion DoS; over-cap requests get `413` (set negative to disable)
- Raw HTTP passthrough for provider-native endpoints (`/native/{provider}/*`)
- Health check endpoint (`/healthz`)
- Graceful shutdown (SIGINT/SIGTERM)
- Multi-stage Docker image (distroless base)
- **Supply-chain security** — release binaries signed with [cosign](https://github.com/sigstore/cosign) (keyless OIDC), SLSA build-provenance attestations on Docker images, SBOMs (syft) for every release, checksums file with `.bundle` signature
- **CI security scanning** — gosec SAST, betterleaks secret detection, Grype vulnerability scanning on push and weekly schedule; results uploaded to the GitHub Security tab as SARIF
- See [SECURITY.md](SECURITY.md) for the vulnerability disclosure policy and security architecture overview

## Quick Start

### Prerequisites

- Go 1.26+
- Credentials for a supported provider, usually an API key ([OpenAI](https://platform.openai.com/), [Anthropic](https://console.anthropic.com/), [AWS Bedrock](https://aws.amazon.com/bedrock/), [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-services/openai-service), [Google Gemini](https://ai.google.dev/), [Google Cloud Vertex AI](https://cloud.google.com/vertex-ai) (a service-account key, not an API key), [OpenRouter](https://openrouter.ai/), [Groq](https://console.groq.com/), [Mistral](https://console.mistral.ai/), [Together.ai](https://api.together.xyz/), [Fireworks](https://fireworks.ai/), [Perplexity](https://www.perplexity.ai/), or any OpenAI-compatible API)

### 1. Install

Download the latest binary from [GitHub Releases](https://github.com/temikus/butter/releases), or build from source:

```bash
git clone https://github.com/temikus/butter.git
cd butter
go build -o pkg/bin/butter ./cmd/butter/
```

### 2. Configure

```bash
cp config.example.yaml config.yaml
```

Edit `config.yaml` or set environment variables:

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENROUTER_API_KEY="sk-or-v1-..."
```

The config file supports `${ENV_VAR}` substitution, so the default `config.example.yaml` works out of the box once the environment variables are set. A reference to an unset variable fails the load with an error naming every missing variable. References on fully commented-out lines are ignored; a reference in a trailing comment on a live line is not.

<details>
<summary>Example config.yaml</summary>

```yaml
server:
  address: ":8080"
  read_timeout: 30s
  write_timeout: 120s          # per-write deadline; streaming extends it per chunk
  read_header_timeout: 10s     # slowloris bound on header arrival
  idle_timeout: 120s           # idle keep-alive connection lifetime
  max_header_bytes: 1048576    # 1 MiB request header cap
  max_request_bytes: 33554432  # 32 MiB inbound body cap; over-cap requests get 413 (negative disables)

providers:
  openai:
    base_url: https://api.openai.com/v1
    keys:
      - key: "${OPENAI_API_KEY}"
        weight: 1

  anthropic:
    base_url: https://api.anthropic.com/v1
    keys:
      - key: "${ANTHROPIC_API_KEY}"
        weight: 1

  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "${OPENROUTER_API_KEY}"
        weight: 1

routing:
  default_provider: openrouter
  models:
    "gpt-4o":
      providers: [openai, openrouter]
      strategy: priority
    "claude-sonnet-4-20250514":
      providers: [anthropic, openrouter]
      strategy: priority
  failover:
    enabled: true
    max_retries: 3
    retry_on: [429, 500, 502, 503, 504]
    backoff:
      initial: 100ms
      multiplier: 2.0
      max: 5s

plugins:
  ratelimit:
    requests_per_minute: 60
    per_ip: false
    # trusted_proxies: [10.0.0.0/8]  # see the note below before enabling per_ip
  requestlog:
    level: info
  metrics: {}
```

</details>

> **Running `per_ip: true` behind a load balancer?** Set `ratelimit.trusted_proxies`.
> `X-Forwarded-For` and `X-Real-IP` are honoured only when the peer address falls
> inside that list, which is empty by default - so without it every request keys on
> the load balancer's own address and all of your clients share a single RPM budget.
> The list takes CIDRs or bare IPs, IPv4 and IPv6, and an unparseable entry fails
> startup rather than being ignored.

### 3. Run

```bash
./pkg/bin/butter -config config.yaml
```

You should see:

```json
{"level":"INFO","msg":"butter listening","address":":8080"}
```

### 4. Send a request

**Non-streaming:**

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Say hello in three languages"}]
  }'
```

**Streaming:**

```bash
curl http://localhost:8080/v1/chat/completions \
  --no-buffer \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Count to 5"}],
    "stream": true
  }'
```

**Health check:**

```bash
curl http://localhost:8080/healthz
# ok
```

### Drop-in replacement

Butter is compatible with any OpenAI SDK client. Just point the base URL at your Butter instance:

**Python (openai SDK):**

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="unused",  # Butter uses its own configured keys
)

response = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

**Node.js (openai SDK):**

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://localhost:8080/v1",
  apiKey: "unused",
});

const completion = await client.chat.completions.create({
  model: "openai/gpt-4o-mini",
  messages: [{ role: "user", content: "Hello!" }],
});
console.log(completion.choices[0].message.content);
```

## Google Cloud Vertex AI

A provider entry with `type: vertex` is one Google Cloud project and one service account. The name is free: routes, app-key scopes, metrics and `/native/{provider}/*` use it. Several entries may share a project.

| Butter endpoint | Vertex API |
|---|---|
| `POST /v1/chat/completions` (Gemini, streaming and not) | OpenAI-compatible `endpoints/openapi/chat/completions` |
| `POST /v1/messages` (Claude, streaming and not) | `publishers/anthropic/models/{id}:rawPredict` and `:streamRawPredict` |
| `POST /v1/embeddings` | `publishers/google/models/{id}:predict` |
| `/native/{provider}/*` | any path under `/v1/projects/{project}/locations/{region}` of the provider's default region |

```yaml
providers:
  vertex-team-a:
    type: vertex
    project: my-project-a
    credentials_env: VERTEX_SA_TEAM_A     # the variable's name; it holds SA JSON or a path to it
    region: global                        # default location for this entry's aliases
    models:                               # client-facing alias: upstream model
      gemini-flash-team-a:
        id: gemini-3.5-flash
        safety_settings:
          - {category: HARM_CATEGORY_HARASSMENT, method: SEVERITY, threshold: BLOCK_LOW_AND_ABOVE}
      claude-sonnet-team-a:
        id: claude-sonnet-4-6             # or publisher/model, e.g. anthropic/claude-sonnet-4-6
        region: us-east5
      embed-team-a:
        id: text-embedding-005
        region: us-central1

  vertex-fallbacks:
    type: vertex
    project: my-project-fallbacks
    credentials_file: /etc/butter/fallbacks-sa.json
    region: global
    models:
      gemini-flash-team-a:
        id: gemini-3.5-flash
        safety_settings:                  # same default on every leg of the route
          - {category: HARM_CATEGORY_HARASSMENT, method: SEVERITY, threshold: BLOCK_LOW_AND_ABOVE}
      claude-sonnet-team-a: {id: claude-sonnet-4-6, region: us-east5}

routing:
  models:
    gemini-flash-team-a:
      providers: [vertex-team-a, vertex-fallbacks]
    claude-sonnet-team-a:
      providers: [vertex-team-a, vertex-fallbacks]
    embed-team-a:
      providers: [vertex-team-a]
```

| Field | Where | Meaning |
|---|---|---|
| `type` | provider | `vertex`. Needed unless the entry is named `vertex`; the name sets the type only when it matches one. |
| `project` | provider | Google Cloud project ID. Required. |
| `credentials_env`, `credentials_file` | provider | Set exactly one. See [Credentials](#credentials). |
| `region` | provider, alias | Location. Required on the provider; an alias value overrides it. See [Regions](#regions). |
| `models` | provider | Aliases. `id` is the upstream model: `publisher/model`, or a bare name, where `claude-*` means `anthropic` and anything else `google`. |
| `safety_settings` | provider, alias | Gemini safety settings, passed to Google as written. |
| `safety_settings_mode` | provider, alias | `default` or `enforce`. See [Safety settings](#safety-settings). |
| `drop_params` | provider, alias | Top-level request fields removed before the call. Embeddings read only `input`, `dimensions` and `encoding_format`, so there only the last two can be dropped. `encoding_format: base64` returns base64 float32 vectors, as OpenAI does; dropping `encoding_format` returns floats instead. |
| `allow_unlisted_models` | provider | Serve model names not under `models`, with the provider-level settings. Off by default. For an unlisted Claude name, a trailing `-YYYYMMDD` becomes `@YYYYMMDD`. |
| `base_url` | provider | Replaces the scheme and host of every Vertex URL. For tests against a mock. |

An alias value replaces the provider value; lists are not merged, and an empty list on an alias clears the provider's list. `keys`, `model_map` and `credential_mode: passthrough` on a vertex entry fail startup.

### Aliases and cost isolation

Clients send the alias as `model`. Each provider in the alias's route maps it to its own upstream model and region, so failover moves the call to the next project. A route can also list a non-Vertex provider that accepts the alias name, such as Bedrock with a `model_map` entry for it.

A vertex provider serves only its listed aliases. Unless `allow_unlisted_models` is on, any other model name gets a 404 with no upstream call, also when the client names the provider in the request's `provider` field.

Cost isolation comes from the route: an alias routes to one team's project, so its spend lands there. Scope each consumer's app key to its aliases with `allowed_models`. Keep `allowed_providers` out of consumer keys, so provider names stay internal and can change. A second project in a route is billed whenever failover reaches it, so list only projects that may carry that team's spend.

Chat and Claude responses carry Google's `model` value, not the alias, because the body is relayed as bytes. Embeddings responses are translated and carry the alias. Metrics and the cache key use the alias. `/v1/models` lists an alias only when it has a route under `routing.models`.

### Credentials

Butter uses a service-account key only. Application Default Credentials and workload identity are not used: an entry without credentials fails startup.

- `credentials_env` names a variable that Butter reads at startup. It is not `${VAR}` substitution, because key JSON expanded into YAML would parse as a map. A value starting with `{` is the key JSON; anything else is a path to the key file.
- `credentials_file` is a path to the key file.

A key file is re-read on every token refresh, so a rotated file needs no restart. Key JSON in the variable needs a restart. Missing or malformed credentials fail startup.

Vertex providers start concurrently, so startup waits at most one 10 s token fetch. A failed fetch is logged and retried in the background. A token is refreshed 5 minutes before it expires. Until a provider has a valid token it returns 503, which fails over when 503 is in `retry_on`.

### Regions

| Location | Host |
|---|---|
| `global` | `aiplatform.googleapis.com` |
| `us`, `eu` (multi-region) | `aiplatform.us.rep.googleapis.com`, `aiplatform.eu.rep.googleapis.com` |
| any other, e.g. `us-central1` | `{region}-aiplatform.googleapis.com` |

Models differ by location; check Google's location list for each one. In our live test, `text-embedding-005` and `gemini-embedding-001` returned 404 on `us`; we expect the same on `eu` but have not tested it. Anthropic's docs say regional locations such as `us-east5` serve Claude models up to Sonnet 4.6, and newer ones only on `global`, `us` or `eu`. We have not confirmed this. Butter does not check either at startup. A model missing from a location returns Google's 404, which fails over only when 404 is in `retry_on`.

### Safety settings

Safety settings apply to Gemini chat. Butter sends them to Google in `extra_body.google.safety_settings`. A request may carry its own there or as a top-level `safety_settings` field; Butter moves the top-level field, which Google would ignore.

| `safety_settings_mode` | Behaviour |
|---|---|
| `default` (the default) | The request's settings win. Configured settings apply only when the request has none. |
| `enforce` | Configured settings win. Butter replaces the request's settings, in either place, and returns no error. |

Any other value fails startup, and so does `enforce` with no `safety_settings` for that alias.

A blocked reply has `finish_reason: "content_filter"`. Google omits the message on that choice, so Butter adds `"message": {"role": "assistant", "content": null}`, or `"delta": {}` in a stream. In a stream, text sent before the block has already reached the client.

### Not supported yet

- Claude on `/v1/chat/completions`: a Claude alias returns 400 there. Use `/v1/messages`.
- Reasoning tokens in app-key usage: for Gemini thinking models, Google's `completion_tokens` excludes reasoning tokens, so recorded output tokens are lower than billed output.

## Development

A [`justfile`](https://github.com/casey/just) is provided for common tasks:

```bash
just build              # Build binary (with commit hash)
just build-release      # Build with full version info from git
just serve              # Run with config (auto-loads API keys from ~/.openai/api-key etc.)
just test               # Run all tests with race detector (unit + integration)
just test integration   # Run integration tests only (mock servers, no real API calls)
just test one ./internal/proxy/ TestDispatch  # Run a single test
just lint               # Run golangci-lint
just check              # Run vet + lint + all tests
just bench              # Run benchmarks with allocation reporting
just release-snapshot   # Test GoReleaser locally (no publish)
just docker-build       # Build multi-stage Docker image
just docker-run         # Run Docker container with config
just build-example-wasm # Compile example WASM plugin (requires TinyGo)
just build-injection-guard # Compile prompt injection guard plugin (requires TinyGo)
just build-wasm         # Build all WASM plugins
just clean              # Remove built binaries and compiled WASM plugins
```

Or use Go directly:

```bash
go run ./cmd/butter/ -config config.yaml
go test ./... -v -race -count=1
go test ./... -bench=. -benchmem
```

### Project structure

```
butter/
├── cmd/butter/                  Main binary
├── internal/
│   ├── config/                  YAML config with env var substitution + hot-reload watcher
│   ├── transport/               HTTP server and handlers
│   ├── proxy/                   Core dispatch engine (routing, failover, key selection)
│   ├── appkey/                  Application key store (usage tracking, token counting)
│   ├── cache/                   Cache interface + in-memory LRU and Redis backends
│   ├── plugin/                  Plugin system (interfaces, chain, manager)
│   │   ├── wasm/                WASM plugin host (Extism/wazero)
│   │   └── builtin/
│   │       ├── ratelimit/       Token bucket rate limiter plugin
│   │       ├── requestlog/      Request logging plugin
│   │       ├── metrics/         Prometheus metrics plugin (OTel SDK)
│   │       └── tracing/         Distributed tracing plugin (OTel, OTLP HTTP)
│   └── provider/
│       ├── provider.go          Provider interface & types
│       ├── registry.go          Thread-safe provider registry
│       ├── openaicompat/        Reusable base for OpenAI-compatible APIs
│       ├── openai/              OpenAI provider
│       ├── anthropic/           Anthropic provider (format translation)
│       ├── azureopenai/         Azure OpenAI provider (api-key auth, deployment URLs)
│       ├── bedrock/             AWS Bedrock provider (SigV4, AnthropicNativeHandler)
│       ├── gemini/              Google Gemini provider (format translation)
│       ├── vertex/              Google Cloud Vertex AI provider (OAuth service account, aliases)
│       ├── openrouter/          OpenRouter provider
│       ├── groq/                Groq provider
│       ├── mistral/             Mistral provider
│       ├── together/            Together.ai provider
│       ├── fireworks/           Fireworks provider
│       └── perplexity/          Perplexity provider
├── plugin/sdk/                  Public JSON ABI types for WASM plugin authors
├── plugins/
│   ├── example-wasm/            Example WASM plugin (TinyGo, pre_http hook)
│   └── prompt-injection-guard/  Prompt injection detection WASM plugin
├── tests/integration/           Integration tests with mock provider servers
├── config.example.yaml
├── Dockerfile                   Multi-stage distroless image
├── justfile
└── go.mod
```

## Performance Targets

| Metric | Target |
|--------|--------|
| Per-request overhead (no plugins) | <50us |
| Per-request overhead (built-in plugins) | <100us |
| Per-request overhead (1 WASM plugin) | <150us |
| Streaming TTFB overhead | <1ms |
| Memory at idle | <30MB |

## License

Apache 2.0 License. See [LICENSE](LICENSE) for details.
