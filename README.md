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
- Anthropic, Gemini, Bedrock Converse & Vertex Claude format translation (OpenAI requests automatically converted to/from native formats)
- Multi-provider routing with ordered, model-specific provider lists
- Weighted random key selection with per-key model allowlists
- Multi-provider failover with configurable retry-on status codes and exponential backoff
- **WASM plugin sandbox** via [Extism](https://extism.org/)/wazero — load external `.wasm` plugins with zero CGo, full sandbox isolation
- **Prompt injection guard** WASM plugin — scans requests for ~60 injection patterns across 7 categories (instruction override, jailbreak, prompt extraction, etc.) with Unicode bypass detection; block, log, or tag modes
- Plugin system with ordered hook chains (`pre_http`, `post_http`, `pre_llm`, `post_llm`, stream chunks, observability traces)
- Plugin short-circuit support (plugins can reject or rewrite requests before they reach the provider)
- Built-in rate limiter plugin (token bucket, global, per-IP or per-app-key, configurable RPM)
- Built-in request logging plugin (structured slog, provider/model/status/duration)
- Built-in Prometheus metrics plugin (OTel SDK instruments, `/metrics` endpoint)
- Built-in distributed tracing plugin (OTel SDK, OTLP HTTP export)
- Response caching (in-memory LRU or Redis backend; SHA256 cache key; non-streaming requests with temperature 0 or unset only)
- Config hot-reload of routing, keys and providers (mtime polling, one atomic engine swap, no restart). See [Hot reload](#hot-reload)
- **Application keys** for usage tracking and attribution — vend `btr_` tokens, track per-key request/token counts, optional enforcement via `require_key`, key lifecycle (revoke/rotate/expiry), per-key rate limiting, per-key Prometheus metrics, token counts on chat, streaming chat (OpenAI and Anthropic formats) and `/v1/embeddings`, structured audit log, and per-key scopes (model/provider restrictions with 403 enforcement)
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

The config file supports `${ENV_VAR}` substitution, so the default `config.example.yaml` works out of the box once the environment variables are set. A reference to an unset variable fails the load with an error naming every missing variable. References on fully commented-out lines are ignored; a reference in a trailing comment on a live line is not. An unknown or misspelled key fails the load with an error naming the key and its line, and so does a later YAML document with content; maps such as `plugins` and `safety_settings` take any key.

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
    "claude-haiku-4-5-20251001":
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

#### Hot reload

Butter checks the config file's modification time every 5 s. When it changes, Butter loads the file and runs the startup checks on the provider entries, changed or not. Any failure rejects the whole reload, and the log names the cause. If all pass, routing, keys and providers switch in one step:

- A changed provider entry is rebuilt with its new settings, such as `base_url`, `region`, `models:`, credentials or `timeout`. An added provider starts serving. A removed one stops: a new request to it gets `provider "<name>" not found`, unless the response cache answers it (next point).
- With `cache` enabled, a reload does not clear the response cache. Cache keys hold the provider name, not its settings, and Butter checks the cache before it looks up the provider. So a repeated request still routed to a rebuilt or removed provider can get the cached answer until `cache.ttl` expires (default 5m) ([#208](https://github.com/Temikus/butter/issues/208)).
- An entry that did not change keeps its running provider. An edit to `keys:` alone swaps the keys and rebuilds nothing. A change outside the file that Butter reads only when it builds the provider, such as an AWS profile, applies only when its entry is edited or Butter restarts. A rotated Vertex key file is re-read on token refresh, see [Credentials](#credentials).
- Requests already running finish on the provider they started on.
- A changed or added Vertex entry fetches its first token before the reload applies, which takes at most 10 s. If the fetch fails, the reload still applies, and that provider returns 503 until a fetch works, as after startup.

A file that startup would reject changes nothing, whether the fault is in the YAML or in one entry: the running routing, keys and providers keep serving, and the routing and key edits in that file do not apply either. Butter logs the error once, on a line that says `keeping current config`, and logs `config reloaded` only after a reload applies. A failed file is not tried again until it changes. If the cause was outside the file, such as a credentials file that was missing, save the config file again.

These need a restart: `server` (the upstream HTTP client keeps the startup `write_timeout`), `plugins`, `wasm_plugins`, `cache`, `app_keys`, and Vertex key JSON held in a `credentials_env` variable.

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

## App-key usage

On `/v1/chat/completions`, streaming or not (except Gemini direct and Anthropic direct streams, which record no tokens), an app key's recorded output tokens are `completion_tokens`, plus reasoning tokens when the provider reports them outside it. With `p` = `prompt_tokens`, `c` = `completion_tokens`, `r` = `completion_tokens_details.reasoning_tokens` (0 when absent) and `t` = `total_tokens` from the upstream usage:

1. If `t` is absent or at most `p + c`, output is `c`. OpenAI, Azure OpenAI, OpenRouter and Together count reasoning inside `completion_tokens`, and Bedrock and Anthropic through Butter set `t` to `p + c`, so they land here.
2. Else, if `r > 0` and `p + c + r` is at most `t`, output is `c + r`. Vertex Gemini reports reasoning this way.
3. Else, if `p > 0`, output is `t - p`. With no `prompt_tokens`, output is `c`, because the total may hold the prompt. Google reports thinking tokens as `thoughtsTokenCount`, but Butter's Gemini direct translation keeps them only in `total_tokens`, so Gemini direct lands here.

The client's response body is unchanged. `/v1/messages` records Anthropic's `output_tokens`, which already includes thinking.

Known limits:

- Rule 3 records every token in the total that no other field names as output. Google's total also holds tool-use prompt tokens; Butter's Gemini direct translator sends no tools, so today it holds none.
- Under rule 2, tool-use prompt tokens are recorded nowhere.
- Perplexity reports reasoning and citation tokens outside the total. Butter does not record them.
- Gemini direct streams record no tokens ([#195](https://github.com/Temikus/butter/issues/195)).
- Anthropic direct streams record no tokens ([#193](https://github.com/Temikus/butter/issues/193)).

## AWS Bedrock

The `bedrock` provider serves Claude and Amazon Nova chat, Cohere and Titan embeddings, and the Anthropic Messages API. Butter takes one Bedrock entry, and it must be named `bedrock`, so provider-level settings such as `timeout` and `max_attempts` apply to every alias. Credentials come from the AWS SDK's default chain (environment, shared config, instance role), or from the profile named in `aws_profile`.

| Butter endpoint | Bedrock API |
|---|---|
| `POST /v1/chat/completions` (Claude, Nova; streaming and not) | `Converse`, `ConverseStream` |
| `POST /v1/embeddings` (Cohere Embed v3 and v4, Titan Text Embeddings v2) | `InvokeModel` |
| `POST /v1/messages` (Claude; streaming and not) | `InvokeModel`, `InvokeModelWithResponseStream` |

`/native/bedrock/*` is not supported.

```yaml
providers:
  bedrock:
    region: us-east-1                   # default region for the aliases
    # aws_profile: my-profile           # else the AWS SDK's default credential chain
    max_attempts: 1                     # AWS SDK attempts per call; leave retries to butter's failover
    models:                             # client-facing alias: Bedrock model
      claude-sonnet:
        id: us.anthropic.claude-sonnet-5-5                # a system inference profile ID
      claude-haiku:
        id: us.anthropic.claude-haiku-4-5-20251001-v1:0
        cache_control_injection_points:
          - {location: message, role: system}
      nova-lite:
        id: us.amazon.nova-2-lite-v1:0
        region: us-west-2
      embed-cohere:
        id: cohere.embed-v4:0           # names the family; the profile below is what is called
        inference_profile: arn:aws:bedrock:us-west-2:<account-id>:application-inference-profile/<profile-id>
        region: us-west-2               # must match the ARN's region
      embed-titan:
        id: amazon.titan-embed-text-v2:0
        drop_params: [encoding_format]  # always return float arrays

routing:
  models:
    claude-sonnet: {providers: [bedrock]}
    claude-haiku: {providers: [bedrock]}
    nova-lite: {providers: [bedrock]}
    embed-cohere: {providers: [bedrock]}
    embed-titan: {providers: [bedrock]}
```

| Field | Where | Meaning |
|---|---|---|
| `region` | provider, alias | AWS region. An alias without one uses the provider's, then the AWS config's (`AWS_REGION` or the profile). An alias with no region from any of these fails startup. |
| `aws_profile` | provider | AWS shared config profile. |
| `models` | provider | Aliases. See [Bedrock aliases and regions](#bedrock-aliases-and-regions). |
| `id` | alias | Required. A foundation model ID or a system inference profile ID. It also sets the model family: Claude, Nova, Cohere Embed v3, Cohere Embed v4, Titan Text Embeddings v2, or other. |
| `inference_profile` | alias | An inference profile ID or ARN. When set, Butter sends it in place of `id`, and still reads the family from `id`. |
| `drop_params` | provider, alias | Top-level request fields removed before translation, as if the client never sent them. See [Bedrock chat requests](#bedrock-chat-requests) and [Bedrock embeddings](#bedrock-embeddings). |
| `allow_unlisted_models` | provider | Serve chat and embeddings model names not under `models`: the name is sent as the model ID, in the provider region, with provider-level settings. Off by default. |
| `structured_output` | alias | `native` or `tool`. See [Bedrock structured output](#bedrock-structured-output). |
| `forced_tool_choice` | alias | `native` (default) or `auto`. With `auto`, a `tool_choice` of `required` or a named function is sent as Converse `auto`, for models that reject a forced tool; the model may then skip the tool. Butter logs one line per such alias at startup. |
| `cache_control_mode` | provider, alias | `soft` (default) or `strict`. See [Bedrock prompt caching](#bedrock-prompt-caching). |
| `cache_control_injection_points` | alias | Cache markers Butter adds to each chat request. |
| `request_injection_points` | alias | `true` lets a request send its own `cache_control_injection_points`. Off by default. |
| `thinking_budgets` | provider | `budget_tokens` per `reasoning_effort` level for Claude older than 4.6. See [Bedrock reasoning](#bedrock-reasoning). |
| `timeout` | provider | Idle timeout for Bedrock calls, in place of `server.write_timeout`. See [Bedrock errors, timeouts and retries](#bedrock-errors-timeouts-and-retries). |
| `max_attempts` | provider | AWS SDK attempts per call. The SDK default is 3. |
| `model_map` | provider | Anthropic model name to Bedrock model ID, for `/v1/messages` only. |

An alias value replaces the provider value; lists are not merged, and an empty list on an alias clears the provider's list. On a bedrock entry, `safety_settings`, `safety_settings_mode`, `project`, `credentials_env`, `credentials_file` and `default_max_tokens` fail startup. On any other entry, `cache_control_mode`, `timeout` and `max_attempts` fail startup, and so do `thinking_budgets` and `default_max_tokens` except on a vertex entry. A vertex alias takes the Claude chat keys (see [Claude chat](#claude-chat)) and rejects `inference_profile` and `cache_control_mode`.

### Bedrock aliases and regions

Clients send the alias as `model`. Route it to `bedrock` under `routing.models`, as for Vertex. Chat and embeddings serve only listed aliases: any other model name gets a 404 with no upstream call, unless `allow_unlisted_models` is on.

- Butter builds one Bedrock client per region, and the aliases in that region share it.
- An inference profile ARN names its region. If it differs from the alias's region, startup fails with an error naming the alias.
- An application inference profile ARN says nothing about the model, so `id` must name the model behind it. `id` picks the chat or embeddings format, the reasoning mapping and the structured output default.
- Regions in config must be lowercase letters, digits and single hyphens, such as `us-gov-west-1`.
- A change under `models:` applies on [hot reload](#hot-reload).

`/v1/messages` resolves a model name in this order: a `models:` alias (its ID or profile, in its region), then `model_map`, then the convention `anthropic.<name>-v1:0`, in the provider region. `allow_unlisted_models` does not apply to this path. The last two send a bare foundation model ID, which Bedrock rejects for models that are served only through an inference profile, such as Claude Haiku 4.5 and Claude Sonnet 5.5. Use an alias for those. The alias's other settings (`drop_params`, cache and structured output keys) do not apply to `/v1/messages`.

### Moving from old Bedrock key names

These old key names still work on an alias. Each use logs one warning at startup, for example `provider "bedrock" model "nova-lite": "aws_region_name" is deprecated, use "region"`. If a config names the model as `model: bedrock/<id>`, write `id: <id>` instead; Butter ignores `model`.

| Old | New |
|---|---|
| `model_id` | `inference_profile` |
| `aws_region_name` | `region` |
| `additional_drop_params` | `drop_params` |

An alias that sets both keys of one pair fails startup, even when the values are equal. The old names fail startup at provider level, and on a vertex entry.

### Bedrock chat requests

| Class | Parameters | Behaviour |
|---|---|---|
| Translated | `messages`, `max_tokens`, `max_completion_tokens` (wins over `max_tokens`), `temperature`, `top_p`, `stop`, `tools`, `tool_choice`, `stream`, `stream_options`, `response_format`, `reasoning_effort`, `thinking`, and the message fields `cache_control` and `thinking_blocks` | Sent to Converse. `cache_control_injection_points` is translated too when the alias sets `request_injection_points`. |
| Ignored | `model`, `provider`, `user`, `metadata`, `store`, `n: 1`, `logprobs: false`, `parallel_tool_calls: true`, `frequency_penalty: 0`, `presence_penalty: 0`, and any parameter whose value is `null` | Accepted; nothing is sent. |
| Rejected | `n` above 1, `logprobs: true`, `seed`, other values of `parallel_tool_calls` and the penalties, and any other parameter | 400 that names the parameter, unless the alias lists it in `drop_params`. |

A parameter in `drop_params` is removed before anything else reads it, `response_format`, `reasoning_effort` and `thinking` included. `cache_control` in `drop_params` removes every cache marker the client sent.

- With no `max_tokens` or `max_completion_tokens`, and no thinking budget (see [Bedrock reasoning](#bedrock-reasoning)), Butter sends no `maxTokens`, and Bedrock applies its own default. In December 2026, Converse requests with no `maxTokens` ended normally (`end_turn`) after 17,004 output tokens on Claude Sonnet 4.6 and 8,004 on Claude Haiku 4.5. So the default is above 4096 on both, and above 8192 on Sonnet 4.6. We have not measured its value, or checked other models or streaming (ConverseStream). `default_max_tokens` is not supported on Bedrock.
- `system` and `developer` messages become the Converse `system` field. Consecutive turns with the same role are merged, because Converse needs alternating roles.
- Content parts are `text` and `image_url`. An image must be a base64 data URI (`png`, `jpeg`, `gif` or `webp`); a remote image URL is a 400.
- `tool_choice`: `auto`, `required` and a named function become Converse `auto`, `any` and `tool`. `none` sends no tool choice.
- `tool` messages become tool results in the next user turn. Bedrock rejects tool history without a tool list, so a request with tool calls in its history always sends one: the client's `tools`, or, when there are none, one entry per tool name in the history with the schema `{"type": "object"}`.
- Tool schemas and tool-call arguments go to Bedrock as the client sent them, in key order. Butter checks that they are JSON. A schema that is not valid UTF-8 is a 400 that names the field. Duplicate keys and lone `\u` surrogates pass through, and Bedrock decides. Empty arguments are sent as `{}`.
- The response's `model` is the alias. `finish_reason` is `stop`, `length`, `tool_calls` or `content_filter` (Bedrock guardrails included).
- Tool-call `arguments`, in the body and in the stream, are Bedrock's bytes as sent: key order and large integers are kept, but the spacing can differ between body and stream. A call with no input has `arguments: "{}"`.

### Bedrock structured output

`response_format: {"type": "json_schema", ...}` takes one of two paths, set by the alias's `structured_output`:

| Path | Default for | Request |
|---|---|---|
| `native` | Claude 4.5 and later, and every other family | Converse `outputConfig.textFormat` with the schema, `name` and `description`. `strict` is ignored: Bedrock always holds the model to the schema. |
| `tool` | Claude older than 4.5, and Nova | A forced tool named `butter_structured_output`, with the schema and `description`. No `outputConfig` is sent. |

Butter reads the Claude version from `id` (never from `inference_profile`). An `id` it cannot read counts as older.

```json
"response_format": {
  "type": "json_schema",
  "json_schema": {"name": "city", "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}
}
```

Native path: Bedrock rejects an object schema that does not set `additionalProperties`, so Butter adds `"additionalProperties": false` to each object node that lacks it. It walks `properties`, `items` (one schema), `$defs`, `definitions`, `anyOf`, `allOf` and `oneOf`, and keeps the schema's key order. A schema that is not a JSON object is a 400.

Tool path:

- The schema's top level must be `"type": "object"`, because a tool input is an object. Otherwise the request is a 400.
- With no client tools (or `tool_choice: none`), the output tool is forced. With client tools, Converse gets `any`, so the model calls a client tool or the output tool. A named function from the client is kept.
- The output tool's input becomes `message.content`, as JSON text. It is not in `tool_calls`. `finish_reason` is `stop` when only the output tool was called, and `tool_calls` when a client tool was called.
- With client tools in the request, the model picks: the reply holds either the JSON or the client tool call, not both. In our live test Nova 2 Lite called the client tool and Nova Micro the output tool.
- Text the model writes before the output tool is dropped from the body. In a stream it has already been sent as content, and Butter cannot take it back. The output tool's input then streams as `delta.content`, as it arrives.
- The JSON is not checked against the schema. The model follows the tool schema as well as it can.
- `butter_structured_output` is reserved: a client tool with that name is a 400.
- `forced_tool_choice: auto` on an alias on the tool path fails startup, because the fallback needs a forced tool.
- If a Claude model before 4.5 does support native structured output, set `structured_output: native` on its alias. On a model without native support, the native path gets Bedrock's 400; on Nova it is `This model doesn't support the outputConfig field.`

`{"type": "json_object"}` and `{"type": "text"}` send nothing. Converse has no schema-free JSON mode, so the model returns JSON only when the prompt asks for it, possibly inside a code fence.

### Bedrock reasoning

| Client field | Claude 4.6 and later | Claude older than 4.6 | Nova | Other family |
|---|---|---|---|---|
| `reasoning_effort: low`, `medium`, `high` | `thinking: {type: adaptive, display: summarized}` and `outputConfig.effort` set to the value | `thinking: {type: enabled, budget_tokens: <budget>}` | `reasoningConfig: {type: enabled, maxReasoningEffort: <value>}` | 400 unless dropped |
| `reasoning_effort: xhigh`, `max` | same, effort as sent | same, with that level's budget | 400 | 400 unless dropped |
| `reasoning_effort: minimal` | same, effort `low` | same, with the `minimal` budget | effort `low` | 400 unless dropped |
| `reasoning_effort: none` | `thinking: {type: disabled}` | nothing (thinking is off by default) | `reasoningConfig: {type: disabled}` | 400 unless dropped |
| `thinking: {...}` | sent as `thinking`; `type: enabled` becomes `adaptive` (budget dropped, `display: summarized` unless set) | sent as is | 400 unless dropped | 400 unless dropped |

Budgets for Claude older than 4.6, which `thinking_budgets` overrides per level (each value must be between 1024 and 2147479551):

| Level | `minimal` | `low` | `medium` | `high` | `xhigh` | `max` |
|---|---|---|---|---|---|---|
| `budget_tokens` | 1024 | 1024 | 2048 | 4096 | 8192 | 16384 |

```yaml
providers:
  bedrock:
    thinking_budgets: {low: 2048, high: 8192}
```

- On Claude older than 4.6, max tokens must be above the budget. With no `max_tokens` or `max_completion_tokens`, Butter sends the budget plus 4096. A client value at or below the budget lowers the budget to that value minus 1. If that is under 1024, the request is a 400 that names both values.
- A client `thinking` object with `reasoning_effort` sends the client's object. Claude 4.6 and later also get the effort; older Claude does not. `thinking` with `reasoning_effort: none` is a 400.
- Butter does not check model-specific limits, such as a model that cannot turn thinking off or Nova's limits at high effort. Bedrock's error passes through.

Responses:

- `choices[0].message.reasoning_content` holds all reasoning text. `choices[0].message.thinking_blocks` holds `{"type": "thinking", "thinking": "...", "signature": "..."}` and `{"type": "redacted_thinking", "data": "<base64>"}` entries, in order. Both are absent when the model returned no reasoning.
- In a stream, each reasoning fragment is one chunk with `delta.reasoning_content` and `delta.thinking_blocks: [{"type": "thinking", "index": N, "thinking": "..."}]`, where `N` counts reasoning blocks from 0. A signature comes as `reasoning_content: ""` plus a block with `"thinking": ""` and `signature`. Redacted reasoning comes as a `redacted_thinking` block with `data`.
- To send reasoning back in a tool loop, put the `thinking_blocks` on the assistant message. Butter sends them unchanged at the start of that turn. `reasoning_content` on a request message is ignored, because it has no signature.
- `completion_tokens` includes reasoning tokens. Converse does not report them apart.

### Bedrock prompt caching

`cache_control: {"type": "ephemeral", "ttl": "5m"}` (`ttl` optional: `5m` or `1h`) is accepted on a content part (text or image), on a message whose `content` is a string, and on an entry of `tools`. Each marker becomes a Converse cache point right after the marked block or tool. Another `type` or `ttl` is a 400.

```json
{"role": "system", "content": [{"type": "text", "text": "<long instructions>", "cache_control": {"type": "ephemeral"}}]}
```

What each family can cache, and what `cache_control_mode` does with the rest:

| Family | `system` | `messages` | `tools` | `ttl` |
|---|---|---|---|---|
| Claude | yes | yes | yes | yes |
| Nova | yes | yes | no | no |
| other | no | no | no | no |

- `soft` (default) drops a marker the family cannot take, and sends no cache point for it. It drops a `ttl` the family cannot take and keeps the cache point.
- `strict` answers 400 with no Bedrock call, and names the marker, for example `tools[0].cache_control` or `messages[0].content[0].cache_control.ttl`.
- Butter decides by family, not by model. A Claude model that cannot cache returns Bedrock's error; list `cache_control` in that alias's `drop_params`. Injected markers survive `drop_params`, so also remove the alias's `cache_control_injection_points`.
- Butter does not check Bedrock's limits, such as checkpoints per request or minimum tokens. Bedrock's error passes through.

Injection points add markers for the client, so a client that sends no `cache_control` still gets cache hits:

```yaml
providers:
  bedrock:
    models:
      claude-haiku:
        id: us.anthropic.claude-haiku-4-5-20251001-v1:0
        cache_control_injection_points:
          - location: message
            role: system                # every system message
          - location: message
            index: -1                   # the last message; negative counts from the end
            control: {type: ephemeral, ttl: 1h}
          - location: tool_config       # the last tool
```

- Butter applies the points in config order, after `drop_params` and before translation. An injected marker then acts like a client marker in the same place.
- `index` counts the client's `messages` array, system messages included. It wins over `role`. An index outside the array skips the point.
- On a message with string content the marker goes on the message; with array content, on its last image or non-empty text part. A message with neither (an assistant turn with only tool calls) is skipped.
- A message the client already marked, on itself or on a part, is skipped, so the client's marker and `ttl` win. The same holds for `tool_config` when any tool has a marker.
- A request holds at most 4 markers, the client's included. Earlier points win. Butter never removes a client marker.
- `control` defaults to `{type: ephemeral}`.
- A point the family cannot take, or its `ttl`, is dropped in `soft` mode, with one warning at startup. In `strict` mode it fails startup.
- An unknown `location`, a `message` point with neither `role` nor `index`, a `role` other than `system`, `developer`, `user`, `assistant` or `tool`, a non-integer `index`, or a bad `control` fails startup.
- With `request_injection_points: true`, a request may send `cache_control_injection_points` in the same shape. It replaces the alias's points for that request, and the startup checks run on it under the alias's `cache_control_mode`: a 400 in `strict` mode, dropped in `soft` mode. When the key is off, the field is a 400 (`parameter "cache_control_injection_points" is not supported`) unless `drop_params` lists it. Client markers and the alias's points work together either way.
- Injection points do not apply to `/v1/messages`, embeddings, or unlisted models. Unlisted models use the provider's `cache_control_mode`.

### Bedrock usage

In the response body and the stream's usage chunk:

- `prompt_tokens` is Bedrock's `inputTokens` plus cache read and cache write tokens. Bedrock's `inputTokens` leaves cached tokens out, so Butter adds them back.
- `prompt_tokens_details.cached_tokens` and `cache_read_input_tokens` are the cache read tokens. `cache_creation_input_tokens` is the cache write tokens. Each is present when Bedrock reports it: Claude replies always carry them (0 when unused), Nova replies do not.
- `total_tokens` is `prompt_tokens + completion_tokens`.

App-key usage records `prompt_tokens` and output tokens (`completion_tokens`, which includes reasoning; see [App-key usage](#app-key-usage)) for chat and streaming chat, and `prompt_tokens` for embeddings. A streaming client needs no `stream_options` for this: when the request carries an app key, Butter turns the usage chunk on itself.

### Bedrock errors, timeouts and retries

- AWS errors keep Bedrock's HTTP status and message, so `retry_on` and failover work as for other providers. The message keeps the AWS SDK's prefix, such as `operation error Bedrock Runtime: Converse, https response error StatusCode: 400, RequestID: ...`.
- A call that fails after Bedrock's 200 reply gives a 504 on a timeout and a 502 on a bad reply, so `retry_on: [502, 504]` covers them.
- An exception event in a chat stream before any content (anything but the role chunk) is the request's error, with the status AWS gives that exception: 429 throttling, 424 model stream error, 500, 503 or 400. So `retry_on` and failover apply, and the client sees nothing of that attempt.
- Any other error in the middle of a stream, after the first chat content or in a `/v1/messages` stream, ends the stream (a chat stream without `[DONE]`). Chunks already sent stay sent, and there is no failover.
- Bedrock calls use Butter's shared HTTP client (HTTP/1.1, one connection per concurrent call, up to 1024 idle connections per host). `server.write_timeout` is its idle timeout: it bounds connect, TLS and the wait for each read from Bedrock, not the length of a stream. The provider's `timeout` replaces it for Bedrock.
- The AWS SDK makes up to `max_attempts` attempts per call (default 3), and each attempt can wait out the timeout, plus the SDK's backoff between attempts. In our live test, `timeout: 50ms` with `max_attempts: 2` gave the 504 after about 1.9 s. Butter's failover then repeats the whole call for each `retry_on` retry, so the counts multiply: `max_attempts: 3` with 2 attempts in Butter can make 6 calls. Set `max_attempts: 1` to leave retries to Butter.
- AWS SDK log lines go to Butter's log with `provider=<name>` and `source=aws-sdk`: SDK warnings at WARN, the rest at DEBUG.

### Bedrock embeddings

| Family | Calls | Inputs per request | `dimensions` | Usage |
|---|---|---|---|---|
| Cohere Embed v3 (`cohere.embed-english-v3`, `cohere.embed-multilingual-v3`) | one | up to 96 | 400, unless dropped | `X-Amzn-Bedrock-Input-Token-Count` header |
| Cohere Embed v4 (`cohere.embed-v4:0`) | one | up to 96 | sent as `output_dimension` | the same header |
| Titan Text Embeddings v2 (`amazon.titan-embed-text-v2:0`) | one per input, 8 at a time | up to 2048 | sent as `dimensions` | `inputTextTokenCount`, summed |

- `input` is a string or an array of strings. Token arrays and an empty array are a 400.
- Cohere's `input_type` is the client's `input_type`, else `search_document`.
- `encoding_format: base64` returns base64 of little-endian float32, as OpenAI does. Other request fields are ignored.
- `drop_params` takes `encoding_format`, `dimensions` and `input_type`. A dropped `encoding_format` returns float arrays.
- One Titan request can make up to 2048 calls to Bedrock. Rate limits count Butter requests, not those calls. The first failed call cancels the rest and fails the request with its status, and a failover retry runs the whole fan-out again.
- A Claude or Nova alias on `/v1/embeddings` is a 400. So is an alias whose `id` names no known embeddings family; set `id` to the foundation model ID.
- The response's `model` is the alias.

### Bedrock limits

Bedrock's own errors pass through as they are. These are the ones we have seen, and other limits to know:

- Claude Sonnet 5.5 rejects `tool_choice` `required` and a named function: `type "tool" and "any" are not supported for this model`. Set `forced_tool_choice: auto` on its alias to send them as `auto`. Claude Haiku 4.5 and Nova accept both.
- Claude Sonnet 5.5's adaptive thinking often returns no reasoning for a simple prompt, even at `high`.
- Nova 2 Lite returns its reasoning as the text `[REDACTED].`, with no signature.
- Nova rejects a cache point after a tool, and any cache `ttl`. That is why the family table lists neither.
- Images must be base64. Documents, video, citations, guardrail config and Cohere image embeddings are not supported.

### If you are moving from another proxy

Butter's request and response fields follow the conventions other OpenAI-compatible proxies use for Bedrock (`reasoning_content`, `thinking_blocks`, `cache_control`, `cache_control_injection_points`). These differences remain:

- Butter picks the structured output path from the family, the Claude version and `structured_output`, not from a per-model table. It does not retry on the tool path when Bedrock rejects the native form. Its output tool is `butter_structured_output`, and it always streams.
- Injection points: `index` must be an integer, client markers over the cap of 4 are not trimmed, and there is no global default `ttl`.
- `reasoning_effort: xhigh` and `max` are sent to older Claude with those levels' budgets, and Bedrock answers.
- A client `thinking` object is not adjusted on Claude older than 4.6: Butter does not raise a budget below 1024, does not set max tokens, and does not turn `adaptive` into a budget.
- Butter does not drop `thinking` when a tool loop leaves out `thinking_blocks`. Bedrock decides.
- Usage has no `reasoning_tokens` and no `prompt_tokens_details.cache_creation_tokens`, and `total_tokens` is `prompt_tokens + completion_tokens`. Redacted reasoning `data` is base64 of Bedrock's bytes; it round-trips through Butter.

## Google Cloud Vertex AI

A provider entry with `type: vertex` is one Google Cloud project and one service account. The name is free: routes, app-key scopes, metrics and `/native/{provider}/*` use it. Several entries may share a project.

| Butter endpoint | Vertex API |
|---|---|
| `POST /v1/chat/completions` (Gemini, streaming and not) | OpenAI-compatible `endpoints/openapi/chat/completions` |
| `POST /v1/chat/completions` (Claude, streaming and not; see [Claude chat](#claude-chat)) | `publishers/anthropic/models/{id}:rawPredict` and `:streamRawPredict` |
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
| `default_max_tokens` | provider, alias | Claude chat: `max_tokens` when the client sends none. See [Claude chat `max_tokens`](#claude-chat-max_tokens). |
| `thinking_budgets` | provider | Claude chat: `budget_tokens` per `reasoning_effort` level for Claude older than 4.6, as in [Bedrock reasoning](#bedrock-reasoning). |
| `structured_output`, `forced_tool_choice`, `cache_control_injection_points`, `request_injection_points` | alias | Claude chat, as on Bedrock. See [Claude chat](#claude-chat). |
| `base_url` | provider | Replaces the scheme and host of every Vertex URL. For tests against a mock. |

An alias value replaces the provider value; lists are not merged, and an empty list on an alias clears the provider's list. `keys`, `model_map` and `credential_mode: passthrough` on a vertex entry fail startup. So do `inference_profile`, `cache_control_mode`, `timeout` and `max_attempts`, and a Claude chat key on an alias whose publisher is not `anthropic`. `default_max_tokens` on the provider is allowed beside Gemini aliases and does not apply to them. A changed entry applies on [hot reload](#hot-reload).

### Aliases and cost isolation

Clients send the alias as `model`. Each provider in the alias's route maps it to its own upstream model and region, so failover moves the call to the next project. A route can also list a non-Vertex provider that accepts the alias name, such as Bedrock with an alias of the same name under its `models`.

A vertex provider serves only its listed aliases. Unless `allow_unlisted_models` is on, any other model name gets a 404 with no upstream call, also when the client names the provider in the request's `provider` field.

Cost isolation comes from the route: an alias routes to one team's project, so its spend lands there. Scope each consumer's app key to its aliases with `allowed_models`. Keep `allowed_providers` out of consumer keys, so provider names stay internal and can change. A second project in a route is billed whenever failover reaches it, so list only projects that may carry that team's spend.

Gemini chat and `/v1/messages` responses carry the upstream's `model` value, not the alias, because the body is relayed as bytes. Claude chat and embeddings responses are translated and carry the alias. Metrics and the cache key use the alias. `/v1/models` lists an alias only when it has a route under `routing.models`.

Gemini's `completion_tokens` leaves out reasoning tokens. The body keeps Google's numbers, and app-key usage adds the reasoning tokens to output: see [App-key usage](#app-key-usage).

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

### Claude chat

A Claude alias (an `id` whose publisher is `anthropic`) serves `POST /v1/chat/completions`, streaming and not. Butter translates the OpenAI body to an Anthropic Messages body, sends it to `:rawPredict` or `:streamRawPredict`, and translates the reply and each stream event back. This path is a translation, not a byte relay. `/v1/messages` on Vertex is not changed.

Claude chat on Vertex follows Anthropic's documented Messages API and has not yet been checked against a live project. If Vertex differs, three alias keys work around it: `structured_output: tool` if the native schema is refused, `drop_params` for a parameter Vertex refuses (such as `reasoning_effort` or `cache_control`), and `default_max_tokens` if the default is refused.

For Claude, this path accepts and refuses the same requests as Bedrock chat, and gives the same response and chunk shapes. This matters for failover: Butter moves a request to the next provider after any error that is not in `retry_on`, a 400 included, so a request only one provider accepted would always run on that one. The Bedrock sections apply as written:

- [Chat requests](#bedrock-chat-requests): parameter classes, `drop_params`, roles, base64 images only, tools and tool history.
- [Structured output](#bedrock-structured-output): native on Claude 4.5 and later, the `butter_structured_output` tool before. The native path sends the schema in `output_config.format`, without its `name` and `description`, because that field has no place for them.
- [Reasoning](#bedrock-reasoning), with `thinking_budgets` on the vertex provider.
- [Prompt caching](#bedrock-prompt-caching): markers, `ttl`, injection points and `request_injection_points`. There is no `cache_control_mode`: Claude caches at every site, so both modes would act the same.
- [Usage](#bedrock-usage), from Anthropic's `input_tokens`, `cache_read_input_tokens` and `cache_creation_input_tokens`. App-key usage is recorded, streaming and not.
- [Stream errors](#bedrock-errors-timeouts-and-retries): an `error` event before any content is the request's error, with its error type's status (529 for `overloaded_error`, 429 for `rate_limit_error`), so `retry_on` and failover apply. After the first content it ends the stream without `[DONE]`, and there is no failover.

Differences from Bedrock that a client can see:

- `max_tokens` when the client sends none: Butter sends a default, from Claude 4 the model's maximum output (see [Claude chat `max_tokens`](#claude-chat-max_tokens)). Bedrock, with no thinking budget, sends nothing and AWS applies its own default, which we have not measured (see [Bedrock chat requests](#bedrock-chat-requests)), so the same request can stop at a different length on each.
- `id` is `chatcmpl-` plus Anthropic's message ID. `model` is the alias on both.
- Redacted reasoning `data` is Anthropic's string as sent, and Bedrock's is base64 of Bedrock's bytes. We have not checked that the two match.
- An upstream 4xx or 5xx keeps its status. The message is the upstream's `error.message`, after `vertex provider "<name>": `. A `/v1/messages` client still gets the raw Anthropic body.

An unlisted Claude name under `allow_unlisted_models` gets chat too, with the provider's `drop_params`, `thinking_budgets` and `default_max_tokens`, and no injection points. For which locations serve which Claude models, see [Regions](#regions).

One alias on Bedrock and Vertex, with Vertex first:

```yaml
providers:
  bedrock:
    region: us-east-1
    max_attempts: 1
    models:
      claude-haiku:
        id: us.anthropic.claude-haiku-4-5-20251001-v1:0
        cache_control_injection_points:
          - {location: message, role: system}
  vertex-team-a:
    type: vertex
    project: my-project-a
    credentials_env: VERTEX_SA_TEAM_A
    region: us-east5
    models:
      claude-haiku:
        id: claude-haiku-4-5@20251001
        default_max_tokens: 16000         # cap answers when the client sends no max_tokens
        cache_control_injection_points:   # same points on every leg of the route
          - {location: message, role: system}

routing:
  models:
    claude-haiku:
      providers: [vertex-team-a, bedrock]
      strategy: priority
  failover:
    enabled: true
    retry_on: [429, 500, 502, 503, 504]
```

### Claude chat `max_tokens`

The Messages API requires `max_tokens`. Butter sends:

1. The client's `max_completion_tokens`, else its `max_tokens`, unchanged. Butter never lowers or replaces a client value. A value above the model's limit gets the upstream's 400.
2. Else the alias's `default_max_tokens`, else the provider's.
3. Else a default read from the Claude version in `id`. From Claude 4 it is the model's maximum output: 128000 for 4.6 and later; 64000 for 4.0 to 4.5, but 32000 for Opus 4 and Opus 4.1. Older Claude, or an `id` with no readable version, gets 4096. A listed alias in the last case with no `default_max_tokens` logs one warning at startup.

With a thinking budget on Claude older than 4.6, from `reasoning_effort` or a client `thinking` object with `budget_tokens`, and no client value, Butter sends the larger of that default and the budget plus 4096. With a client value, the budget fits it as on Bedrock.

- Cost: a request with no `max_tokens` can run to the model's maximum, as the same request would on an OpenAI model. Set `default_max_tokens` to cap it.
- A long answer that is not streamed sends nothing until it is done, and `server.write_timeout` ends an upstream call that is silent for that long. Stream long answers, or raise the timeout.
- On Claude older than 4.5 (Opus 4, Opus 4.1, Sonnet 4), the prompt plus `max_tokens` must fit the context window. A prompt near the window then gets a 400 that a smaller value would avoid, and with failover that 400 moves the request to the next provider. Set a lower `default_max_tokens` on those aliases. Anthropic documents that Claude 4.5 and later accept the sum above the window and stop with `finish_reason: length`; we have not checked this on Vertex.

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
│       ├── oaichat/             Shared OpenAI chat request parse and response writers for translating providers
│       ├── anthropicchat/       OpenAI chat to and from the Anthropic Messages API (Vertex Claude chat)
│       ├── openai/              OpenAI provider
│       ├── anthropic/           Anthropic provider (format translation)
│       ├── azureopenai/         Azure OpenAI provider (api-key auth, deployment URLs)
│       ├── bedrock/             AWS Bedrock provider (SigV4, Converse, embeddings, AnthropicNativeHandler)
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
