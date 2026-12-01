# Terrifix Mesh — Local Inference Gateway

A small, locally deployable inference gateway built with FastAPI, vLLM and Docker Compose.

## 1. Architecture

The application consists of three components:

- **Chat interface:** Browser-based chat interface that communicates with the gateway.
- **FastAPI Gateway:** Handles client authentication, request forwarding, error responses and streaming.
- **vLLM:** Long-running inference server exposing an OpenAI-compatible API.

Only the gateway is published to the host. The inference server is accessible exclusively through the private Docker network.

![Chat interface](docs/chat-interface.png)

## 2. Requirements

- Docker Desktop or Docker Engine.
- Docker Compose v2.
- Python-compatible CPU hardware supported by the selected vLLM image.
- Internet connectivity for the initial model download.
- Sufficient RAM for the model and container runtime.

## 3. Installation

Clone the repository:

```bash
git clone https://github.com/Samuel-Adeyeye/platform-engineering-task.git
cd platform-engineering-task
```

Create your environment file:

```bash
cp .env.example .env
```

Configure two independent credentials:

- MESH_API_KEY: Client-to-gateway authentication.
- VLLM_API_KEY: Gateway-to-inference-server authentication.

Configure the architecture-compatible, version-pinned vLLM CPU image.

## 4. Run

Start the application:

```bash
docker compose up --build
```

Open:

http://localhost:8080

Enter the MESH_API_KEY to start chatting.

## 5. API Endpoints

| Method | Endpoint | Authentication |
|---|---|---|
| GET | /health | No |
| GET | /live | No |
| GET | /v1/models | Yes |
| POST | /v1/chat/completions | Yes |

The chat completions endpoint supports both streaming and non-streaming responses.

## 6. Security decisions

The gateway is the only published application service.

The vLLM container has no published host port.

Client credentials are verified at the gateway and are never forwarded upstream.

The gateway injects its own internal vLLM credential.

The browser only receives the client credential. The internal inference-server credential remains in the backend environment.

The initial implementation uses environment-based static API keys. This is sufficient for a single-user demonstration but is not a complete production identity or tenancy system.

## 7. Proxy design

I chose a pass-through proxy.

The gateway forwards the OpenAI-compatible request body to vLLM without rebuilding the request schema.

Advantages:
- Preserves upstream compatibility.
- Reduces duplicated validation logic.
- Makes streaming straightforward.
- Reduces maintenance as the inference API evolves.

Trade-offs:
- Less control over request and response normalisation.
- Backend-specific errors can reach clients.
- Additional validation and policy enforcement will be required for production.

## 8. Known limitations

- Static single-user authentication.
- No multi-tenant isolation.
- No rate limiting or usage metering.
- No distributed inference or backend failover.
- No automatic recovery of an interrupted generation stream.
- Limited protection against excessive context lengths and concurrent requests.
- Context length is capped at 512 tokens and KV cache memory utilization is set to 40% (`--gpu-memory-utilization 0.4`) to fit within the available RAM of a small Docker VM. The original 2048-token cap caused the vLLM engine to fail on startup by attempting to pre-allocate ~4.9 GiB for the KV cache against ~3.9 GiB of free RAM. A host with more RAM can raise `--max-model-len` and `--gpu-memory-utilization` accordingly.
- vLLM runs in eager mode (`--enforce-eager`) to avoid PyTorch Inductor compilation. Without this flag, vLLM performs two compilation phases on startup — an AOT warmup pass and a post-warmup Inductor pass — which together took 45+ minutes on a single CPU core and consistently exceeded the healthcheck window. Eager mode skips both phases entirely; startup is weight loading only (~5 minutes). Increasing Docker Desktop CPU allocation improves inference throughput via OpenMP parallelism without affecting startup time. To re-enable compiled mode, remove `--enforce-eager`; compiled artefacts are cached in the `vllm-compile-cache` Docker volume so only the first run after the change pays the compilation cost.
- The vLLM healthcheck uses the `/health` endpoint. The original `compose.yaml` used `/health_generate`, which does not exist in this version of vLLM and caused the healthcheck to return 404 on every probe, keeping the container permanently in `starting` state.
- CPU inference is intended for functional validation, not production performance.

The first operational bottlenecks are expected to be CPU inference throughput, memory consumption under concurrent requests, and long-context workloads.

A restart of the inference container terminates active upstream generation streams.

## 9. What I would improve with another week

1. Introduce per-tenant API keys and key rotation.
2. Add request-level usage accounting.
3. Introduce rate limits and concurrency controls.
4. Add structured logging and distributed request tracing.
5. Add configurable request and context limits.
6. Improve graceful shutdown and upstream cancellation handling.
7. Add integration and load testing.
8. Introduce TLS and a proper secrets-management mechanism.
9. Improve upstream error normalisation and observability.

## 10. AI assistance disclosure

I used ChatGPT as an engineering assistant during the architecture planning and initial implementation process.

I reviewed the generated suggestions, adapted the implementation to the assessment requirements, and validated the important behaviours through local testing, including authentication, network isolation, streaming and failure handling.

The final implementation decisions and remaining limitations are documented above.

