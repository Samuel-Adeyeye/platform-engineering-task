# Inference Platform Engineering Appendix

**Scope:** Proposed extensions to the inference gateway  
**Status:** Design proposal — these capabilities are not claimed as implemented in the current take-home  
**Baseline:** FastAPI gateway in front of a private vLLM server, with an OpenAI-compatible client interface

---

## 1. Monitoring framework for inference metrics from vLLM

### Objective

Provide operational visibility into model-serving health, latency, throughput, capacity, and failure modes. Monitoring should answer four questions:

1. Is the inference service available and able to generate?
2. Are users receiving responses within the expected latency targets?
3. Is the engine approaching a resource or queueing limit?
4. Are errors concentrated in the gateway, model server, or a particular model/backend?

### Proposed architecture

```text
Clients
   |
   v
FastAPI Gateway --------------------> Gateway metrics / traces
   |
   v
Private inference backend
   |
   +---- vLLM /metrics
   |
   +---- Host and container metrics
             |
             v
       Prometheus
             |
       +-----+------+
       |            |
       v            v
    Grafana     Alertmanager
```

**Components**

- **vLLM metrics endpoint:** Scrape the backend's Prometheus-compatible `/metrics` endpoint from inside the private Docker network. Do not publish it directly to the public/client-facing interface.
- **Prometheus:** Scrape gateway, inference backend, and host/container exporters on a configurable interval.
- **Grafana:** Dashboards for service health, latency, throughput, queueing, and resource saturation.
- **Alertmanager:** Route actionable alerts to the team's notification channel.
- **OpenTelemetry (proposed):** Add trace propagation at the gateway and instrument request lifecycle spans. Keep traces sampled and avoid recording prompts, completions, credentials, or other sensitive payloads by default.

### Metrics to collect

| Area | Metrics | Why they matter |
|---|---|---|
| Availability | Backend readiness, gateway health, scrape success, restart count | Distinguishes a live process from a model that is actually ready |
| Request latency | End-to-end latency, queue time, time to first token (TTFT), time per output token (TPOT), inter-token latency | Separates queueing, prefill, and decode bottlenecks |
| Throughput | Requests/sec, prompt tokens/sec, generated tokens/sec, completed requests | Measures useful serving capacity |
| Concurrency | Running, waiting, and swapped requests; active streams | Reveals saturation and queue growth |
| KV cache | KV-cache usage, prefix-cache queries/hits, preemption counts | Helps identify memory pressure and cache effectiveness |
| Reliability | 4xx/5xx rates, timeouts, rejected/admission-limited requests, aborted streams | Exposes failure patterns and overload |
| Host/container | CPU utilization, memory/RSS, disk, network, throttling, process restarts | Correlates engine behaviour with infrastructure constraints |
| GPU (GPU deployments) | GPU utilization, memory, power, temperature, throttling | Identifies accelerator saturation and hardware limits |

vLLM exposes engine- and request-level metrics through its Prometheus-compatible endpoint. Important metric families include request latency, TTFT, inter-token latency, queue time, running/waiting requests, KV-cache usage, token counters, and prefix-cache statistics. Exact names and availability can vary by vLLM version and engine configuration; dashboards should be version-aware rather than assuming every metric exists.

### Gateway-level instrumentation

The gateway should add its own metrics because backend metrics alone do not describe the complete client experience:

- `gateway_requests_total{route,method,status_code,backend}`
- `gateway_request_duration_seconds{route,backend}`
- `gateway_stream_disconnects_total{backend}`
- `gateway_upstream_errors_total{backend,error_class}`
- `gateway_auth_failures_total`
- `gateway_inflight_requests{backend}`
- `gateway_request_tokens` and `gateway_response_tokens`, when reliable usage data is available

Use bounded labels such as route, backend, status class, and deployment. Do **not** use user IDs, API keys, request IDs, prompt text, adapter paths, or arbitrary model input as Prometheus labels; those create high-cardinality series and can expose sensitive information. Put correlation IDs in structured logs or traces instead.

### Initial dashboards and alerts

**Dashboard panels**

1. Request rate and success/error rate.
2. p50/p95/p99 end-to-end latency.
3. p50/p95 TTFT and TPOT.
4. Input and output token throughput.
5. Running versus waiting requests.
6. KV-cache utilization and preemptions.
7. CPU, memory, disk, and (where applicable) GPU utilization.
8. Backend readiness, restarts, and gateway-to-backend failures.

**Example alert conditions** (thresholds must be calibrated from a representative load test and agreed SLOs):

- Backend readiness is false for a sustained period.
- p95 TTFT or end-to-end latency breaches its SLO for several consecutive windows.
- 5xx or timeout rate rises above the error budget.
- Waiting requests continue to grow while throughput is flat.
- KV-cache utilization remains near saturation or preemptions rise sharply.
- Container memory approaches its limit, or the process restarts repeatedly.
- Prometheus cannot scrape a backend or exporter.

For histogram metrics, calculate quantiles from histogram buckets in Prometheus rather than averaging precomputed per-instance percentiles.

### Rollout

1. Enable and verify vLLM `/metrics` on the private network.
2. Instrument gateway request lifecycle and upstream outcomes.
3. Add Prometheus and Grafana to the Compose/deployment environment.
4. Build a small dashboard around latency, throughput, queueing, cache, and errors.
5. Load-test at increasing concurrency and establish baseline distributions.
6. Set SLOs and alert thresholds from measured behaviour, not arbitrary defaults.

---

## 2. Supporting multiple inference backends behind one proxy

### Objective

Allow clients to keep using one stable API while the platform can route requests to vLLM, SGLang, or NVIDIA TensorRT-LLM. The gateway should not need to know the internal implementation details of each engine.

### Proposed architecture

```text
                    OpenAI-compatible API
                            |
                            v
                    FastAPI Gateway
                            |
                  Model / Backend Registry
                            |
                    Routing Policy
                            |
              Backend Adapter Interface
                 /          |          \
                v           v           v
             vLLM         SGLang     TensorRT-LLM
             adapter      adapter      adapter
                \           |           /
                 \          |          /
                  Normalized responses
                            |
                            v
                         Client
```

### Backend adapter contract

Define a small internal interface that every backend adapter must implement:

```python
class InferenceBackend:
    async def health(self) -> BackendHealth: ...
    async def list_models(self) -> list[ModelInfo]: ...
    async def chat_completion(self, request: ChatRequest): ...
    async def stream_chat_completion(self, request: ChatRequest): ...
    async def metrics_target(self) -> MetricsTarget | None: ...
```

The adapter owns backend-specific details:

- URL and authentication configuration.
- Request translation where the backend's API differs.
- Streaming protocol parsing and conversion.
- Error normalization.
- Health/readiness checks.
- Model and capability discovery.
- Backend-specific timeout and retry behaviour.

Where possible, use each engine's OpenAI-compatible endpoint to minimize translation. Do not assume complete feature parity: tool calling, structured outputs, multimodal input, token usage, cancellation, and sampling parameters may differ by backend and version.

### Model registry and routing

Maintain a configuration-backed registry that maps a public model name to an inference deployment:

```yaml
models:
  small-chat:
    backend: vllm
    upstream_model: mesh-small
    endpoint: http://vllm:8000
    capabilities:
      streaming: true
      tools: false
      structured_output: false

  low-latency-chat:
    backend: sglang
    upstream_model: mesh-chat
    endpoint: http://sglang:30000
    capabilities:
      streaming: true
      tools: true
      structured_output: true

  gpu-production-chat:
    backend: tensorrt_llm
    upstream_model: mesh-gpu
    endpoint: http://trtllm:8000
    capabilities:
      streaming: true
      tools: false
      structured_output: false
```

This is illustrative configuration, not a claim that the three deployments expose identical capabilities or ports. Actual values should be set from the selected engine deployment and verified at startup.

Routing can initially be explicit (`model` selects a configured deployment). Later, policy-based routing can consider hardware availability, model capability, latency target, cost, tenant policy, and backend health.

### Important design decisions

- **Stable external contract:** Keep the client-facing OpenAI-compatible routes independent of the selected engine.
- **Capability negotiation:** Validate requested features against the selected model's declared capabilities and return a clear unsupported-feature error rather than silently dropping parameters.
- **Health-aware routing:** Remove unhealthy deployments from new-request routing; restore them only after readiness succeeds.
- **Timeouts and cancellation:** Apply connect, request, and stream idle timeouts. Propagate client disconnects to the upstream where supported.
- **Retries:** Retry only when it is safe to do so, generally before generation has begun. Do not transparently replay a partially delivered stream because this can duplicate or change generated content.
- **Isolation:** Keep backend credentials and endpoints private. The gateway owns client authentication and creates backend-specific upstream credentials.
- **Versioned adapters:** Pin and test adapter behaviour against supported engine versions.

### Phased implementation

1. Extract the current vLLM HTTP logic from the route handler into a `VLLMAdapter`.
2. Define shared request, response, error, health, and capability models.
3. Add a backend registry loaded from environment/configuration.
4. Add an SGLang adapter and run the same contract tests against it.
5. Add a TensorRT-LLM adapter, validating the exact serving API and streaming semantics of the chosen TensorRT-LLM deployment.
6. Add health-aware routing and optional weighted routing only after correctness tests pass.

**Key trade-off:** An adapter layer creates a little more code and testing responsibility, but prevents backend-specific logic from spreading through API routes and client applications.

---

## 3. Proposed CPU inference optimization framework

### Objective

Improve CPU inference throughput and latency through measured, repeatable tuning rather than changing several runtime settings at once. CPU serving should be treated as a distinct deployment profile, not as a GPU configuration with the accelerator removed.

### Optimization layers

#### A. Establish a reproducible baseline

Record:

- CPU model, physical cores, logical cores, NUMA topology, RAM, and memory bandwidth where available.
- OS, kernel, container runtime, vLLM version, model revision, tokenizer, and quantization.
- Context length, input/output token distribution, concurrency, and request mix.
- Time to first token, time per output token, end-to-end latency, tokens/sec, and peak RSS.

Use a repeatable serving benchmark with both short and long prompts, several output lengths, and increasing concurrent requests. Report p50/p95/p99 latency and throughput together; optimizing only tokens/sec can make interactive latency worse.

#### B. CPU topology and thread placement

- Inspect physical/logical core mapping and NUMA nodes (`lscpu`, `numactl --hardware`).
- Allocate sufficient physical cores to the API server, scheduler/engine, workers, and operating system.
- Tune OpenMP thread count and thread binding; avoid oversubscribing physical cores with too many worker and BLAS/OpenMP threads.
- Keep worker memory and CPU placement NUMA-local where possible.
- In containers, set CPU and memory limits deliberately and verify that affinity settings are respected.

For vLLM CPU, evaluate its CPU thread-binding configuration (including `VLLM_CPU_OMP_THREADS_BIND`) and confirm actual placement with OS-level tools. Defaults are a starting point, not a substitute for measurement.

#### C. Model and numerical representation

- Start with a model sized for the available RAM and target latency.
- Benchmark supported weight quantization formats (for example, INT8 or lower-bit formats where the model/runtime combination supports them).
- Validate quality on a fixed evaluation set after every quantization change.
- Prefer optimized CPU kernels and supported runtime/model combinations over assuming that a smaller checkpoint alone guarantees faster serving.

Quantization is a quality/performance trade-off. Compare task quality, memory footprint, prompt processing speed, and generation speed before selecting a production format.

#### D. Scheduler and batching

Tune one parameter at a time:

- Maximum number of concurrent sequences.
- Maximum batched tokens.
- Maximum model context length.
- Chunked prefill, if supported and beneficial for the selected runtime/version.
- Admission control and queue limits.

Larger batches can improve aggregate throughput but may increase queueing and TTFT. Use workload-specific benchmarks to select a latency/throughput operating point.

#### E. Memory and KV cache

- Budget model weights, runtime overhead, activations, and KV cache against physical RAM.
- Set KV-cache capacity conservatively and monitor RSS and swapping.
- Avoid memory overcommit and container OOM kills.
- Test context length and concurrency together because both affect KV-cache demand.

For vLLM CPU, inspect the current CPU installation guidance for `--kv-cache-memory-bytes` and CPU KV-cache settings. Older environment variables may be deprecated; use the setting documented for the pinned release.

#### F. Gateway and application overhead

- Reuse asynchronous HTTP connections.
- Avoid unnecessary serialization and response buffering, especially for streaming.
- Stream tokens/chunks to clients as they arrive.
- Apply request size, context, concurrency, and queue limits.
- Keep CPU-heavy tokenization or preprocessing from blocking the event loop.

### Benchmark and promotion loop

```text
Baseline
   |
   v
Change one variable
   |
   v
Run fixed workload + quality evaluation
   |
   v
Compare latency / throughput / memory / quality
   |
   +---- Regression? ----> Revert
   |
   v
Record winning configuration
   |
   v
Repeat
```

Promote a configuration only when it improves the agreed objective without unacceptable quality loss or resource instability. Keep benchmark datasets, runtime versions, model revisions, and configuration files under version control so results are reproducible.

---

## 4. Dynamic LoRA serving on GPU

### Objective

Serve multiple task- or tenant-specific LoRA adapters over a shared base model, selecting the adapter per request without loading a separate full model for every task.

### Proposed architecture

```text
                Admin / Model Operations API
                           |
                  AuthN + AuthZ + Audit
                           |
                    Adapter Registry
                           |
                  Artifact Validation
                           |
                 Shared Adapter Storage
                           |
                   Inference Gateway
                           |
                 Model + Adapter Resolver
                           |
                  GPU Inference Runtime
                    (vLLM initially)
                           |
                  Base model + selected
                     LoRA adapter
```

### Adapter lifecycle

1. **Register:** An authorized operator registers an adapter identifier, base-model compatibility, rank, version, checksum, storage location, and intended access scope.
2. **Validate:** Verify artifact provenance, file integrity, supported architecture, target modules, rank limits, and compatibility with the deployed base model.
3. **Stage:** Place the immutable adapter artifact in controlled shared storage accessible to the inference workers.
4. **Load:** A privileged control-plane operation asks the GPU runtime to load the adapter.
5. **Serve:** The gateway resolves a public model/adapter alias to an approved adapter identifier. The inference request selects that adapter while sharing the base model.
6. **Observe:** Track adapter load status, load latency, request count, errors, memory pressure, and per-adapter latency/throughput.
7. **Retire:** Mark an adapter unavailable for new requests, wait for in-flight requests to finish, then unload it and retain the artifact according to the retention policy.

### vLLM implementation path

For a first GPU implementation, use vLLM's LoRA support:

- Enable LoRA serving and configure a maximum supported rank.
- Configure the maximum number of adapters that may participate in a batch (`max_loras`) and the maximum number of resident adapters (`max_cpu_loras` where applicable to the selected release/runtime).
- Make adapter names available as model identifiers in the serving API.
- Use a controlled adapter registry to map public aliases to approved adapter artifacts.
- Test concurrent requests using different adapters and the base model.

vLLM documents runtime adapter load/unload endpoints and filesystem/resolver-based loading. Its documentation warns that enabling runtime updates exposes a security-sensitive management surface and should not be enabled for untrusted users or exposed directly as a public API.

### Security and reliability controls

- Never allow an arbitrary client to submit a filesystem path or URL for an adapter to load.
- Keep load/unload operations behind a separate, strongly authenticated and authorized control plane.
- Validate artifact checksums and provenance; use immutable, versioned adapter artifacts.
- Enforce base-model compatibility, rank, target-module, and tenant-access checks.
- Maintain an allowlist of adapters a tenant may invoke.
- Do not unload an adapter while requests are using it; use a drain/reference-count strategy.
- Define memory budgets, resident-adapter limits, eviction policy, and load-rate limits.
- Audit every registration, load, unload, and access-policy change.
- Treat adapters as executable model inputs with supply-chain risk; only load trusted artifacts.

### Rollout

1. Start with one GPU, one base model, and two known-good adapters.
2. Load adapters at startup and route requests by adapter/model alias.
3. Measure adapter switching overhead, throughput, memory use, and concurrent mixed-adapter traffic.
4. Add privileged runtime load/unload with validation and audit logging.
5. Add residency limits and an eviction/draining policy.
6. Expand to multiple replicas only after defining how adapter artifacts are distributed and how registry state stays consistent.

TensorRT-LLM also has LoRA capabilities, but the engine build/runtime configuration and supported adapter formats must be validated for the selected TensorRT-LLM release. The gateway should expose the same logical adapter-selection contract while allowing each backend adapter to implement its own loading and routing mechanism.

---

## 5. Suggested implementation sequence

| Phase | Deliverable | Exit criteria |
|---|---|---|
| 1 | vLLM and gateway monitoring | Metrics scraped; dashboard shows health, latency, throughput, queue, cache, and errors |
| 2 | Backend adapter abstraction | Existing vLLM behaviour passes contract tests through the adapter |
| 3 | SGLang integration | Same client contract and streaming/error tests pass |
| 4 | TensorRT-LLM integration | Supported API features and operational behaviour are validated on NVIDIA GPU infrastructure |
| 5 | CPU benchmark/tuning profile | Reproducible benchmark report with selected configuration and quality checks |
| 6 | Dynamic LoRA on GPU | Secure adapter lifecycle, multi-adapter request tests, memory controls, and audit trail |

These are independent workstreams in principle. The order above prioritizes observability and a stable abstraction before expanding runtime choices and adapter lifecycle complexity.

---

## 6. Scope and assumptions

- This appendix describes a proposed direction; it does not claim that Prometheus, Grafana, SGLang, TensorRT-LLM, CPU tuning automation, or dynamic LoRA have been implemented in the current take-home.
- vLLM is the implemented baseline. SGLang and TensorRT-LLM are proposed additional backends.
- TensorRT-LLM is primarily a GPU-oriented NVIDIA inference stack; it is not a replacement CPU backend in this proposal.
- CPU optimization depends heavily on the processor, memory topology, model architecture, quantization support, and workload. No performance improvement is claimed without benchmarking.
- Engine metrics and supported API features vary by release. Pin versions and test the adapter/capability matrix during upgrades.

---

## References

The following official documentation informed this proposal. Exact metric names, flags, and API behaviour should be checked against the versions pinned for a deployment.

1. [vLLM — Metrics design](https://docs.vllm.ai/en/latest/design/metrics/)
2. [vLLM — Production metrics](https://docs.vllm.ai/en/stable/usage/metrics/)
3. [vLLM — CPU installation and tuning](https://docs.vllm.ai/en/latest/getting_started/installation/cpu/)
4. [vLLM — Optimization and tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)
5. [vLLM — LoRA adapters and dynamic serving](https://docs.vllm.ai/en/latest/features/lora/)
6. [vLLM — OpenAI-compatible serving](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)
7. [SGLang — Production metrics](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/production_metrics.mdx)
8. [NVIDIA TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/)
9. [NVIDIA AIPerf — Server metrics reference](https://docs.nvidia.com/aiperf/server-metrics/ai-perf-server-metrics-reference)
