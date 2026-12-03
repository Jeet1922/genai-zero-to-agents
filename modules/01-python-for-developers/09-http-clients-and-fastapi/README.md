# 01.09 — HTTP Clients and APIs: httpx2 and FastAPI
> Prerequisites: [01.08](../08-testing-with-pytest/README.md) | Time: 1 h 15 min | Requires: local
> Library versions: httpx2 2.17.1, fastapi 0.165.1, uvicorn 0.55.0, pydantic 2.14.4

## Learning Objectives

You will be able to:

1. Build a FastAPI service with Pydantic request and response models, path and query parameters, and correct status codes.
2. Use FastAPI dependency injection (`Depends`) and override dependencies in tests.
3. Test an API in-process with `TestClient`, without starting a server.
4. Call HTTP APIs with httpx2: base URLs, timeouts, status handling, retries, and concurrent async requests.
5. Simulate upstream services with `MockTransport` so client code is testable offline.

## Connecting to What You Know

- **FastAPI** is a web framework where the *type hints are the contract*. Declare `def create_ticket(data: TicketIn) -> Ticket` and FastAPI parses and validates the JSON body into `TicketIn` with Pydantic (01.05), returns `422` with field errors if it's invalid, serializes the `Ticket` you return, and documents it all in an OpenAPI spec at `/docs`. `Depends(...)` is constructor injection at the request level.
- **httpx2** is the HTTP client: sync `Client` and async `AsyncClient`, connection pooling, timeouts, HTTP/2, and pluggable transports. A transport is the layer that actually sends bytes, which you can replace with a mock, like swapping the HTTP adapter under a client in tests.

**Version note.** The course spec named `httpx`. In 2026 the Pydantic team took over
maintenance of that library as **httpx2**, with the same API under the `httpx2` namespace.
The OpenAI SDK, the MCP Python SDK, and Starlette's test client (which FastAPI uses) have
moved to it, and Starlette warns when the old package is used. This course uses httpx2
everywhere. Older tutorials that write `import httpx` translate one-for-one.

## The Big Idea (Plain English)

An API is a restaurant counter with a printed menu. FastAPI writes the menu for you from your
recipes, and the cashier refuses orders that aren't on it ("no, 'critical' isn't a size we
sell"). httpx2 is you ordering at someone else's counter: you decide how long to wait, what to
do if they say "kitchen's busy, try again", and how many friends can order at once.

## Where You've Seen This

Every LLM provider is an HTTP API, and every SDK in Module 04 is an httpx2-based client
underneath. RAG services, agent backends, MCP servers over HTTP (10.06), and A2A agents
(Module 11) are HTTP services. In Module 14 this lesson's FastAPI app grows into a streaming LLM
backend with caching, rate limits, and provider fallbacks.

## How It Actually Works

### Request lifecycle in FastAPI

```mermaid
sequenceDiagram
    participant C as client
    participant F as FastAPI
    participant D as Depends(get_repository)
    participant H as create_ticket()
    C->>F: POST /tickets {"subject": "Hi", ...}
    F->>F: parse JSON, validate against TicketIn
    alt invalid
        F-->>C: 422 {"detail": [field errors]}
    else valid
        F->>D: resolve dependencies
        D-->>F: TicketRepository
        F->>H: create_ticket(data, repo)
        H-->>F: Ticket
        F->>F: serialize with the return type
        F-->>C: 201 {"ticket_id": "T-10001", ...}
    end
```

*What to notice:* your handler only ever sees valid, typed data. Validation, error responses,
serialization, and documentation come from the type hints.

### Parameters

| Declared as | Comes from |
|---|---|
| `ticket_id: str` that matches `{ticket_id}` in the path | path |
| a Pydantic model parameter (`data: TicketIn`) | JSON body |
| any other simple parameter (`priority: Priority \| None = None`) | query string |
| `Annotated[int, Query(ge=1, le=100)]` | query string, with constraints |
| `Annotated[TicketRepository, Depends(get_repository)]` | dependency injection |

Raise `HTTPException(status_code=404, detail=...)` for error responses, and set
`status_code=201` on the decorator for creation.

### Dependency overrides

`app.dependency_overrides[get_repository] = TicketRepository` makes every request get a fresh,
empty repository. Tests use this to isolate state, and to swap a real database or a real LLM
provider for a fake.

### httpx2 essentials

```python
with httpx2.Client(base_url="https://carrier.example", timeout=2.0) as http:
    r = http.get("/track/1Z999AA1")
    r.status_code, r.json()
    r.raise_for_status()  # raise HTTPStatusError for 4xx/5xx
```

- A 404 is a normal response, **not** an exception. Check `status_code` or call `raise_for_status()`.
- Always set a timeout. A missing timeout is a classic cause of hung workers.
- Reuse one `Client` (it pools connections). Don't create a client per request.
- `TransportError` (connection reset, DNS failure, timeout) and 5xx responses are worth retrying. 4xx responses (except 408 and 429) are not.

### MockTransport

`httpx2.MockTransport(handler)` routes every request to your function, which returns an
`httpx2.Response`. You test real client code (URLs, headers, retries, error handling) against
scripted upstream behavior: 503 twice then 200, a timeout, a 404.

## Code Walkthrough

- `TicketIn` is the request contract. `Ticket` extends it with server-assigned fields. FastAPI uses both for validation and for the OpenAPI schema (step 4).
- `TicketRepository` is an in-memory store with an `itertools.count` ID generator. `get_repository()` is the dependency provider, and `Repo = Annotated[...]` keeps handler signatures short.
- `carrier_api(request)` is the fake upstream: `1ZFLAKY` returns 503 twice, IDs starting with `1Z` return 200, anything else returns 404.
- `get_with_retry` retries 5xx responses and transport errors and returns other responses immediately, so the caller decides what a 404 means.
- Step 8 sends 10 lookups through `AsyncClient` with `asyncio.gather`. Each takes 100 ms, and all 10 finish in about 100 ms.
- `--serve` starts a real server with uvicorn. Open `http://127.0.0.1:8000/docs` to try the API in the browser.

## Run It

```bash
uv run python modules/01-python-for-developers/09-http-clients-and-fastapi/main.py
# or run it as a real server:
uv run python modules/01-python-for-developers/09-http-clients-and-fastapi/main.py --serve
```

Output (captured in CI):

```text
[Step 1] Call the FastAPI app in-process with TestClient
------------------------------------------------------------------------
  POST /tickets                201 T-10001
  GET /tickets/T-10001         Seam leaking
  GET /tickets/T-99999         404 {'detail': 'T-99999 not found'}
  GET /tickets?priority=high   ['T-10001']

[Step 2] Validation errors become 422 responses automatically
------------------------------------------------------------------------
  status                       422
    - body.subject: String should have at least 3 characters
    - body.body: Field required
    - body.priority: Input should be 'low', 'medium', 'high' or 'urgent'
  GET /tickets?limit=500       422

[Step 3] Dependency override: swap the repository (how tests isolate state)
------------------------------------------------------------------------
  GET /tickets with override   []

[Step 4] OpenAPI schema generated from the type hints
------------------------------------------------------------------------
  paths                        ['/health', '/tickets', '/tickets/{ticket_id}']
  TicketIn required fields     ['subject', 'body']

[Step 5] httpx2 client: base URL, timeouts, status handling
------------------------------------------------------------------------
  200 response JSON            {'tracking_id': '1Z999AA1', 'status': 'in_transit'}
  404 is not an exception      404 {'error': 'unknown tracking id'}
  raise_for_status()           HTTPStatusError

[Step 6] Retry on 503
------------------------------------------------------------------------
    attempt 1: HTTP 503, retrying
    attempt 2: HTTP 503, retrying
  final status after retries   200

[Step 7] Timeouts
------------------------------------------------------------------------
  timeout raises               ReadTimeout

[Step 8] Concurrent requests with AsyncClient
------------------------------------------------------------------------
  10 lookups                   10 in transit in 0.10 s
```

## Experiment

1. Run with `--serve`, open `/docs`, and create a ticket with an invalid priority from the browser. Compare the 422 body with step 2.
2. Add `response_model_exclude={"body"}` to the `read_ticket` route decorator. What changes in the response and in `/openapi.json`?
3. Change `get_with_retry` to retry 404s as well, and run the test suite. Which test should catch this, and does it?
4. Replace `asyncio.gather` in step 8 with a plain `for` loop of `await http.get(...)`. How long do 10 lookups take now?

## Exercises

Open `exercises.py`.

1. **Easy:** `create_app()` with `/health` and `/version`.
2. **Medium:** add `POST /refunds` and `GET /refunds/{id}` with validation, 201/404/422 responses, and per-app state.
3. **Hard:** `fetch_tracking(client, tracking_id, attempts)`: retry 5xx and transport errors, fail fast on 404 with a custom exception, and raise the right error when attempts run out. The tests drive it with scripted `MockTransport` responses.

```bash
uv run pytest modules/01-python-for-developers/09-http-clients-and-fastapi --target=exercises
```

## Common Pitfalls

- **No timeout.** A slow upstream hangs your worker. Set `timeout=` on every client.
- **A client per request.** You lose connection pooling and leak sockets. Create one client and reuse it, closing it with `with` or at app shutdown.
- **Treating 4xx as retryable.** Retrying a 400 or 401 never helps. Retry 5xx, 408, 429, and transport errors only.
- **Mutable module-level state in an API.** The module-level `_repository` is shared by every request and every test. Use dependency overrides in tests and a real database in production.
- **Blocking calls in `async def` routes.** A synchronous DB driver or `time.sleep` inside `async def` blocks the event loop (01.07). Use plain `def` routes, which FastAPI runs in a thread pool, or async libraries.

## Industry Reality Check

- **Established:** FastAPI plus Pydantic is the most common way to serve LLM applications in Python. OpenAPI specs generated from types are standard.
- **Emerging:** the move from httpx to httpx2 across the AI ecosystem during 2026. Pin your HTTP client deliberately and check which one your SDKs depend on (`uv tree`).
- **Likely hype:** "just call the LLM API directly from the frontend." That exposes keys and skips validation, rate limiting, and logging. A thin backend like this one is almost always needed.

## Key Takeaways

- FastAPI turns type hints into validation, 422 errors, serialization, and OpenAPI docs.
- `Depends` injects collaborators, and `dependency_overrides` swaps them in tests.
- `TestClient` exercises the whole app in-process, with no server and no ports.
- With httpx2, set timeouts, reuse clients, and remember that 4xx/5xx are responses, not exceptions.
- `MockTransport` makes HTTP client code testable against scripted upstream behavior.

## Go Deeper

- 🛠 **FastAPI Tutorial: User Guide**, FastAPI documentation (Beginner). Path, query, and body parameters, dependencies, and testing, step by step. [fastapi.tiangolo.com](https://fastapi.tiangolo.com/tutorial/)
- 🛠 **FastAPI: Testing Dependencies with Overrides**, FastAPI documentation (Intermediate). The `dependency_overrides` pattern used here. [fastapi.tiangolo.com](https://fastapi.tiangolo.com/advanced/testing-dependencies/)
- 🛠 **HTTPX2: Migrating from HTTPX**, Pydantic documentation (Intermediate). What changed in the move to httpx2, and how to migrate. [pydantic.dev](https://pydantic.dev/docs/httpx2/get-started/migration/)
- 📄 **RFC 9110: HTTP Semantics, Section 15 (Status Codes)**, IETF (Advanced). The authoritative meaning of each status code, useful for deciding what to retry. [rfc-editor.org](https://www.rfc-editor.org/rfc/rfc9110.html#name-status-codes)

## Next

[01.10 — NumPy and pandas Essentials](../10-numpy-and-pandas/README.md)
