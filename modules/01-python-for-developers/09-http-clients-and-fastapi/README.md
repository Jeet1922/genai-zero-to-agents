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

If you have built REST services with an annotation-driven framework, the FastAPI model will feel
familiar: a route is a function, the framework binds request data to its parameters, a
validation layer rejects bad input before your code runs, and a DI container supplies services.
The difference is that the binding rules come from ordinary Python type hints, the same hints
that your editor and type checker already read.

## The Big Idea (Plain English)

An API is a restaurant counter with a printed menu. FastAPI writes the menu for you from your
recipes, and the cashier refuses orders that aren't on it ("no, 'critical' isn't a size we
sell"). httpx2 is you ordering at someone else's counter: you decide how long to wait, what to
do if they say "kitchen's busy, try again", and how many friends can order at once.

Follow one order through the restaurant. The customer reads the menu (the OpenAPI document)
and fills in an order slip (the JSON body). The cashier checks the slip against the menu: is
every required box filled, is "large" a size this dish comes in? If not, the slip comes straight
back with every problem circled (a 422 response listing all field errors). If the slip is
fine, the cashier hands it to the kitchen together with whatever the cook needs, such as the
pantry key (a dependency). The cook only ever sees valid slips. When the dish comes out, the
cashier plates it the way the menu describes, leaving off anything the menu doesn't mention (the
response model), and hands it over with a receipt number (the status code).

On the other side of the counter, a good customer doesn't stand at a closed window forever
(timeouts), tries again if the kitchen says "busy" but not if it says "we don't serve that"
(retry 5xx, not 4xx), and sends several friends to different windows at once when there are
many orders (concurrent requests).

The analogy breaks down in two ways. A restaurant cashier can use judgment; FastAPI's
validation is mechanical and only as good as the types you declare, so a `str` field accepts
any string, including an empty one, unless you add constraints. And a real customer notices
when the restaurant is on fire. An HTTP client sees only status codes, bytes, and errors, and it
has to be told in code what each one means.

## Where You've Seen This

Every LLM provider is an HTTP API, and every SDK in Module 04 is an httpx2-based client
underneath. RAG services, agent backends, MCP servers over HTTP (10.06), and A2A agents
(Module 11) are HTTP services. In Module 14 this lesson's FastAPI app grows into a streaming LLM
backend with caching, rate limits, and provider fallbacks.

## How It Actually Works

### The problem

A hand-written HTTP handler has to do a lot before it gets to its real job. Take
`POST /tickets`. Without a framework, the handler reads raw bytes, decodes them as JSON, checks
that the result is an object, checks that `subject` exists, is a string, and is 3 to 120
characters long, checks that `priority` is one of four words, fills in a default when it is
missing, builds a useful error response for every failure, finds a repository to save into,
converts the saved ticket (including a `datetime`) back to JSON, sets the status code, and
keeps the API documentation in sync with all of the above. That is about forty lines of
plumbing for one line of business logic, repeated for every endpoint, and the documentation
drifts the first time someone changes a rule.

The client side has its own problem. Networks fail in ways local function calls don't. A
server can be slow, refuse the connection, return 503 for a few seconds during a deploy, or
answer 404 because the ID is wrong. A client that doesn't distinguish these cases either hangs,
gives up too early, or hammers a struggling server with pointless retries.

### Intuition, built step by step

**Step 1: a route is a function plus an address.** `@app.post("/tickets")` registers
`create_ticket` for the HTTP method POST and the path `/tickets`. FastAPI keeps a routing table
of these pairs, like a dictionary from (method, path pattern) to function.

**Step 2: parameters say where data comes from.** FastAPI inspects the function signature. A
name that appears in the path pattern (`{ticket_id}`) comes from the path. A Pydantic model comes
from the JSON body. Any other simple type comes from the **query string** (the `?key=value`
part of the URL).

**Step 3: types say what is valid.** Each parameter's type, plus any constraints such as
`Field(min_length=3)` or `Query(ge=1, le=100)`, becomes a validation rule. Pydantic converts
the raw input to that type or reports why it can't.

**Step 4: dependencies are parameters too.** A parameter annotated with `Depends(provider)` is
filled by calling `provider()` for each request. The handler declares *what* it needs; the
framework decides *how* to build it.

**Step 5: the return type is the output contract.** The annotation `-> Ticket` becomes the
**response model**. FastAPI validates what you return against it and serializes it to JSON,
dropping fields the model doesn't declare.

**Step 6: the same types become documentation.** Because every rule above lives in the
signature, FastAPI can generate an **OpenAPI** document (a machine-readable API description
in JSON) without extra work. `/docs` renders it as an interactive page.

### Precise definition: the request lifecycle

FastAPI is built on **Starlette**, a toolkit for **ASGI** (Asynchronous Server Gateway
Interface), the standard interface between Python web servers and async web apps. A server
such as **uvicorn** accepts TCP connections, parses HTTP, and calls the ASGI app with the
request. `TestClient` skips the network entirely and calls the same ASGI app in-process.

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

For each request, in order:

1. **Routing.** Match the method and path against the routing table. No path match gives
   404; a path match with the wrong method gives 405 (Method Not Allowed).
2. **Extraction.** Pull raw values from the path, query string, headers, and body. Path and
   query values always arrive as strings; the body arrives as bytes and is decoded as JSON.
3. **Validation.** Convert every value to its declared type with Pydantic. Pydantic collects
   *all* errors rather than stopping at the first. If there are any, respond 422 with a
   `detail` list. Each error has a `loc` (where: for example `["body", "subject"]`), a `msg`
   (what went wrong, in words), and a `type` (a machine-readable error code).
4. **Dependency resolution.** Call each `Depends` provider. Providers can have their own
   parameters and dependencies, forming a graph. Within one request, a provider used twice is
   called once and its result reused.
5. **Handler call.** Call your function with the validated values. A plain `def` handler runs
   in a worker thread pool so it can't block the event loop; an `async def` handler runs on
   the event loop itself (01.07).
6. **Response.** If the handler raised `HTTPException`, send its status and `{"detail": ...}`.
   Otherwise, validate the return value against the response model, convert it to JSON-ready
   types (a `datetime` becomes an ISO 8601 string), and send it with the route's
   `status_code` (default 200).

#### Parameters

| Declared as | Comes from |
|---|---|
| `ticket_id: str` that matches `{ticket_id}` in the path | path |
| a Pydantic model parameter (`data: TicketIn`) | JSON body |
| any other simple parameter (`priority: Priority \| None = None`) | query string |
| `Annotated[int, Query(ge=1, le=100)]` | query string, with constraints |
| `Annotated[TicketRepository, Depends(get_repository)]` | dependency injection |

Raise `HTTPException(status_code=404, detail=...)` for error responses, and set
`status_code=201` on the decorator for creation.

`Annotated[T, extra]` is the standard Python way to attach metadata to a type. The type checker
sees `T`; FastAPI reads `extra`. `Repo = Annotated[TicketRepository, Depends(get_repository)]`
gives the whole thing a short name you can reuse in every handler.

### Worked example by hand: one request, start to finish

#### A valid POST

Step 1 of `main.py` sends:

```json
{"subject": "Seam leaking", "body": "My tent leaked in light rain.", "priority": "high"}
```

| Stage | What happens | Result |
|---|---|---|
| Routing | method POST, path `/tickets` | matches `create_ticket` |
| Extraction | `data: TicketIn` is a Pydantic model, so it is read from the body; `repo: Repo` is a dependency | raw dict from JSON |
| Validation | `subject` is 12 characters (3 ≤ 12 ≤ 120: ok); `body` is 29 characters (≥ 1: ok); `priority` is `"high"`, one of the four `Literal` values | a `TicketIn` instance |
| Dependencies | call `get_repository()` | the module-level `_repository` |
| Handler | `repo.add(data)` takes the next ID from `itertools.count(10001)` and sets `created_at` to the current UTC time | `Ticket(ticket_id="T-10001", status="open", ...)` |
| Response | validate against `Ticket`, convert `created_at` to an ISO 8601 string, use `status_code=201` | `201` with the ticket as JSON |

The Run It output confirms the result: `POST /tickets  201 T-10001`.

#### An invalid POST

Step 2 sends `{"subject": "Hi", "priority": "critical"}`. Validation checks every field and
collects every failure:

| Field | Input | Rule | Outcome |
|---|---|---|---|
| `subject` | `"Hi"` (2 characters) | `min_length=3` | error |
| `body` | missing | required (no default) | error |
| `priority` | `"critical"` | one of `low`, `medium`, `high`, `urgent` | error |

That gives three entries in `detail`, matching the three lines in the Run It output. The
handler never runs, the repository is never touched, and no ticket ID is used up.

#### A query parameter

`GET /tickets?limit=500` has no body. `limit` is not in the path and is not a model, so it
comes from the query string. The raw value is the string `"500"`. Pydantic converts it to the
integer 500, then checks `le=100` (less than or equal to 100) and fails, so the response is
422. `GET /tickets?priority=high` passes: `"high"` is a valid `Priority`, `limit` falls back to
its default of 20, and the handler returns the one high-priority ticket.

#### A dependency override

`app.dependency_overrides` is a dictionary from provider function to replacement. FastAPI
checks it during dependency resolution. In step 3, the key is `get_repository` and the value is
the class `TicketRepository`. Calling a class creates an instance, so every request gets a new,
empty repository and `GET /tickets` returns `[]`. `test_lesson.py` uses the same mechanism with
`lambda: fresh` so that one test's requests share one fresh repository.

### Why it is designed this way

- **Types as the single source of truth.** Separate validation code, documentation, and client
  schemas drift apart. Deriving all three from one signature removes the drift.
- **422 with every error at once.** Returning only the first error forces API users into a
  fix-one, resend, fix-the-next loop. Collecting all errors costs the server almost nothing.
- **Validate the output, too.** Response models act as an allow-list. If `Ticket` later gains
  an internal field such as a customer's email hash but the response model doesn't, it can't
  leak out by accident.
- **Dependency injection per request.** Handlers that call `get_db()` directly can't be tested
  without a database. Declared dependencies can be swapped from the outside, which is what
  `dependency_overrides` does.

### Calling other services with httpx2

#### httpx2 essentials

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

**Connection pooling** means the client keeps TCP (and TLS) connections open after a request
and reuses them for the next request to the same host. Opening a new TLS connection takes
several network round trips, so reuse saves real time on every call. A **timeout** of `2.0`
sets four limits at once: time to connect, time waiting to read data, time to write data, and
time waiting for a free connection from the pool. Any of them can raise a `TimeoutException`
(step 7 shows `ReadTimeout`).

#### What to retry: a decision table

| Outcome | Example | Retry? | Why |
|---|---|---|---|
| 2xx | 200, 201 | no | success |
| 4xx, client error | 400, 401, 404, 422 | no | the request itself is wrong; resending it changes nothing |
| 408, 429 | timeout, too many requests | yes, after a delay | the server is asking you to slow down or try again |
| 5xx, server error | 500, 502, 503 | yes | often temporary (deploys, overload) |
| `TransportError` | connection refused, timeout | yes | the request may never have arrived |

#### Tracing the retry loop by hand

`get_with_retry(http, "/track/1ZFLAKY", attempts=3)`, against `carrier_api`, which returns 503
until it has been called three times:

| Attempt | `flaky_calls` after | Response | `status < 500`? | Last attempt? | Action |
|---|---|---|---|---|---|
| 1 | 1 | 503 | no | no | print, loop |
| 2 | 2 | 503 | no | no | print, loop |
| 3 | 3 | 200 | yes | yes | return 200 |

That matches the two "retrying" lines and `final status after retries  200` in the Run It
output. For `/track/ABC`, attempt 1 returns 404, `404 < 500` is true, and the function returns
immediately, leaving the caller to decide what "not found" means.

#### MockTransport

`httpx2.MockTransport(handler)` routes every request to your function, which returns an
`httpx2.Response`. You test real client code (URLs, headers, retries, error handling) against
scripted upstream behavior: 503 twice then 200, a timeout, a 404.

The client stack has layers: your code calls `Client.get`, the client builds a `Request`
(joining `base_url` and the path, adding headers), and a **transport** sends it and returns a
`Response`. Replacing only the bottom layer means everything above it runs for real. It is
the HTTP equivalent of the `Mock(spec=Notifier)` in 01.08.

#### Concurrency, computed

Step 8's handler sleeps 100 ms per request. Ten requests one after another would take about
10 × 100 ms = 1 second. With `AsyncClient` and `asyncio.gather`, all ten are in flight at
once, each waiting on its own timer, so the total is close to one request's time. The Run It
output shows `10 in transit in 0.10 s`. This only works because the waiting is I/O, not CPU
work (01.07).

### Variants and related ideas

- **Backoff and jitter.** `get_with_retry` retries immediately, which is fine for a demo.
  Production clients wait between attempts, usually doubling the wait each time
  (**exponential backoff**: for a 0.5 s base, 0.5 s, 1 s, 2 s) plus a random offset
  (**jitter**) so that thousands of clients don't retry in lockstep. Honor a `Retry-After`
  header on 429 and 503 when the server sends one.
- **Idempotency.** An operation is **idempotent** if doing it twice has the same effect as
  doing it once. GET is; POST usually isn't. Retrying a POST after a timeout can create two
  tickets. APIs that need safe retries accept an **idempotency key** header and ignore repeats.
- **Circuit breakers.** After many failures in a row, stop calling the upstream for a while and
  fail fast, so a dead dependency doesn't tie up all your workers.
- **Streaming responses.** LLM APIs send tokens as they are generated using server-sent events.
  httpx2 reads them with `client.stream(...)`, and FastAPI sends them with a streaming
  response (Modules 04 and 14).
- **Lifespan-managed clients.** In a FastAPI app, create one `AsyncClient` at startup, share it
  through a dependency, and close it at shutdown.

### Failure modes and limits

- **Validation only checks what you declare.** `body: str = Field(min_length=1)` accepts a body
  of one space. Business rules beyond types belong in your code or in custom validators.
- **422 versus 400.** Some API users expect 400 for bad input. FastAPI uses 422 by default;
  document it, or customize the error handler if a contract requires otherwise.
- **Module-level state.** `_repository` lives as long as the process. With several uvicorn
  worker processes, each has its own copy, so a ticket created on one worker is invisible to
  another. Real services use a shared database.
- **`TestClient` is not the network.** It skips TCP, TLS, proxies, and real timeouts. It tests
  your app logic, not your deployment.
- **Retries multiply load.** Three attempts per client means an overloaded upstream receives up
  to three times the traffic exactly when it can least handle it. Cap attempts and back off.

### Check your understanding

1. A handler is declared as `def search(category: str, repo: Repo, page: int = 1)` on the route
   `GET /categories/{category}/items`. Where does each parameter come from?

   <details><summary>Answer</summary>

   `category` comes from the path because it matches `{category}`. `page` comes from the query
   string (`?page=2`) because it is a simple type not in the path. `repo` comes from dependency
   injection through `Depends(get_repository)` inside the `Repo` alias.

   </details>

2. A client sends `{"subject": "Help", "body": "", "priority": "low"}` to `POST /tickets`. What
   status code comes back, and how many errors are in `detail`?

   <details><summary>Answer</summary>

   422 with one error: `body` is an empty string, which breaks `min_length=1`. `subject` has 4
   characters (valid) and `"low"` is a valid priority.

   </details>

3. Why does `get_with_retry` return a 404 response immediately instead of retrying it?

   <details><summary>Answer</summary>

   A 404 means the resource doesn't exist. Sending the same request again will get the same
   answer, so a retry only adds latency and load. Retries are for temporary failures: 5xx,
   408, 429, and transport errors.

   </details>

4. Your service calls an upstream that sometimes takes 30 seconds to respond, and your client
   has no timeout. What happens under load?

   <details><summary>Answer</summary>

   Each slow call holds a worker (or connection) for 30 seconds. Under load, all workers end up
   waiting, and the service stops answering even requests that don't need the upstream. A
   timeout bounds how long any one call can hold a worker.

   </details>

5. In a test, how would you make every request see an empty repository without touching the
   handler code?

   <details><summary>Answer</summary>

   Set `app.dependency_overrides[get_repository] = TicketRepository` (or a lambda returning a
   fresh instance), run the requests, then call `app.dependency_overrides.clear()`. FastAPI
   checks the overrides dictionary during dependency resolution.

   </details>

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
- **Retrying non-idempotent requests blindly.** A POST that timed out may still have succeeded on the server. Retrying it can create duplicates unless the API supports idempotency keys.
- **Forgetting to clear `dependency_overrides`.** The dictionary lives on the `app` object, so an override set in one test stays active for every later test. Clear it in fixture teardown, as `test_lesson.py` does.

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
