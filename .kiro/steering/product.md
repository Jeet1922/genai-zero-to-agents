---
inclusion: always
---

# Product: "GenAI: Zero to Agents"

A public, runnable course repository. It takes an experienced software developer with no AI/ML
background and little or no Python experience to the point where they can build production-style
agents, multi-agent systems, MCP servers and clients, and A2A integrations in Python.

## Audience

- Professional software developers. They already know object-oriented design, interfaces,
  dependency management, build tools, unit testing, REST APIs, JSON, SQL, Git, basic concurrency,
  and basic Docker.
- They have never studied ML, know only basic statistics, and have not written Python professionally.
- Their goal is to be productive building GenAI systems at work. They do not want to become ML researchers.
- They learn best by getting intuition first, then precise technical detail, then running and modifying code.

## What we never do

- Never explain general programming basics (variables, loops, functions, what an API is).
  Explain only what is specific to Python and to AI.
- Never name, compare to, or show code from any programming language other than Python, anywhere:
  READMEs, comments, docs, cheat sheets, commit messages, spec files. Compare to *concepts*
  (interfaces, dependency injection, B-tree indexes, middleware, message queues), not to languages.
  Shell commands, YAML, Dockerfiles, and SQL used by the course itself are allowed.

## Learning philosophy (applies to every lesson)

1. **Connect to what the learner already knows.** Anchor every new idea to a software engineering
   concept they use daily: interfaces and contracts, dependency injection, package management,
   schema validation, async programming, middleware, unit tests, REST services, database indexes,
   caching, message queues.
   Example: "A vector index is to semantic search what a B-tree index is to SQL lookups."
2. **Three layers per concept, in this order:**
   1. Plain-English explanation with an everyday analogy a non-engineer would understand.
   2. A real-world example: where this shows up in a real product or business.
   3. Technical deep dive: precise mechanics, math where needed (explained in words, not just
      shown), trade-offs, failure modes, and when NOT to use it.
3. **Build it from scratch first, then use the library.** For core ideas (neuron, attention,
   embedding similarity, RAG pipeline, ReAct loop, tool calling, MCP message flow), implement a
   minimal version by hand, then show the production library. The learner must understand what
   the framework hides.
4. **Hype vs. substance.** Each module ends with an "Industry Reality Check": what is established
   practice, what is emerging, and what is likely hype.
5. **Progressive difficulty.** A lesson may only depend on concepts from earlier lessons.
   Prerequisites are listed at the top of every lesson and link only backwards.

## Outcome

By the end (Module 15 capstone) the learner has built an "Enterprise Knowledge Assistant":
hybrid-search RAG with re-ranking, a LangGraph agent whose tools come from an MCP server,
a second specialist agent reached over A2A, a FastAPI streaming backend, an eval suite,
tracing, guardrails, and a docker-compose deployment.

## Cost and access

Every lesson runs for free on a laptop by default (Ollama + a small local model). Cloud
providers are optional and switched on through `.env`. A lesson that genuinely needs a cloud
model or GPU says so at the top and explains why.
