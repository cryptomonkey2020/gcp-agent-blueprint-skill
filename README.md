# GCP Agent Blueprint

A ready-to-use skill that teaches AI coding assistants how to build and deploy AI agents, MCP servers, GPU model backends, and fine-tuned models on Google Cloud Platform.

**Not tied to any specific use case, region, or model.** Works for any domain — customer support bots, internal tooling, data pipelines, research assistants, and beyond.

---

## Origin

This skill was distilled from the **Google Cloud Labs — Accelerate AI with Cloud Run** workshop, a hands-on developer event hosted by Google Cloud (Dallas edition). The workshop is delivered as a series of Google Codelabs covering end-to-end patterns for building and deploying AI agents on GCP.

### Source Labs

| Lab | Title | Authors | Last Updated |
|-----|-------|---------|--------------|
| 1 | How to Deploy a Secure MCP Server on Cloud Run | Luke Schlangen, Jack Wotherspoon | Feb 2026 |
| 2 | Build and Deploy an ADK Agent that Uses an MCP Server on Cloud Run | Smitha Kolan | Feb 2026 |
| 3 | Prototype to Production — Deploy Your ADK Agent to Cloud Run with GPU | Amit Maraj | Oct 2025 |
| 4 | Fine-Tune and Serve a Model with Cloud Run Jobs & vLLM | *(covered in workshop materials)* | *(workshop materials)* |
| 5 | Tools Make an Agent: From Zero to Assistant with ADK | Jack Wotherspoon, Megan O'Keefe | Sep 2025 |

The original lab material is use-case-specific (a fictional zoo, a coffee machine company). This skill extracts the underlying patterns and generalizes them so they can be applied to **any** domain or project. All code examples, commands, and architecture guidance have been made generic and parameterized with environment variables.

---

## How to Use

### Load it into your AI coding tool

| Tool | How |
|------|-----|
| **Claude Code** | Reference with `@skill/gcp-agent-blueprint.md` in your prompt |
| **CLAUDE.md** | Add the path under your project's `CLAUDE.md` for auto-loading |
| **OpenCode** | Add to context files or project root |
| **Gemini CLI** | Copy to `~/.gemini/` or paste as context |
| **Cursor / Windsurf** | Add to project rules or `.cursorrules` |
| **Any LLM** | Paste as system prompt or attach as a file |

### Then ask it to build things

The skill gives your AI assistant deep knowledge of GCP AI patterns. Example prompts:

```
"Deploy an authenticated MCP server for our inventory API on Cloud Run"
"Build a multi-agent ADK workflow with a researcher and summarizer"
"Set up a self-hosted Llama backend on Cloud Run with GPU"
"Fine-tune Gemma on our customer feedback dataset"
"Connect my agent to our Postgres database using MCP Toolbox"
"Add Google Search and GitHub tools to my existing agent"
"Write a load test for my deployed agent"
```

---

## What's in the Skill

```
README.md                  <-- You are here
gcp-agent-blueprint.md     <-- The full skill (15 sections)
```

### Section Map

| # | Section | What It Covers |
|---|---------|----------------|
| 1 | Environment Setup | APIs, variables, project init |
| 2 | MCP Servers on Cloud Run | FastMCP, Dockerfile, deploy with auth |
| 3 | Connecting MCP Clients | Gemini CLI, Claude Code, any HTTP client |
| 4 | ADK Agents — Core Patterns | Project structure, minimal agent, env config |
| 5 | ADK Tool Types | Function, Built-in, Third-party, MCP, Toolbox, State |
| 6 | Multi-Agent Workflows | SequentialAgent, delegation, agent-as-tool |
| 7 | MCP Toolbox for Databases | Cloud SQL, vector search, tools.yaml, deploy |
| 8 | GPU Model Backends | Ollama Dockerfile, Cloud Run GPU deploy |
| 9 | Fine-Tuning with Cloud Run Jobs | QLoRA, HuggingFace, Cloud Storage |
| 10 | Serving Fine-Tuned Models | vLLM on Cloud Run with GPU |
| 11 | Deploying ADK Agents | ADK CLI deploy, custom FastAPI, LiteLlm |
| 12 | Load & Elasticity Testing | Locust scripts, ADK API format |
| 13 | Security Patterns | Auth, service-to-service, secrets, tool filtering |
| 14 | Architecture Decision Guide | What to use when, two-service pattern, model selection |
| 15 | Cleanup & Cost Control | Delete commands, cost tips |

---

## Design Principles

This skill was built to be **generic and adaptable**:

- **No hardcoded regions** — uses `$REGION`, asks the user to set it
- **No pinned models** — uses `$MODEL`, `$OLLAMA_MODEL`, env vars
- **No specific use cases** — patterns use placeholder names like `my-agent`, `my-mcp-server`
- **Environment-first** — all config flows through env vars for dev/staging/prod flexibility
- **Ask before assuming** — guides the AI to confirm region, model, and architecture choices with the user

---

## Technologies Covered

| Category | Tools & Services |
|----------|-----------------|
| **Protocols** | MCP (Model Context Protocol), Streamable HTTP |
| **Frameworks** | Google ADK, FastMCP, LangChain, LiteLlm |
| **Models** | Gemini family, Gemma family, any Ollama-compatible model |
| **Infra** | Cloud Run (services + jobs), Cloud SQL, Artifact Registry, Secret Manager |
| **ML/Training** | QLoRA (peft + trl), BitsAndBytes, vLLM |
| **Testing** | Locust |
| **Databases** | MCP Toolbox for Databases (15+ DB support) |
| **Integrations** | Google Search, GitHub MCP, Wikipedia, StackExchange, any MCP server |

---

## Architecture Overview

```
                     +-------------------------+
                     |   AI Coding Assistant    |
                     | (Claude/Gemini/Cursor)   |
                     +-----------+-------------+
                                 |
                     +-----------v-------------+
                     |       ADK Agent          |
                     |   (Cloud Run — CPU)      |
                     +--+------+------+--------+
                        |      |      |
           +------------+  +---+---+  +------------+
           |               |       |               |
  +--------v------+ +-----v-----+ +-----v------+ +--------v--------+
  | MCP Server(s) | | Toolbox   | | 3rd-Party  | | Model Backend   |
  | (FastMCP)     | | (Database)| | (LangChain)| | (Ollama / vLLM) |
  +---------------+ +-----+-----+ +------------+ +-----------------+
                          |
                   +------v------+
                   |   Database  |
                   | (Cloud SQL) |
                   +-------------+
```

Each layer scales independently. Swap any component without changing the others.

---

## Tips

- **Tokens expire** after ~1 hour. Refresh: `gcloud auth print-identity-token`
- **GPU instances cost ~$2-4/hr**. Use `--max-instances 1` during development.
- **`adk web --reload_agents`** gives hot-reload for local dev.
- **Use `tool_filter`** on MCPToolset to limit tool exposure in production.
- **Use `--no-allow-unauthenticated`** for any production-facing MCP server.
- **Use Secret Manager** for database passwords, API keys, tokens — never commit them.
