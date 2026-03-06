# Skill: Build & Deploy AI Agents on Google Cloud

> **Trigger**: User asks to build AI agents, deploy MCP servers, set up GPU model backends, fine-tune models, or work with ADK/Cloud Run for any AI workload on Google Cloud Platform.
>
> **Scope**: This is a generic, reusable guide. Do NOT hardcode regions, model names, or use-case-specific details. Always ask the user or infer from context what region, model, project structure, and domain they need.

---

## PRINCIPLES

- **Never assume a region.** Always use `$REGION` and let the user set it. Common choices: `us-central1`, `europe-west1`, `asia-east1`, etc.
- **Never pin a model.** Use `$MODEL` for Gemini models and `$OLLAMA_MODEL` for self-hosted models. The user picks the model.
- **Never hardcode a use case.** Examples should use generic names (`my-mcp-server`, `my-agent`, `my-data`) that the user replaces.
- **Ask before assuming.** If the user hasn't specified a region, model, or architecture, ask which they want before generating code.
- **Prefer environment variables** over hardcoded values for anything that varies between environments.

---

## TABLE OF CONTENTS

1. [Environment Setup](#1-environment-setup)
2. [MCP Servers on Cloud Run](#2-mcp-servers-on-cloud-run)
3. [Connecting MCP Clients](#3-connecting-mcp-clients)
4. [ADK Agents — Core Patterns](#4-adk-agents--core-patterns)
5. [ADK Tool Types](#5-adk-tool-types)
6. [Multi-Agent Workflows](#6-multi-agent-workflows)
7. [MCP Toolbox for Databases](#7-mcp-toolbox-for-databases)
8. [GPU Model Backends on Cloud Run](#8-gpu-model-backends-on-cloud-run)
9. [Fine-Tuning with Cloud Run Jobs](#9-fine-tuning-with-cloud-run-jobs)
10. [Serving Fine-Tuned Models](#10-serving-fine-tuned-models)
11. [Deploying ADK Agents to Cloud Run](#11-deploying-adk-agents-to-cloud-run)
12. [Load & Elasticity Testing](#12-load--elasticity-testing)
13. [Security Patterns](#13-security-patterns)
14. [Architecture Decision Guide](#14-architecture-decision-guide)
15. [Cleanup & Cost Control](#15-cleanup--cost-control)

---

## 1. Environment Setup

### Required Variables

Always start by establishing these. Never assume values — confirm with the user.

```bash
export PROJECT_ID=$(gcloud config get-value project)
export PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format="value(projectNumber)")
export REGION=<user-chosen-region>     # e.g. us-central1, europe-west1
export MODEL=<user-chosen-model>       # e.g. gemini-2.5-flash, gemini-2.5-pro
```

### Enable APIs

Enable only what you need. Here is the full set across all patterns:

```bash
# Core (always needed for Cloud Run deployments)
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com

# For Vertex AI / Gemini model access
gcloud services enable aiplatform.googleapis.com

# For compute / GPU workloads
gcloud services enable compute.googleapis.com

# For Cloud SQL / database tooling
gcloud services enable \
  sqladmin.googleapis.com \
  servicenetworking.googleapis.com

# For secrets management
gcloud services enable secretmanager.googleapis.com
```

### Python Project Init with `uv`

```bash
mkdir my-project && cd my-project
uv init --description "Project description" --bare --python 3.13
```

---

## 2. MCP Servers on Cloud Run

MCP (Model Context Protocol) servers expose tools that any LLM client can call. Use FastMCP for Python.

### 2.1 When to Build an MCP Server

- You have data or APIs you want LLMs to access (databases, internal services, domain-specific logic)
- Multiple clients/agents need the same toolset
- You want to separate the tool layer from the reasoning layer

### 2.2 Project Setup

```bash
uv add fastmcp --no-sync
```

### 2.3 Server Pattern (`server.py`)

```python
import asyncio
import logging
import os
from typing import List, Dict, Any
from fastmcp import FastMCP

logger = logging.getLogger(__name__)
logging.basicConfig(format="[%(levelname)s]: %(message)s", level=logging.INFO)

mcp = FastMCP("My MCP Server")

# Replace with your actual data source (DB, API, etc.)
# In-memory data shown here for illustration only.
DATA = [
    {"id": 1, "name": "Item A", "category": "alpha", "detail": "..."},
    {"id": 2, "name": "Item B", "category": "beta", "detail": "..."},
]

@mcp.tool()
def search_by_category(category: str) -> List[Dict[str, Any]]:
    """Search items by category. Returns matching items."""
    logger.info(f"Tool 'search_by_category' called for '{category}'")
    return [d for d in DATA if d["category"].lower() == category.lower()]

@mcp.tool()
def get_item_details(name: str) -> Dict[str, Any]:
    """Get details of a specific item by name."""
    logger.info(f"Tool 'get_item_details' called for '{name}'")
    for d in DATA:
        if d["name"].lower() == name.lower():
            return d
    return {}

# Optional: MCP Prompts become slash commands in Gemini CLI
@mcp.prompt()
def lookup(item: str) -> str:
    """Find information about an item."""
    return f"Please find details for {item} and summarize what you find."

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    logger.info(f"MCP server started on port {port}")
    asyncio.run(
        mcp.run_async(transport="http", host="0.0.0.0", port=port)
    )
```

### 2.4 Dockerfile

```dockerfile
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY . /app
WORKDIR /app
ENV PYTHONUNBUFFERED=1
RUN uv sync
EXPOSE $PORT
CMD ["uv", "run", "server.py"]
```

### 2.5 Deploy

```bash
# Create service account
gcloud iam service-accounts create my-mcp-sa \
  --display-name="MCP Server Service Account"

# Deploy (authenticated — recommended for production)
gcloud run deploy my-mcp-server \
  --service-account=my-mcp-sa@$PROJECT_ID.iam.gserviceaccount.com \
  --no-allow-unauthenticated \
  --region=$REGION \
  --source=.

# Grant invoker role to callers
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member=user:$(gcloud config get-value account) \
  --role='roles/run.invoker'
```

### 2.6 Verify

```bash
gcloud run services logs read my-mcp-server --region $REGION --limit=5
```

---

## 3. Connecting MCP Clients

### 3.1 Gemini CLI

```bash
export ID_TOKEN=$(gcloud auth print-identity-token)
mkdir -p ~/.gemini
```

`~/.gemini/settings.json`:
```json
{
  "mcpServers": {
    "my-remote": {
      "httpUrl": "https://<SERVICE_NAME>-<PROJECT_NUMBER>.<REGION>.run.app/mcp",
      "headers": {
        "Authorization": "Bearer <ID_TOKEN>"
      }
    }
  }
}
```

Test with: `gemini` then `/mcp` to list tools. Use `gemini --model=<model>` to pick a model.

### 3.2 Claude Code / Any Streamable HTTP Client

- **URL**: `https://<SERVICE>-<PROJECT_NUMBER>.<REGION>.run.app/mcp`
- **Header**: `Authorization: Bearer <ID_TOKEN>`
- Refresh tokens: `gcloud auth print-identity-token` (expires in ~1 hour)

### 3.3 Troubleshooting

| Symptom | Fix |
|---------|-----|
| OAuth discovery error | Refresh `ID_TOKEN` |
| `zoo-remote - Disconnected` | Re-grant `roles/run.invoker`, refresh token |
| `Error Forbidden` on URL | Expected for authenticated servers — use MCP client, not browser |

---

## 4. ADK Agents — Core Patterns

ADK (Agent Development Kit) is Google's framework for building AI agents. It is model-agnostic and deployment-agnostic.

### 4.1 Project Structure

```
project_root/
    my_agent/
        __init__.py      # from . import agent
        agent.py          # Must export root_agent
        .env              # Environment variables
    requirements.txt      # or pyproject.toml
```

### 4.2 Minimal Agent

```python
from google.adk.agents import Agent

root_agent = Agent(
    model=os.getenv("MODEL", "gemini-2.5-flash"),  # Always configurable
    name="my_agent",
    instruction="You are a helpful assistant for <describe domain>.",
    tools=[],
)
```

### 4.3 Environment File (`.env`)

```
GOOGLE_GENAI_USE_VERTEXAI=TRUE
GOOGLE_CLOUD_PROJECT=<project-id>
GOOGLE_CLOUD_LOCATION=<region>
MODEL=<model-name>
```

### 4.4 Local Development

```bash
uv add google-adk
uv run adk web --port 8080 --reload_agents
```

`--reload_agents` enables hot-reload as you edit.

---

## 5. ADK Tool Types

Agents are powered by tools. ADK supports several types — pick based on your needs.

### 5.1 Function Tool

A plain Python function. Simplest tool type.

```python
from datetime import datetime

def get_current_date() -> dict:
    """Get the current date in YYYY-MM-DD format."""
    return {"current_date": datetime.now().strftime("%Y-%m-%d")}

# Usage: Agent(tools=[get_current_date])
```

ADK also supports async and long-running functions.

### 5.2 Built-in Tool (Google Search)

Wrap in a sub-agent for best results.

```python
from google.adk.agents import Agent
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool

search_agent = Agent(
    model=os.getenv("MODEL"),
    name="search_agent",
    description="Google Search specialist.",
    instruction="You are a specialist in Google Search.",
    tools=[google_search],
)
search_tool = AgentTool(search_agent)

# Usage: Agent(tools=[search_tool])
```

### 5.3 Third-Party Tool (LangChain)

Reuse any tool from LangChain, CrewAI, or other frameworks.

```python
from google.adk.tools.langchain_tool import LangchainTool

# Example: StackOverflow
from langchain_community.tools import StackExchangeTool
from langchain_community.utilities import StackExchangeAPIWrapper
stack_tool = LangchainTool(StackExchangeTool(api_wrapper=StackExchangeAPIWrapper()))

# Example: Wikipedia
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
wiki_tool = LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper()))

# Usage: Agent(tools=[stack_tool, wiki_tool])
```

Dependencies: `langchain-community`, `stackapi`, `wikipedia` (as needed).

### 5.4 MCP Tool (Remote MCP Server)

Connect to any MCP server via `MCPToolset`.

```python
from google.adk.tools.mcp_tool import MCPToolset, StreamableHTTPConnectionParams

# Authenticated server
mcp_tools = MCPToolset(
    connection_params=StreamableHTTPConnectionParams(
        url=os.getenv("MCP_SERVER_URL"),
        headers={"Authorization": f"Bearer {get_id_token()}"},
    ),
)

# Public / unauthenticated server
mcp_tools = MCPToolset(
    connection_params=StreamableHTTPConnectionParams(
        url=os.getenv("MCP_SERVER_URL")
    )
)

# With tool filtering (restrict which tools are exposed to the agent)
mcp_tools = MCPToolset(
    connection_params=StreamableHTTPConnectionParams(
        url="https://api.githubcopilot.com/mcp/",
        headers={"Authorization": "Bearer " + os.getenv("GITHUB_PAT")},
    ),
    tool_filter=["search_repositories", "search_issues", "get_issue"],
)

# Usage: Agent(tools=[mcp_tools])
```

### 5.5 MCP Toolbox for Databases

Purpose-built MCP server for databases (15+ supported). See [Section 7](#7-mcp-toolbox-for-databases).

```python
from toolbox_core import ToolboxSyncClient

toolbox = ToolboxSyncClient(os.getenv("MCP_TOOLBOX_URL"))
db_tools = toolbox.load_toolset("my_toolset")

# Usage — note the spread:
# Agent(tools=[*db_tools])
```

Dependency: `toolbox-core`

### 5.6 State Management via ToolContext

Share data between agents in a sequential workflow.

```python
from google.adk.tools.tool_context import ToolContext

def save_user_input(tool_context: ToolContext, user_input: str) -> dict:
    """Saves the user's input to shared state."""
    tool_context.state["USER_INPUT"] = user_input
    return {"status": "saved"}
```

Access in another agent's instruction with `{{ USER_INPUT }}` template syntax.

### 5.7 Choosing the Right Tool Type

| Scenario | Tool Type |
|----------|-----------|
| Custom logic, calculations, API calls | Function Tool |
| Web search grounding | Built-in (Google Search) |
| Reusing existing LangChain/CrewAI tools | Third-party (LangchainTool) |
| Connecting to a remote MCP server | MCPToolset |
| Database queries (Cloud SQL, AlloyDB, etc.) | MCP Toolbox for Databases |
| Passing data between agents | ToolContext state |

---

## 6. Multi-Agent Workflows

### 6.1 SequentialAgent

Runs sub-agents in order, passing shared state between them.

```python
from google.adk import Agent
from google.adk.agents import SequentialAgent

# Agent 1: Research
researcher = Agent(
    name="researcher",
    model=os.getenv("MODEL"),
    description="Gathers data using tools.",
    instruction="""
    Analyze the user's request in {{ USER_INPUT }}.
    Use your tools to gather all relevant information.
    """,
    tools=[mcp_tools, wiki_tool],
    output_key="research_results"  # Saves output to state
)

# Agent 2: Formatter
formatter = Agent(
    name="formatter",
    model=os.getenv("MODEL"),
    description="Formats research into a user-friendly response.",
    instruction="""
    Take {{ research_results }} and present it clearly.
    Be conversational and helpful.
    """
)

# Workflow
workflow = SequentialAgent(
    name="pipeline",
    description="Research then format.",
    sub_agents=[researcher, formatter]
)
```

### 6.2 Root Agent with Delegation

```python
root_agent = Agent(
    name="coordinator",
    model=os.getenv("MODEL"),
    description="Entry point that greets and delegates.",
    instruction="""
    Greet the user. When they provide a request, use 'save_user_input'
    to capture it, then hand off to the 'pipeline' agent.
    """,
    tools=[save_user_input],
    sub_agents=[workflow]
)
```

### 6.3 Agent as Tool

Wrap an agent so another agent can call it like a tool.

```python
from google.adk.tools.agent_tool import AgentTool

specialist = Agent(name="specialist", model=os.getenv("MODEL"), tools=[...], ...)
specialist_tool = AgentTool(specialist)

root_agent = Agent(tools=[specialist_tool], ...)
```

---

## 7. MCP Toolbox for Databases

An open-source MCP server for databases. Supports Cloud SQL, AlloyDB, Spanner, and 15+ others. Provides connection pooling, auth, and OpenTelemetry out of the box.

### 7.1 Cloud SQL Setup

```bash
gcloud sql instances create $INSTANCE_NAME \
  --database-version=POSTGRES_16 \
  --tier=db-custom-1-3840 \
  --region=$REGION \
  --edition=ENTERPRISE \
  --enable-google-ml-integration \
  --database-flags cloudsql.enable_google_ml_integration=on \
  --root-password=$DB_PASSWORD

gcloud sql databases create $DB_NAME --instance=$INSTANCE_NAME
```

### 7.2 Vector Search (Optional)

If your use case needs semantic/similarity search:

```sql
CREATE EXTENSION IF NOT EXISTS google_ml_integration CASCADE;
CREATE EXTENSION IF NOT EXISTS vector CASCADE;
GRANT EXECUTE ON FUNCTION embedding TO postgres;

-- Add embedding column
ALTER TABLE my_table ADD COLUMN embedding vector(768)
  GENERATED ALWAYS AS (embedding('text-embedding-005', description)) STORED;
```

### 7.3 Toolbox Config (`tools.yaml`)

Define your data source and the SQL tools your agent can use.

```yaml
sources:
  my_db:
    kind: cloud-sql-postgres
    project: ${PROJECT_ID}
    region: <region>
    instance: <instance-name>
    database: <database-name>
    user: postgres
    password: <password>

tools:
  search-items:
    kind: postgres-sql
    source: my_db
    description: Search items by similarity.
    parameters:
      - name: query
        type: string
        description: The search query.
    statement: |
      SELECT *, (embedding <=> embedding('text-embedding-005', $1)::vector) as distance
      FROM my_table ORDER BY distance ASC LIMIT 5;

  get-by-id:
    kind: postgres-sql
    source: my_db
    description: Get a record by its ID.
    parameters:
      - name: id
        type: string
        description: The record ID.
    statement: SELECT * FROM my_table WHERE id = $1;

  create-record:
    kind: postgres-sql
    source: my_db
    description: Create a new record.
    parameters:
      - name: title
        type: string
        description: Record title.
      - name: description
        type: string
        description: Record description.
    statement: >
      INSERT INTO my_table (title, description)
      VALUES ($1, $2) RETURNING id;

  update-field:
    kind: postgres-sql
    source: my_db
    description: Update a field on a record.
    parameters:
      - name: value
        type: string
        description: The new value.
      - name: id
        type: string
        description: The record ID.
    statement: UPDATE my_table SET field = $1 WHERE id = $2;

toolsets:
  my_toolset:
    - search-items
    - get-by-id
    - create-record
    - update-field
```

### 7.4 Deploy Toolbox

```bash
gcloud iam service-accounts create toolbox-identity

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member serviceAccount:toolbox-identity@$PROJECT_ID.iam.gserviceaccount.com \
  --role roles/secretmanager.secretAccessor

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member serviceAccount:toolbox-identity@$PROJECT_ID.iam.gserviceaccount.com \
  --role roles/cloudsql.client

# Store config in Secret Manager
gcloud secrets create toolbox-config --data-file=tools.yaml

# Deploy
gcloud run deploy toolbox \
  --image us-central1-docker.pkg.dev/database-toolbox/toolbox/toolbox:latest \
  --service-account toolbox-identity \
  --region $REGION \
  --set-secrets "/app/tools.yaml=toolbox-config:latest" \
  --args="--tools-file=/app/tools.yaml","--address=0.0.0.0","--port=8080" \
  --no-invoker-iam-check

export MCP_TOOLBOX_URL=$(gcloud run services describe toolbox \
  --region $REGION --format "value(status.url)")
```

---

## 8. GPU Model Backends on Cloud Run

For self-hosted models (Gemma, Llama, Mistral, etc.) via Ollama.

### 8.1 Ollama Dockerfile

```dockerfile
FROM ollama/ollama:latest
ENV OLLAMA_HOST 0.0.0.0:8080
ENV OLLAMA_MODELS /models
ENV OLLAMA_DEBUG false
ENV OLLAMA_KEEP_ALIVE -1
ENV MODEL <model-to-pull>
RUN ollama serve & sleep 5 && ollama pull $MODEL
ENTRYPOINT ["ollama", "serve"]
```

Replace `<model-to-pull>` with the user's chosen model (e.g., `gemma3:1b`, `gemma3:4b`, `llama3.2`, `mistral`, etc.).

### 8.2 Deploy with GPU

```bash
gcloud run deploy my-model-backend \
  --source . \
  --region $REGION \
  --concurrency 7 \
  --cpu 8 \
  --set-env-vars OLLAMA_NUM_PARALLEL=4 \
  --gpu 1 \
  --gpu-type nvidia-l4 \
  --max-instances 1 \
  --memory 16Gi \
  --allow-unauthenticated \
  --no-cpu-throttling \
  --no-gpu-zonal-redundancy \
  --timeout 600

export MODEL_BACKEND_URL=$(gcloud run services describe my-model-backend \
  --region=$REGION --format='value(status.url)')
```

### 8.3 GPU Configuration Guide

| Setting | Guidance |
|---------|----------|
| `--gpu-type` | `nvidia-l4` (best price/perf for inference). Check region availability. |
| `--memory` | 16Gi for small models (<4B params), 32Gi for larger |
| `--cpu` | 8 cores recommended for I/O handling |
| `--concurrency` | 4-7 depending on model size and GPU memory |
| `--max-instances` | Start with 1 for cost control (~$2-4/hr per GPU instance) |
| `--timeout` | 600s to handle initial cold-start model loading |

---

## 9. Fine-Tuning with Cloud Run Jobs

For QLoRA fine-tuning on GPU using Cloud Run Jobs.

### 9.1 Setup Resources

```bash
export NEW_MODEL=<finetuned-model-name>
export BUCKET_NAME=$PROJECT_ID-finetuning
export SERVICE_ACCOUNT="finetune-sa"
export SERVICE_ACCOUNT_ADDRESS=$SERVICE_ACCOUNT@$PROJECT_ID.iam.gserviceaccount.com

# Service account
gcloud iam service-accounts create $SERVICE_ACCOUNT \
  --display-name="Fine-tuning service account"

# HuggingFace token in Secret Manager
gcloud secrets create HF_TOKEN --replication-policy="automatic"
printf $HF_TOKEN | gcloud secrets versions add HF_TOKEN --data-file=-
gcloud secrets add-iam-policy-binding HF_TOKEN \
  --member serviceAccount:$SERVICE_ACCOUNT_ADDRESS \
  --role='roles/secretmanager.secretAccessor'

# Storage
gcloud storage buckets create -l $REGION gs://$BUCKET_NAME
gcloud storage buckets add-iam-policy-binding gs://$BUCKET_NAME \
  --member=serviceAccount:$SERVICE_ACCOUNT_ADDRESS \
  --role=roles/storage.objectAdmin

# Artifact Registry
gcloud artifacts repositories create finetuning-repo \
  --repository-format=docker --location=$REGION
```

### 9.2 Fine-Tuning Script Pattern (`finetune.py`)

```python
import os
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments,
)
from trl import SFTTrainer

model_name = os.getenv("BASE_MODEL")       # e.g. google/gemma-3-1b-it
new_model = os.getenv("NEW_MODEL")          # e.g. my-finetuned-model
dataset_name = os.getenv("DATASET")         # e.g. HuggingFace dataset path

device_map = {"": torch.cuda.current_device()}

# Load & prepare dataset (adapt formatting to your use case)
dataset = load_dataset(dataset_name, split="train").shuffle(seed=42)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=bnb_config,
    device_map=device_map, torch_dtype=torch.float16,
)

# LoRA config — adjust r, alpha, target_modules for your model
peft_config = LoraConfig(
    lora_alpha=16, lora_dropout=0.1, r=8,
    bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"],
)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    optim="paged_adamw_32bit",
    learning_rate=2e-4,
    fp16=True,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
)

trainer = SFTTrainer(
    model=model, train_dataset=dataset, peft_config=peft_config,
    max_seq_length=512, tokenizer=tokenizer, args=training_args,
)
trainer.train()

# Merge LoRA weights and save
base_model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.float16, device_map=device_map,
)
merged = PeftModel.from_pretrained(base_model, new_model).merge_and_unload()
merged.save_pretrained("/finetune/new_model")
tokenizer.save_pretrained("/finetune/new_model")
```

### 9.3 Dockerfile

```dockerfile
FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04
RUN apt-get update && \
    apt-get -y --no-install-recommends install python3-dev gcc python3-pip git && \
    rm -rf /var/lib/apt/lists/*
COPY requirements.txt /requirements.txt
RUN pip3 install -r requirements.txt --no-cache-dir
COPY finetune.py /finetune.py
ENV PYTHONUNBUFFERED 1
CMD python3 /finetune.py --device cuda
```

### 9.4 Build & Run Job

```bash
gcloud builds submit \
  --tag $REGION-docker.pkg.dev/$PROJECT_ID/finetuning-repo/finetune-image \
  --region $REGION

gcloud run jobs create finetune-job \
  --region $REGION \
  --image $REGION-docker.pkg.dev/$PROJECT_ID/finetuning-repo/finetune-image \
  --set-env-vars BUCKET_NAME=$BUCKET_NAME,BASE_MODEL=<model>,NEW_MODEL=$NEW_MODEL,DATASET=<dataset> \
  --set-secrets HF_TOKEN=HF_TOKEN:latest \
  --cpu 8.0 --memory 32Gi --gpu 1 \
  --add-volume name=output,type=cloud-storage,bucket=$BUCKET_NAME \
  --add-volume-mount volume=output,mount-path=/finetune/new_model \
  --service-account $SERVICE_ACCOUNT_ADDRESS

gcloud run jobs execute finetune-job --region $REGION --async
```

---

## 10. Serving Fine-Tuned Models

### vLLM on Cloud Run

```bash
gcloud run deploy serve-finetuned \
  --image us-docker.pkg.dev/vertex-ai/vertex-vision-model-garden-dockers/pytorch-vllm-serve:20250601_0916_RC01 \
  --region $REGION \
  --port 8000 \
  --set-env-vars MODEL_ID=new_model,HF_HUB_OFFLINE=1 \
  --cpu 8.0 --memory 32Gi --gpu 1 \
  --add-volume name=model,type=cloud-storage,bucket=$BUCKET_NAME \
  --add-volume-mount volume=model,mount-path=/finetune/new_model \
  --service-account $SERVICE_ACCOUNT_ADDRESS \
  --max-instances 1 \
  --command python3 \
  --args="-m,vllm.entrypoints.api_server,--model=/finetune/new_model,--tensor-parallel-size=1" \
  --no-gpu-zonal-redundancy \
  --no-invoker-iam-check
```

### Test

```bash
SERVICE_URL=$(gcloud run services describe serve-finetuned \
  --region $REGION --format 'value(status.url)')

curl -s -X POST ${SERVICE_URL}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: bearer $(gcloud auth print-identity-token)" \
  -d '{
    "model": "<model-name>",
    "messages": [{"role": "user", "content": [{"type": "text", "text": "Your prompt"}]}]
  }' | jq ".choices[0].message.content"
```

---

## 11. Deploying ADK Agents to Cloud Run

### 11.1 Using ADK CLI

```bash
export SERVICE_ACCOUNT="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

# Grant Vertex AI + invoker permissions
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:$SERVICE_ACCOUNT" --role="roles/aiplatform.user"
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:$SERVICE_ACCOUNT" --role="roles/run.invoker"

# Deploy
uvx --from google-adk \
  adk deploy cloud_run \
  --project=$PROJECT_ID \
  --region=$REGION \
  --service_name=my-agent \
  --with_ui \
  . \
  -- \
  --service-account=$SERVICE_ACCOUNT
```

### 11.2 Using Custom FastAPI Server

For more control, wrap your agent in FastAPI.

**`server.py`**:
```python
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app

load_dotenv()
AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
app: FastAPI = get_fast_api_app(**{"agents_dir": AGENT_DIR, "web": True})
app.title = "My Agent Service"

@app.get("/health")
def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
```

**Dockerfile**:
```dockerfile
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN uv sync
EXPOSE 8080
CMD ["uv", "run", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
```

**Deploy**:
```bash
gcloud run deploy my-agent \
  --source . \
  --region $REGION \
  --memory 4Gi --cpu 2 \
  --max-instances 1 --concurrency 50 \
  --timeout 300 \
  --set-env-vars GOOGLE_CLOUD_PROJECT=$PROJECT_ID \
  --set-env-vars GOOGLE_CLOUD_LOCATION=$REGION \
  --set-env-vars MODEL=<model-name>
```

### 11.3 Connecting Agent to GPU Backend

When using a self-hosted model instead of Vertex AI:

```python
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

root_agent = Agent(
    model=LiteLlm(
        model=f"ollama_chat/{os.getenv('OLLAMA_MODEL')}",
        api_base=os.getenv("OLLAMA_API_BASE"),
    ),
    name="my_agent",
    instruction="...",
    tools=[],
)
```

Pass `OLLAMA_API_BASE` and `OLLAMA_MODEL` as env vars during deploy.

---

## 12. Load & Elasticity Testing

Use Locust to test your deployed agent under load.

```python
import random
import uuid
from locust import HttpUser, task, between

class AgentLoadTest(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        self.user_id = f"user_{uuid.uuid4()}"
        self.session_id = f"session_{uuid.uuid4()}"
        self.client.post(
            f"/apps/<agent_name>/users/{self.user_id}/sessions/{self.session_id}",
            headers={"Content-Type": "application/json"},
            json={"state": {}},
        )

    @task(4)
    def send_message(self):
        prompts = [
            "Your test prompt 1",
            "Your test prompt 2",
            "Your test prompt 3",
        ]
        self.client.post(
            "/run",
            headers={"Content-Type": "application/json"},
            json={
                "app_name": "<agent_name>",
                "user_id": self.user_id,
                "session_id": self.session_id,
                "new_message": {
                    "role": "user",
                    "parts": [{"text": random.choice(prompts)}]
                }
            },
        )

    @task(1)
    def health_check(self):
        self.client.get("/health")
```

```bash
uv run locust -f elasticity_test.py \
  -H $AGENT_URL \
  --headless \
  -t 60s -u 20 -r 5
```

| Flag | Meaning |
|------|---------|
| `-t` | Test duration |
| `-u` | Total concurrent users |
| `-r` | User spawn rate per second |

**What to monitor**: Cloud Run Metrics in Console — CPU, memory, GPU utilization, instance count, request latency.

---

## 13. Security Patterns

### Authentication

| Pattern | When |
|---------|------|
| `--no-allow-unauthenticated` | Production MCP servers, internal services |
| `--allow-unauthenticated` | Public demos, testing only |
| Service-to-service IAM | Agent calling MCP server on Cloud Run |
| ID tokens | User calling authenticated Cloud Run service |

### Service-to-Service Auth

```bash
# Grant agent's service account permission to call MCP server
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:$AGENT_SA" \
  --role="roles/run.invoker"
```

In agent code, fetch ID token:
```python
import google.auth
import google.auth.transport.requests
import google.oauth2.id_token

def get_id_token(target_url):
    audience = target_url.split('/mcp')[0]
    request = google.auth.transport.requests.Request()
    return google.oauth2.id_token.fetch_id_token(request, audience)
```

### Secrets

- Never put passwords, tokens, or keys in code or env files committed to version control.
- Use **Secret Manager** for sensitive config.
- Mount secrets into Cloud Run: `--set-secrets "/path=secret-name:latest"`

### Tool Filtering

Always filter MCP tools in production to limit what the agent can access:

```python
MCPToolset(
    connection_params=...,
    tool_filter=["only", "the", "tools", "you", "need"],
)
```

---

## 14. Architecture Decision Guide

### What to Use When

| You need... | Use this |
|-------------|----------|
| Expose tools/data to LLMs | MCP Server (FastMCP on Cloud Run) |
| Build an AI agent | ADK `Agent` |
| Chain agents in sequence | `SequentialAgent` |
| Use an agent as a tool | `AgentTool` |
| Connect agent to remote tools | `MCPToolset` |
| Query databases from an agent | MCP Toolbox for Databases |
| Reuse LangChain/CrewAI tools | `LangchainTool` |
| Self-host an open model | Ollama on Cloud Run + GPU |
| Connect ADK to self-hosted model | `LiteLlm` |
| Fine-tune a model | Cloud Run Jobs + GPU |
| Serve a fine-tuned model | vLLM on Cloud Run + GPU |
| Load test | Locust against `/run` endpoint |
| Web search grounding | Built-in `google_search` in `AgentTool` |

### Two-Service Pattern (Agent + Model Backend)

```
User --> [ADK Agent on Cloud Run (CPU)] --> [Model Backend on Cloud Run (GPU)]
                    |
                    +--> [MCP Server(s)]
                    +--> [MCP Toolbox / Database]
                    +--> [Third-party APIs]
```

- **Agent service**: lightweight CPU, handles routing, sessions, tool orchestration
- **Model backend**: GPU-intensive inference, scales independently
- **MCP layer**: tool/data access, decoupled from reasoning

### Model Selection Guidance

| Need | Consider |
|------|----------|
| Best reasoning / complex tasks | Gemini Pro (latest) |
| Fast, cost-effective agentic tasks | Gemini Flash (latest) |
| Fastest, cheapest, simple routing | Gemini Flash Lite (latest) |
| Self-hosted / air-gapped | Gemma, Llama, Mistral via Ollama |
| Fine-tuned for specific domain | QLoRA on base model, serve with vLLM |

Always use the latest stable version. Do not pin to specific model versions in reusable code — use env vars.

---

## 15. Cleanup & Cost Control

```bash
# Delete Cloud Run services
gcloud run services delete <service-name> --region $REGION --quiet

# Delete Cloud Run jobs
gcloud run jobs delete <job-name> --region $REGION --quiet

# Delete Cloud SQL instances
gcloud sql instances delete <instance-name> --quiet

# Delete storage buckets
gcloud storage rm -r gs://<bucket-name>

# Delete secrets
gcloud secrets delete <secret-name> --quiet

# Delete service accounts
gcloud iam service-accounts delete <sa-email> --quiet
```

**Cost tips**:
- GPU instances cost ~$2-4/hour. Always use `--max-instances 1` during development.
- Scale to zero when idle (Cloud Run default behavior for CPU-only).
- GPU instances may have minimum instance charges — check pricing for your region.
- Use `gcloud billing projects describe $PROJECT_ID` to monitor spend.
