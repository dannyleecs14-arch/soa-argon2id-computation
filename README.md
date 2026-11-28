# SOA Argon2id Parallel Computation System

Version: 0.1.0

## 1. Project Overview

This project implements a Service-Oriented Architecture (SOA)
for resource-intensive Argon2id batch computation.

It demonstrates:

- Service registration and dynamic discovery
- Automated workflow orchestration
- Computing resource allocation and release
- Real parallel Argon2id computation
- Asynchronous workflow execution and monitoring
- Resource contention handling
- Failure recovery and deferred compensation
- Managed service lifecycle

All computational workloads use synthetic test data.
The computational workload is real rather than simulated
using artificial execution delays.

## 2. System Architecture

| Service | Port | Responsibility |
|---|---:|---|
| Setup | 8000 | Workflow orchestration |
| ServiceRegistry | 8001 | Service registration and discovery |
| VectorProc | 8002 | Parallel Argon2id computation |
| ResourceManager | 8003 | Computing resource management |

The four services execute as independent processes and
communicate through HTTP REST APIs.

### Workflow Lifecycle

```mermaid
flowchart TD
    A[CREATED] --> B[DISCOVERING]
    B --> C[CHECKING_RESOURCES]
    C --> D[CREATING_JOB]
    D --> E[ALLOCATING]
    E --> F[INITIALIZING]
    F --> G[EXECUTING]
    G --> H[MONITORING]
    H --> I[COLLECTING]
    I --> J[RELEASING]
    J --> K[COMPLETED]
```

Failed workflows enter the FAILED state and perform
compensation when required.

## 3. Project Structure

```text
project/
|-- client/
|-- common/
|-- data/
|-- engines/
|-- scripts/
|-- services/
|   |-- registry/
|   |-- resource_manager/
|   |-- vector_proc/
|   `-- setup/
|-- tests/
|-- requirements.txt
`-- README.md
```

## 4. Requirements

Validated development environment:

- Windows
- Windows PowerShell 5.1
- Python 3.14.0
- FastAPI
- Uvicorn
- HTTPX
- Pydantic
- Argon2-cffi
- psutil
- SQLite
- pytest
- Hypothesis

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The dependency versions are pinned to the validated
development environment.

## 5. Quick Start

Run all commands from the project root.

### Start Services

```powershell
python -m scripts.service_launcher start
```

### Check Services

```powershell
python -m scripts.service_launcher status
python -m client health
python -m client services
python -m client resources
```

### Generate a Synthetic Dataset

```powershell
python -m scripts.generate_dataset --preset medium
```

Skip this step if the dataset already exists.

### Execute a Complete Workflow

```powershell
python -m client run --dataset data/datasets/argon2_medium_n100_m64_t3_p1_l32_s42.json --workers 2
```

### Save Computation Results

```powershell
python -m client run --dataset data/datasets/argon2_medium_n100_m64_t3_p1_l32_s42.json --workers 2 --output data/result.json
```

### Stop Services

```powershell
python -m scripts.service_launcher stop
```

### Restart Services

```powershell
python -m scripts.service_launcher restart
```

## 6. CLI Commands

| Command | Description |
|---|---|
| health | Check service health |
| services | Discover registered services |
| resources | Display computing resource status |
| submit | Submit a workflow asynchronously |
| run | Submit, monitor and collect workflow results |
| list | List workflows |
| status | Query workflow status |
| watch | Monitor workflow execution |
| result | Retrieve workflow results |
| compensate | Retry workflow compensation |

Display command help:

```powershell
python -m client --help
```

## 7. Dataset Presets

| Preset | Records | Argon2id Memory Cost |
|---|---:|---:|
| small | 10 | 8 MiB |
| medium | 100 | 64 MiB |
| large | 1000 | 256 MiB |
| stress | 3000 | 256 MiB |

Default Argon2id configuration:

- Time cost: 3
- Parallelism: 1
- Hash length: 32 bytes
- Salt length: 16 bytes

Default computing resource capacity:

- Worker slots: 2
- CPU thread allocation capacity: 8
- Memory allocation capacity: 2048 MiB

## 8. REST API Documentation

Interactive Swagger UI documentation:

| Service | Documentation |
|---|---|
| Setup | http://127.0.0.1:8000/docs |
| ServiceRegistry | http://127.0.0.1:8001/docs |
| VectorProc | http://127.0.0.1:8002/docs |
| ResourceManager | http://127.0.0.1:8003/docs |

## 9. Testing and Validation

Final regression test results (2026-11-28):

| Metric | Result |
|---|---:|
| Passed automated tests | 1510 |
| Failed automated tests | 0 |
| Full project coverage | 84.01% |
| Application and operational coverage | 91.73% |
| Registry Client coverage | 100.00% |
| CLI implementation coverage | 97.44% |

Application and operational coverage excludes the two
standalone benchmark scripts for analytical comparison.

Run regression tests:

```powershell
python -m pytest -q
```

Generate coverage reports:

```powershell
python -m pytest --cov=client --cov=common --cov=engines --cov=services --cov=scripts --cov-branch --cov-report=term-missing
```

### Real HTTP End-to-End Validation

| Scenario | Passed Checks |
|---|---:|
| Four-service workflow execution | 31 |
| CLI workflow execution | 36 |
| Managed service lifecycle | 189 |
| Resource contention and recovery | 65 |
| Failure and compensation | 64 |

All five scenarios passed.

The validation confirmed actual Argon2id computation,
workflow transitions, resource management, service discovery,
and safe compensation behavior.

Test reports are stored under data/e2e and data/coverage.

## 10. Limitations

- Intended for local academic demonstration.
- Services run on a single physical host.
- Resource allocation is application-level accounting,
  rather than operating system resource enforcement.
- Resource contention may reject competing workflows.
- A workflow timeout does not necessarily terminate an
  already running remote computation.
- Only synthetic password datasets should be used.
- Clean-environment dependency installation has not yet
  been independently validated.
- Production authentication, TLS and distributed deployment
  are outside the current project scope.

## 11. Project Purpose

This project was developed as a final course assignment
for Service-Oriented Architecture.

Its primary purpose is to demonstrate service composition,
dynamic discovery, resource management, workflow orchestration,
and failure handling through a meaningful computational workload.
