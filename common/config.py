import os

# Application
APP_VERSION = "0.1.0"

# Network
HOST = os.getenv("SOA_HOST", "127.0.0.1")

# Service Ports
SETUP_PORT = int(os.getenv("SETUP_PORT", "8000"))
REGISTRY_PORT = int(os.getenv("REGISTRY_PORT", "8001"))
VECTOR_PROC_PORT = int(os.getenv("VECTOR_PROC_PORT", "8002"))
RESOURCE_MANAGER_PORT = int(os.getenv("RESOURCE_MANAGER_PORT", "8003"))

# Service Registry
REGISTRY_URL = "http://127.0.0.1:8001"
RESOURCE_MANAGER_URL = "http://127.0.0.1:8003"

VECTOR_PROC_URL = os.getenv(
    "VECTOR_PROC_URL",
    f"http://{HOST}:{VECTOR_PROC_PORT}"
)

SETUP_URL = os.getenv(
    "SETUP_URL",
    f"http://{HOST}:{SETUP_PORT}"
)


# Network Request
REQUEST_TIMEOUT = 30.0

# Computing Resources
MAX_COMPUTE_WORKERS = int(
    os.getenv("MAX_COMPUTE_WORKERS", "2")
)

MAX_COMPUTE_CPU_THREADS = int(
    os.getenv("MAX_COMPUTE_CPU_THREADS", "8")
)

MAX_COMPUTE_MEMORY_MIB = int(
    os.getenv("MAX_COMPUTE_MEMORY_MIB", "2048")
)

MAX_COMPUTE_MEMORY_BYTES = (
    MAX_COMPUTE_MEMORY_MIB * 1024 * 1024
)
