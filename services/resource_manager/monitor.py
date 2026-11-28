import psutil

from services.resource_manager.models import SystemStatus


# CPU Sampling Configuration
CPU_SAMPLE_INTERVAL = 0.1


# System Resource Monitoring
def get_system_status() -> SystemStatus:

    cpu_usage = psutil.cpu_percent(
        interval=CPU_SAMPLE_INTERVAL
    )

    memory = psutil.virtual_memory()

    return SystemStatus(
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=psutil.cpu_count(logical=True),
        cpu_usage_percent=cpu_usage,
        memory_total_bytes=memory.total,
        memory_available_bytes=memory.available,
        memory_usage_percent=memory.percent
    )