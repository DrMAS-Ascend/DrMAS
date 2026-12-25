"""Apply the comparison settings inside each spawned vLLM worker."""
from vllm.platforms import current_platform

from drmas_math.workers.drmas_seed import seed_worker

if current_platform.is_cuda():
    from vllm.v1.worker.gpu_worker import Worker as PlatformWorker
else:
    from vllm_ascend.worker.worker import NPUWorker as PlatformWorker


class MathWorker(PlatformWorker):
    def load_model(self, *args, **kwargs):
        seed_worker("vllm")
        return super().load_model(*args, **kwargs)
