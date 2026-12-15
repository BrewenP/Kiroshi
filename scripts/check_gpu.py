import logging

import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("check_gpu")

devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
logger.info("torch %s, CUDA %s, devices %s", torch.__version__, torch.version.cuda, devices)
if not devices:
    raise SystemExit("No CUDA device visible to torch")
