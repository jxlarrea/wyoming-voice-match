"""Allow SpeechBrain single-process inference with NVIDIA's non-DDP PyTorch."""

from pathlib import Path

features = Path(
    "/usr/local/lib/python3.8/dist-packages/speechbrain/processing/features.py"
)
original = "from torch.distributed import ReduceOp\n"
replacement = '''try:
    from torch.distributed import ReduceOp
except ImportError:
    # JetPack 5 PyTorch omits distributed training. These values are only
    # passed to all_reduce, which is a no-op outside distributed mode.
    class ReduceOp:
        SUM = "sum"
        AVG = "avg"

    torch.distributed.ReduceOp = ReduceOp
'''
source = features.read_text()
if source.count(original) != 1:
    raise SystemExit("SpeechBrain ReduceOp import changed")
features.write_text(source.replace(original, replacement))
