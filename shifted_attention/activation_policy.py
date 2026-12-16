"""Fixed per-rank activation budgets; no mutable flags or device queries during replay."""
from typing import NamedTuple


class Rematerialize(NamedTuple):
    block: bool
    tile: bool
    decoder: bool


def activation_policy(config, batch, channels, patches, extra_gib=0):
    """Select a measured shape bin; budget denotes spare memory beyond normal full remat."""
    direct = Rematerialize(False, False, False)
    normal = Rematerialize(config.checkpoint_blocks, config.checkpoint_blocks, config.checkpoint_decoder)
    if not extra_gib or batch != 1:
        return normal
    if config.system != 'F' or config.stream_width != 256 or config.blocks != 8 or config.patch_width != 8:
        return normal
    rows = patches * config.patch_width
    cells = rows * channels
    # Only the v2 model is shape-qualified for direct long-window
    # execution. This is a storage decision, not a change to its graph.
    gain=getattr(config,"architecture_id",None)=="mr-trace-w256-atf-gw-srsa-fine-v2"
    if gain and rows <= 8192 and cells <= 262144 and extra_gib >= 44:
        return direct
    if (rows <= 2048 or (gain and rows<=8192)) and ((cells <= 8192 and extra_gib >= 2)
                         or (cells <= 32768 and extra_gib >= 6)
                         or (cells <= 65536 and extra_gib >= 12)
                         or (cells <= 131072 and extra_gib >= 20)):
        return direct
    if rows <= 1024 and cells <= 131072 and extra_gib >= 6:
        return Rematerialize(normal.block, False, normal.decoder)
    return normal
