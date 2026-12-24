"""Serialized architecture and execution settings for the SRSA family."""
from dataclasses import asdict, dataclass
from typing import ClassVar

ARCHITECTURE_ID = "dual-stream-srsa-v1"
SYSTEMS = ("F", "B", "A", "H192", "H512", "Kmerge")


@dataclass(frozen=True)
class ModelConfig:
    expected_architecture: ClassVar[str] = ARCHITECTURE_ID
    architecture_id: str = ARCHITECTURE_ID
    system: str = "F"
    patch_width: int = 8
    blocks: int = 8
    stream_width: int = 512
    temporal_heads: int = 8
    relation_heads: int = 8
    readout_heads: int = 8
    route_slots: int = 2
    route_dim: int = 64
    lag_radius: int = 8
    tau_min: float = 0.05
    root_seeds: int = 4
    point_seeds: int = 2
    aux_reconstruction: bool = True
    channel_chunk_size: int = 16
    source_chunk_size: int = 64
    time_chunk_size: int = 64
    patch_chunk_size: int = 8
    checkpoint_blocks: bool = True
    checkpoint_decoder: bool = True

    def __post_init__(self):
        if self.architecture_id != self.expected_architecture or self.system not in SYSTEMS:
            raise ValueError("Unrecognized architecture or comparison system")
        sizes = (self.patch_width, self.blocks, self.stream_width, self.temporal_heads,
                 self.relation_heads, self.readout_heads, self.route_slots, self.route_dim,
                 self.root_seeds, self.point_seeds, self.patch_chunk_size, self.time_chunk_size,
                 self.channel_chunk_size, self.source_chunk_size)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Model dimensions and tile sizes must be positive integers")
        if (self.stream_width % 2 or self.stream_width % self.temporal_heads
                or self.stream_width % self.relation_heads or self.final_width % self.readout_heads):
            raise ValueError("Incompatible feature and attention head dimensions")
        if type(self.lag_radius) is not int or self.lag_radius < 0 or not 0 < self.tau_min < 0.1:
            raise ValueError("Invalid lag radius or inverse-temperature floor")
        if self.route_slots == 1 and self.route_dim != self.stream_width // self.relation_heads:
            raise ValueError("Single-slot routing reuses the matching Q/K projections")
        if self.merge_slots and self.route_slots != 2:
            raise ValueError("Kmerge requires two independently constructed slots")
        if self.shifted_control and self.relation_heads not in (6, 8):
            raise ValueError("The matched shifted controls use six or eight fixed offsets")

    @property
    def final_width(self):
        return 2 * self.stream_width

    @property
    def is_trace(self):
        return isinstance(self, TraceConfig)

    @property
    def merge_slots(self):
        return self.system == "Kmerge"

    @property
    def shifted_control(self):
        return self.system in ("B", "H192", "H512")

    @property
    def shifts(self):
        return (0, -1, 1, -2, 2, -4, 4, -8)[:self.relation_heads]

    @classmethod
    def for_system(cls, name, *, stream_width=None):
        """Production preset. Routing and matching use the same per-head width."""
        width = stream_width if stream_width is not None else (192 if name == "H192" else 512)
        heads = 6 if name == "H192" else 8
        if type(width) is not int or width <= 0 or width % heads:
            raise ValueError(f"stream_width must be positive and divisible by {heads}")
        if name in ("H192", "H512") and width != int(name[1:]):
            raise ValueError(f"{name} has a fixed historical stream width")
        return cls(system=name, stream_width=width, temporal_heads=heads, relation_heads=heads,
                   readout_heads=heads, route_dim=width // heads,
                   aux_reconstruction=name not in ("A", "H192", "H512"))

    @classmethod
    def fixture(cls):
        return cls(stream_width=16, temporal_heads=2, relation_heads=2, readout_heads=2,
                   route_dim=8, blocks=1, patch_chunk_size=2)

    @classmethod
    def from_checkpoint(cls, config):
        if not isinstance(config, dict) or config.get("architecture_id") != cls.expected_architecture:
            raise ValueError("Checkpoint must declare the SRSA architecture")
        missing = asdict(cls()).keys() - config.keys()
        if missing:
            raise ValueError(f"Incomplete SRSA model_config: {sorted(missing)}")
        return cls(**config)


@dataclass(frozen=True)
class ACERConfig(ModelConfig):
    """Strictly versioned config for the patch evidence + conditional RCA head."""
    expected_architecture: ClassVar[str] = "srsa-acer-patch-w256-v1"
    architecture_id: str = expected_architecture
    expected_mode: ClassVar[str] = "temporal_softmax"
    normalization_mode: str = expected_mode
    stream_width: int = 256
    route_dim: int = 32
    acer_radius: int = 8
    pool_inverse_temperature: float = 1.0
    # Outer Q/gate/FFN recomputation tiles; internal score tiles are smaller.
    acer_channel_tile: int = 32
    acer_query_tile: int = 256

    def __post_init__(self):
        super().__post_init__()
        if self.normalization_mode != self.expected_mode:
            raise ValueError(f"{self.architecture_id} requires normalization_mode={self.expected_mode}")
        if self.system != "F" or self.point_seeds != 2:
            raise ValueError("SRSA-ACER requires backbone F and two evidence seeds")
        if type(self.acer_radius) != int or self.acer_radius < 0:
            raise ValueError("Invalid ACER relative lag radius")
        if self.pool_inverse_temperature != 1.0:
            raise ValueError("Production specification uses fixed inverse temperature 1")
        if any(type(n) != int or n < 1 for n in (self.acer_channel_tile,self.acer_query_tile)):
            raise ValueError("ACER tile sizes must be positive integers")

    @classmethod
    def for_system(cls, name, *, stream_width=None):
        if name != "F" or stream_width not in (None, 256):
            raise ValueError("The production SRSA-ACER preset is F with stream_width=256")
        return cls()


    @classmethod
    def from_checkpoint(cls, config):
        # Early v1 checkpoints predate the explicit operator tag.
        if cls is ACERConfig and isinstance(config, dict) and "normalization_mode" not in config:
            config = {**config, "normalization_mode": cls.expected_mode}
        return super().from_checkpoint(config)


@dataclass(frozen=True)
class SlotACERConfig(ACERConfig):
    """All receivers compete for each evidence patch before time normalization."""
    expected_architecture: ClassVar[str] = "srsa-acer-patch-w256-v2"
    architecture_id: str = expected_architecture
    expected_mode: ClassVar[str] = "slot_channel_time"
    normalization_mode: str = expected_mode
    acer_query_tile: int = 64
    acer_key_tile: int = 32
    acer_backend: str = "auto"

    def __post_init__(self):
        super().__post_init__()
        if type(self.acer_key_tile) is not int or self.acer_key_tile < 1:
            raise ValueError("ACER evidence tile must be a positive integer")
        if self.acer_backend not in ("auto", "triton", "dense", "tiled"):
            raise ValueError("Unknown slot attention backend")


@dataclass(frozen=True)
class TraceConfig(SlotACERConfig):
    """Ordered point evidence with three tied receiver/GRU refinements."""
    expected_architecture: ClassVar[str] = "srsa-acer-gru-w256-v1"
    architecture_id: str = expected_architecture
    evidence_mode: str = "point_ordered_corrected"
    acer_iterations: int = 3
    update_mode: str = "gru_iteration"
    gru_hidden_size: int | None = None
    gru_bias: bool = True
    gru_init: str = "pytorch_uniform"
    gru_precision: str = "fp32"
    decoder_version: str = "shared-unpatch-point-mlp-v1"

    def __post_init__(self):
        super().__post_init__()
        if self.gru_hidden_size is None:
            object.__setattr__(self, "gru_hidden_size", self.final_width)
        if (self.evidence_mode != "point_ordered_corrected" or
                type(self.acer_iterations) is not int or self.acer_iterations != 3 or
                self.update_mode != "gru_iteration" or self.gru_hidden_size != self.final_width or
                self.gru_bias is not True or self.gru_init != "pytorch_uniform" or
                self.decoder_version != "shared-unpatch-point-mlp-v1"):
            raise ValueError("Incompatible TRACE architecture contract")
        if self.gru_precision not in ("fp32", "bf16_matmul_fp32_state"):
            raise ValueError("Unknown GRU numerical implementation")


@dataclass(frozen=True)
class MultiResolutionConfig(TraceConfig):
    """Three shared-encoder scales and supervised independent point heads."""
    expected_architecture: ClassVar[str] = "mr-trace-w256-atf-stats-v1"
    architecture_id: str = expected_architecture
    fusion_mode: str = "split"
    token_input_features: int = 32
    statistics_version: str = "native-support-mean-std-min-max-diff1-diff2-median-iqr-v1"

    def __post_init__(self):
        super().__post_init__()
        if (self.patch_width != 8 or type(self.token_input_features) is not int
                or self.token_input_features != 32
                or self.statistics_version != type(self).statistics_version
                or self.fusion_mode not in ("split", "common", "none")):
            raise ValueError("Incompatible multiresolution tokenizer or fusion mode")


@dataclass(frozen=True)
class GainMultiResolutionConfig(MultiResolutionConfig):
    """Three encodings, two-stage feature fusion and a single fine point decoder."""
    expected_architecture: ClassVar[str] = "mr-trace-w256-atf-gw-srsa-fine-v2"
    architecture_id: str = expected_architecture
    route_version: str = "gain-weighted-mm3-v1"
    point_head_version: str = "native-fine-only-v1"
    loss_version: str = "mr-fine-root-bce-point-bce-mask-mse-v2"
    min_norm: float = 1e-6
    initial_threshold: float = -0.2
    gamma_floor: float = 1e-4
    initial_gamma: float = 1.
    mm_steps: int = 3
    eps_mm: float = 1e-6
    trajectory_eps: float = 1e-6
    source_chunk_size: int = 128
    lme_receivers: int = 16
    lme_sources: int = 32
    lme_positions: int = 64
    allow_test_fixture: bool = False

    def __post_init__(self):
        super().__post_init__()
        for name in ("route_version", "point_head_version", "loss_version", "min_norm",
                     "initial_threshold", "gamma_floor", "initial_gamma", "mm_steps",
                     "eps_mm", "trajectory_eps", "tau_min", "lag_radius", "route_slots",
                     "acer_radius", "gru_precision", "fusion_mode", "pool_inverse_temperature"):
            value, default = getattr(self, name), getattr(GainMultiResolutionConfig, name)
            if type(value) is not type(default) or value != default:
                raise ValueError(f"GW-SRSA requires {name}={default}")
        if any(type(x) is not int or x <= 0 for x in
               (self.lme_receivers, self.lme_sources, self.lme_positions)):
            raise ValueError("Invalid GW-SRSA LME tile")
        if any(type(x) is not bool for x in (self.allow_test_fixture, self.aux_reconstruction,
                                             self.checkpoint_blocks, self.checkpoint_decoder)):
            raise ValueError("Expected boolean execution and training flags")
        if type(self.gru_hidden_size) is not int or self.route_dim != self.stream_width // self.relation_heads:
            raise ValueError("GW-SRSA requires matching per-head route and evidence widths")
        geometry = (self.blocks, self.stream_width, self.temporal_heads, self.relation_heads, self.readout_heads)
        if not self.allow_test_fixture and geometry != (8, 256, 8, 8, 8):
            raise ValueError("GW-SRSA production requires eight 256-wide blocks and eight heads")

    @classmethod
    def fixture(cls):
        return cls(stream_width=16, temporal_heads=2, relation_heads=2, readout_heads=2,
                   route_dim=8, blocks=1, patch_chunk_size=2, allow_test_fixture=True)

    @classmethod
    def from_checkpoint(cls, config):
        if not isinstance(config, dict) or type(config.get("gru_hidden_size")) is not int:
            raise ValueError("GW-SRSA checkpoints must declare their GRU width")
        extra = config.keys() - asdict(cls()).keys()
        if extra:
            raise ValueError(f"Unknown GW-SRSA configuration keys: {sorted(extra)}")
        return super().from_checkpoint(config)


@dataclass(frozen=True)
class JointConfig(GainMultiResolutionConfig):
    """Complete occupancy + competition + fixed-mass model and its matched controls."""
    expected_architecture: ClassVar[str] = "mrtrace-occupancy-research-v1"
    architecture_id: str = expected_architecture
    occupancy: bool = True
    route_refinement: str = "fixed_mass_v1"
    scale_features: bool = True
    readout: str = "conditional_projection"
    projection_steps: int = 40
    logit_limit: float = 12.
    rms_divisor: float = 4.
    clip_value: float = 30.
    occupancy_bias: float = -1.
    competition_log_mass: bool = True
    receiver: str = "support_per_stream"
    rca_rounds: int = 3
    rca_training: str = "supervise_each"
    rca_inference: str = "mean_probability"
    joint_loss_version: str = "occupancy-pair-short-bce-v1"

    def __post_init__(self):
        super().__post_init__()
        if (self.occupancy is not True or self.route_refinement not in
                ("off", "fixed_mass_v1", "affinity_only", "gram_only") or
                self.receiver not in ("support_per_stream","pre","post") or
                self.readout not in ("conditional_projection","direct_mix","constant","fine") or
                type(self.scale_features) is not bool or type(self.competition_log_mass) is not bool or
                self.rca_training not in ("supervise_each","last") or
                self.rca_inference not in ("mean_probability","last") or
                type(self.rca_rounds) is not int or self.rca_rounds not in (1,2,3)):
            raise ValueError("Unsupported occupancy model or ablation")
        for key in ("projection_steps","logit_limit","rms_divisor","clip_value",
                    "occupancy_bias","joint_loss_version"):
            if getattr(self,key)!=getattr(JointConfig,key):
                raise ValueError(f"Unknown joint numerical contract: {key}")


def config_from_checkpoint(data):
    if isinstance(data, dict) and data.get("architecture_id") == JointConfig.expected_architecture:
        return JointConfig.from_checkpoint(data)
    if isinstance(data, dict) and data.get("architecture_id") == GainMultiResolutionConfig.expected_architecture:
        return GainMultiResolutionConfig.from_checkpoint(data)
    if isinstance(data, dict) and data.get("architecture_id") == MultiResolutionConfig.expected_architecture:
        if data.get("gru_hidden_size") is None:
            raise ValueError("Multi-resolution TRACE checkpoints must declare the GRU hidden size")
        return MultiResolutionConfig.from_checkpoint(data)
    if isinstance(data, dict) and data.get("architecture_id") == TraceConfig.expected_architecture:
        if data.get("gru_hidden_size") is None:
            raise ValueError("TRACE checkpoints must declare the GRU hidden size")
        return TraceConfig.from_checkpoint(data)
    if isinstance(data, dict) and data.get("architecture_id") == SlotACERConfig.expected_architecture:
        return SlotACERConfig.from_checkpoint(data)
    if isinstance(data, dict) and data.get("architecture_id") == ACERConfig.expected_architecture:
        return ACERConfig.from_checkpoint(data)
    return ModelConfig.from_checkpoint(data)
