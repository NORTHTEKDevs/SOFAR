# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""SOFAR: bio-inspired acoustic geometry routing for transformers."""

from sofar.mapper import (
    ChannelMap,
    LayerChannels,
    map_channels,
    score_channel,
)
from sofar.encoder import (
    BandGate,
    EntropyAdaptiveGate,
    FrequencyBands,
    FrequencyLayeredEncoder,
    encode_bands,
    fuse_bands,
)
from sofar.attention import (
    BeamMode,
    BeamSteeringAdapter,
    patch,
    select_beam_mode,
    unpatch,
)
from sofar.training import (
    CalibrationExample,
    TrainingConfig,
    TrainingResult,
    load_adapter_checkpoint,
    make_synthetic_corpus,
    save_adapter_checkpoint,
    train_adapter,
)
from sofar.corpora import (
    make_code_corpus,
    make_legal_corpus,
    make_medical_corpus,
    make_mixed_corpus,
)
from sofar.export import export_bundle, from_pretrained

__version__ = "0.4.0"
__all__ = [
    # mapper
    "ChannelMap",
    "LayerChannels",
    "map_channels",
    "score_channel",
    # encoder
    "FrequencyLayeredEncoder",
    "FrequencyBands",
    "BandGate",
    "EntropyAdaptiveGate",
    "encode_bands",
    "fuse_bands",
    # attention
    "BeamSteeringAdapter",
    "BeamMode",
    "select_beam_mode",
    "patch",
    "unpatch",
    # training
    "CalibrationExample",
    "TrainingConfig",
    "TrainingResult",
    "make_synthetic_corpus",
    "train_adapter",
    "save_adapter_checkpoint",
    "load_adapter_checkpoint",
    # corpora
    "make_legal_corpus",
    "make_medical_corpus",
    "make_code_corpus",
    "make_mixed_corpus",
    # bundle export / import
    "export_bundle",
    "from_pretrained",
]
