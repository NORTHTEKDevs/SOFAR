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

__version__ = "0.1.0"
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
    "encode_bands",
    "fuse_bands",
    # attention
    "BeamSteeringAdapter",
    "BeamMode",
    "select_beam_mode",
    "patch",
    "unpatch",
]
