# CONFIDENTIAL - PATENT PENDING
# SOFAR (Signal-Optimized Frequency-Aligned Routing)
# Copyright (c) 2026 Kristian Baer / NORTHTEKDevs / Northtek.io
"""SOFAR: bio-inspired acoustic geometry routing for transformers."""

from sofar.mapper import ChannelMap, map_channels, score_channel
from sofar.encoder import FrequencyLayeredEncoder, encode_bands
from sofar.attention import BeamSteeringAdapter, BeamMode, patch

__version__ = "0.1.0"
__all__ = [
    "ChannelMap",
    "map_channels",
    "score_channel",
    "FrequencyLayeredEncoder",
    "encode_bands",
    "BeamSteeringAdapter",
    "BeamMode",
    "patch",
]
