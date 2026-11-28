"""OpenTPU column/lane masking is not a legal runtime path on the pinned RTL.

V2 profiles still name compact/balanced/compute/buffered, but those sizes are
Verilog parameters and host `device_config` identities. Masking unused MXU
columns on one compute-sized image would change TMEM drain width, ACT RAM
geometry, and MM loop bounds. That cannot stay bit-exact with frozen tapes.
"""
from pathlib import Path
import re

from compiler.fabric import PROFILES, UNIFIED_FABRIC
from malleable.llm.records import PERSONALITIES

_ROOT = Path(__file__).resolve().parents[1]
MXU = _ROOT / 'third_party/opentpu/rtl/mxu/otpu_mxu.sv'
BOARD = _ROOT / 'third_party/opentpu/opentpu/host/board.py'
SLICE = _ROOT / 'third_party/opentpu/rtl/top/otpu_slice.sv'


def _has_parameter(path, name):
    text = path.read_text()
    return re.search(rf'parameter\s+int\s+{name}\b', text) is not None


def inspect_pinned_rtl():
    return {
        'mxu_mcols_is_parameter': _has_parameter(MXU, 'MCOLS'),
        'mxu_lanes_is_parameter': _has_parameter(MXU, 'LANES'),
        'slice_fifo_is_parameter': 'FIFO_DEPTH' in SLICE.read_text() and _has_parameter(SLICE, 'MCOLS'),
        'host_rejects_env_mismatch': 'class ConfigMismatch' in BOARD.read_text(),
    }


def can_emulate_profile_on_image(profile_name, image_name='compute'):
    """Whether a V1 personality can be a runtime mask of `image_name`.

    Always False for OpenTPU today. Dense-top kind-7 is a different datapath.
    """
    if profile_name not in PROFILES or image_name not in PROFILES:
        raise ValueError('unknown profile')
    want = PROFILES[profile_name]
    have = PROFILES[image_name]
    personality = PERSONALITIES[profile_name]
    reasons = []
    if want['compile_time'] or have['compile_time']:
        reasons.append('OpenTPU personalities are compile-time Verilog parameters')
    if personality.matrix_columns != have['active_columns']:
        reasons.append(
            f'MCOLS {personality.matrix_columns} vs image {have["active_columns"]}: '
            'MXU ACT RAM width and MM row count are parameter-sized'
        )
    if personality.vector_lanes != have['active_lanes']:
        reasons.append(
            f'LANES {personality.vector_lanes} vs image {have["active_lanes"]}: '
            'TMEM drain and VPU width are parameter-sized'
        )
    if personality.fifo_depth != have['fifo_depth']:
        reasons.append(
            f'FIFO_DEPTH {personality.fifo_depth} vs image {have["fifo_depth"]}: '
            'chunk FIFO is a parameter, not a CSR mask'
        )
    if personality.matrix_columns != UNIFIED_FABRIC['matrix_columns']:
        reasons.append(
            'V2 unified envelope is 8 columns / 16 lanes / 1024 FIFO; '
            'OpenTPU traces stay tied to Personality.config() sizes'
        )
    return {
        'profile': profile_name,
        'image': image_name,
        'legal': False,
        'bit_exact_with_frozen_tapes': False,
        'reasons': reasons,
        'dense_kind7_is_separate': True,
        'v1_config_unchanged': (
            personality.matrix_columns, personality.vector_lanes, personality.fifo_depth
        ),
    }


def all_mask_failures(image='compute'):
    return [can_emulate_profile_on_image(name, image) for name in PROFILES]
