"""One logical fabric. V1 personality names are profiles, not separate binaries."""
from dataclasses import dataclass

UNIFIED_FABRIC = {
    'name': 'malleable-v2-unified',
    'matrix_columns': 8,
    'vector_lanes': 16,
    'fifo_depth': 1024,
    'max_context': 4096,
    'precisions': ('int8', 'int4', 'fp4'),
    'exec_modes': ('gemm', 'gemv'),
    'scratchpad_banks': 2,
}

# Named subsets of UNIFIED_FABRIC. compile_time=False: one architecture, not
# four OpenTPU rebuilds (ADR-0011).
PROFILES = {
    'compact':  {'active_columns': 2, 'active_lanes': 8,  'fifo_depth': 128,  'compile_time': False},
    'balanced': {'active_columns': 4, 'active_lanes': 8,  'fifo_depth': 512,  'compile_time': False},
    'compute':  {'active_columns': 8, 'active_lanes': 16, 'fifo_depth': 512,  'compile_time': False},
    'buffered': {'active_columns': 4, 'active_lanes': 8,  'fifo_depth': 1024, 'compile_time': False},
}


@dataclass(frozen=True)
class FabricConfig:
    active_columns: int = 8
    active_lanes: int = 16
    fifo_depth: int = 1024
    tile_log2: int = 0
    exec_mode: str = 'gemm'
    precision: str = 'int8'
    dma_prefetch: int = 1
    axi_burst: int = 16
    schema_version: int = 1

    def __post_init__(self):
        object.__setattr__(self, 'exec_mode', str(self.exec_mode).lower())
        if self.exec_mode not in UNIFIED_FABRIC['exec_modes']:
            raise ValueError('unsupported exec_mode')
        if self.precision not in UNIFIED_FABRIC['precisions']:
            raise ValueError('unsupported precision')
        for name, lo, hi in (('active_columns', 1, UNIFIED_FABRIC['matrix_columns']),
                             ('active_lanes', 1, UNIFIED_FABRIC['vector_lanes']),
                             ('fifo_depth', 1, UNIFIED_FABRIC['fifo_depth']),
                             ('tile_log2', 0, 8),
                             ('dma_prefetch', 0, 8),
                             ('axi_burst', 1, 256)):
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError('illegal ' + name)


def profile(name):
    if name not in PROFILES:
        raise ValueError('unknown fabric profile')
    row = PROFILES[name]
    return FabricConfig(active_columns=row['active_columns'],
                        active_lanes=row['active_lanes'],
                        fifo_depth=row['fifo_depth'])


def legal_config(config, fabric=None):
    fabric = fabric or UNIFIED_FABRIC
    if not isinstance(config, FabricConfig):
        raise ValueError('FabricConfig required')
    try:
        FabricConfig(**{k: getattr(config, k) for k in FabricConfig.__dataclass_fields__
                        if k != 'schema_version'})
    except (TypeError, ValueError):
        return False
    return (config.active_columns <= fabric['matrix_columns']
            and config.active_lanes <= fabric['vector_lanes']
            and config.fifo_depth <= fabric['fifo_depth']
            and config.precision in fabric['precisions'])


def kind7_word(config, *, max_columns=1):
    """Pack a kind-7 write against the selected physical column capacity."""
    if not legal_config(config):
        raise ValueError('illegal fabric configuration')
    if type(max_columns) is not int or not 1 <= max_columns <= UNIFIED_FABRIC['matrix_columns']:
        raise ValueError('invalid hardware column capacity')
    if config.active_columns > max_columns:
        raise ValueError('configuration exceeds kind-7 column capacity')
    mode = 0 if config.exec_mode == 'gemm' else 1
    return (config.active_lanes & 0xff) | ((config.tile_log2 & 0xf) << 8) | ((mode & 0xf) << 12) | ((config.active_columns & 0xff) << 16)
