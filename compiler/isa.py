from dataclasses import dataclass

OPS = ('DMA_LOAD', 'DMA_STORE', 'PREFETCH', 'GEMM', 'GEMV', 'ATTENTION',
       'VECTOR_OP', 'CONFIG_UPDATE', 'CACHE_READ', 'CACHE_WRITE', 'SYNC',
       'STREAM_GEMV', 'DMA_GATHER', 'COUNTER_SNAPSHOT', 'STREAM_GEMV_Q16',
       'SEQ_CFG', 'SEQ_ATTEND', 'SEQ_APPEND', 'HEAD_GATHER', 'SEQ_READ', 'SEQ_WRITE', 'SEQ_COMMIT', 'SEQ_ROLLBACK', 'SEQ_PREFETCH',
       'SEQ_SEED', 'SEQ_OPEN', 'SEQ_CLOSE', 'SEQ_COPY', 'SEQ_SPILL', 'SEQ_RESTORE', 'LANE_MODE')


@dataclass(frozen=True)
class Instr:
    op: str
    target: str
    meta: dict

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError('illegal instruction')
        object.__setattr__(self, 'meta', dict(self.meta))
