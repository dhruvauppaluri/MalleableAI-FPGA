"""Checked ctypes entry for optional host-only projection acceleration."""
from ctypes import CDLL, c_int, c_int64, c_void_p
import numpy as np

from compiler.scaled_integer import q16_array


def native_projection(path):
    lib = CDLL(str(path.resolve()))
    lib.qwen_dot.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_int]
    lib.qwen_restore.argtypes = [c_void_p, c_void_p, c_int64, c_void_p, c_int]
    lib.qwen_dot.restype = lib.qwen_restore.restype = None

    def project(matrix, scales, vector, step):
        n, width = matrix.shape
        if (matrix.dtype != np.int8 or scales.dtype != np.int64 or vector.dtype != np.int64
                or not 0 < n < 2**31 or not 0 < width <= 65535
                or vector.shape != (width,) or scales.shape != (n,)
                or not matrix.flags.c_contiguous or not scales.flags.c_contiguous
                or not 1 <= step <= (2**31 + 126) // 127
                or vector.min() < -127 or vector.max() > 127
                or scales.min() < 0 or scales.max() >= 2**31):
            raise ValueError('invalid native projection')
        x = np.ascontiguousarray(vector, dtype=np.int8)
        dot = np.empty(n, dtype=np.int32)
        result = np.empty(n, dtype=np.int64)
        lib.qwen_dot(matrix.ctypes.data, x.ctypes.data, dot.ctypes.data, n, width)
        lib.qwen_restore(dot.ctypes.data, scales.ctypes.data, step, result.ctypes.data, n)
        return dot, q16_array(result)

    return project
