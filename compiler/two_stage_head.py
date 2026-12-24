"""Pick the next token without reading the whole output head (ADR-0024): data layout and exact rule."""
import numpy as np

GROUP, QUICK = 64, 256                             # rows of a group, bytes of a quick row
MOST_GROUPS = 4095


def spread_order(vocab):
    """The token at every position: position 64 g + j holds token j G + g."""
    if vocab % GROUP or not 0 < vocab // GROUP <= MOST_GROUPS:
        raise ValueError('a two-stage head needs a vocabulary of 64 to 262,080 tokens, a multiple of 64')
    return np.arange(vocab).reshape(GROUP, -1).T.reshape(-1)


def quick_head(head, basis):
    """Signed-byte quick rows by token, and the matrix that takes a hidden state to their inputs.

    head: vocabulary x width. basis: width x 256. One step a column of the quick rows, which the second
    matrix takes over; its common factor keeps the inputs near the size of the hidden state's.
    """
    basis = np.asarray(basis, dtype=np.float64)
    if basis.shape != (head.shape[1], QUICK) or not np.all(np.isfinite(basis)):
        raise ValueError('a head basis has the model width and 256 columns')
    quick = np.concatenate([np.asarray(head[i:i + 16384], dtype=np.float64) @ basis for i in range(0, len(head), 16384)])
    steps = np.maximum(np.quantile(np.abs(quick), 0.9999, axis=0), 1e-12)
    rows = np.clip(np.rint(quick / steps * 127), -127, 127).astype(np.int8)
    return rows, (basis * (steps / steps.mean())).T


def short_list(scores):
    """Positions that stay, in order. scores: integers by position."""
    groups = np.asarray(scores, dtype=np.int64).reshape(-1, GROUP)
    order = np.argsort(-groups, axis=1, kind='stable')[:, :2]
    best = np.take_along_axis(groups, order, axis=1)
    peak = np.maximum.accumulate(best[:, 0])[:, None]
    return (order + GROUP * np.arange(len(groups))[:, None])[(4 * best >= peak) | (best == peak)]


def pick(scores, values):
    """The winning position: values are exact results by position, read only for listed rows."""
    listed = short_list(scores)
    return int(listed[np.argmax(np.asarray(values)[listed])])


def head_image(quick, rows, scales, order):
    """Memory of a pick: quick rows, then a scale beat and a full row for every position."""
    width = 1024
    count, d = rows.shape
    full = np.zeros((count, 2, width), dtype=np.uint8)
    full[:, 0, :4] = np.asarray(scales, dtype='<u4')[order].view(np.uint8).reshape(-1, 4)
    full[:, 1, :d] = rows[order].view(np.uint8)
    return np.concatenate((quick[order].view(np.uint8).reshape(-1), full.reshape(-1))).view('<u4')
