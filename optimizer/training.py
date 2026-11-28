from .features import vector


def fit_linear(rows):
    """Least squares on [bias + features] -> measured/analytical latency.

    `rows` are dicts with 'features' and 'latency'. This is a host cost model,
    not an on-chip MLP.
    """
    if len(rows) < 2:
        raise ValueError('need at least two labelled runs')
    xs = [vector(r['features']) for r in rows]
    ys = [float(r['latency']) for r in rows]
    width = len(xs[0])
    # Ridge-normal equation.
    xtx = [[sum(a[i] * a[j] for a in xs) + (1e-6 if i == j else 0)
            for j in range(width)] for i in range(width)]
    xty = [sum(a[i] * y for a, y in zip(xs, ys)) for i in range(width)]
    for i in range(width):
        pivot = max(range(i, width), key=lambda r: abs(xtx[r][i]))
        xtx[i], xtx[pivot] = xtx[pivot], xtx[i]
        xty[i], xty[pivot] = xty[pivot], xty[i]
        div = xtx[i][i]
        if abs(div) < 1e-12:
            continue
        xtx[i] = [v / div for v in xtx[i]]
        xty[i] /= div
        for r in range(width):
            if r == i:
                continue
            factor = xtx[r][i]
            xtx[r] = [a - factor * b for a, b in zip(xtx[r], xtx[i])]
            xty[r] -= factor * xty[i]
    return xty


def predict_latency(weights, features):
    x = vector(features)
    if len(weights) != len(x):
        raise ValueError('weight/feature mismatch')
    return max(1.0, sum(a * b for a, b in zip(weights, x)))
