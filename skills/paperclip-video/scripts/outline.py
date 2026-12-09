"""March an alpha mask into closed contours, keeping holes and detached islands."""


def contours(alpha, width, height, threshold=127.5):
    # Corners TL, TR, BR, BL; edge numbers follow the same order.
    # Separate diagonally touching foreground pixels (cases 5 and 10).
    cases = (
        (),
        ((3, 0),),
        ((0, 1),),
        ((3, 1),),
        ((1, 2),),
        ((3, 0), (1, 2)),
        ((0, 2),),
        ((3, 2),),
        ((2, 3),),
        ((2, 0),),
        ((0, 1), (2, 3)),
        ((2, 1),),
        ((1, 3),),
        ((1, 0),),
        ((0, 3),),
        (),
    )
    steps, points = {}, {}

    def pixel(x, y):
        return alpha[y * width + x] if 0 <= x < width and 0 <= y < height else 0

    for y in range(-1, height):
        for x in range(-1, width):
            corners = ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1))
            values = [pixel(*p) for p in corners]
            bits = sum(1 << i for i, v in enumerate(values) if v > threshold)
            for a, b in cases[bits]:
                keys = []
                for edge in (a, b):
                    j = (edge + 1) % 4
                    p, q = corners[edge], corners[j]
                    key = tuple(sorted((p, q)))
                    if key not in points:
                        t = (threshold - values[edge]) / (values[j] - values[edge])
                        points[key] = (
                            (p[0] + 0.5 + t * (q[0] - p[0])) / width,
                            (p[1] + 0.5 + t * (q[1] - p[1])) / height,
                        )
                    keys.append(key)
                steps[keys[0]] = keys[1]

    result = []
    while steps:
        first = current = next(iter(steps))
        loop = []
        while True:
            loop.append(points[current])
            current = steps.pop(current)
            if current == first:
                break
        # Drop collinear samples from straight edges without changing the cut.
        cleaned = []
        for i, (x, y) in enumerate(loop):
            a, b = loop[i - 1], loop[(i + 1) % len(loop)]
            if abs((x - a[0]) * (b[1] - y) - (y - a[1]) * (b[0] - x)) > 1e-10:
                cleaned.append((x, y))
        if len(cleaned) >= 3:
            result.append(cleaned)
    return result
