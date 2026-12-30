"""Small deterministic workloads used by the comparison smoke example."""


def baseline(size: int) -> list[float]:
    return [sum(float(index) for index in range(value + 1)) for value in range(size)]


def candidate(size: int) -> list[float]:
    return [value * (value + 1) / 2 for value in range(size)]


def different(size: int) -> list[float]:
    return [value for value in range(size)]
