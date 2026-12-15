"""Librarian benchmark extension; no Uni-Agent or training-loop dependency."""


def create_benchmark(config, base):
    from .suite import LibrarianBenchmark

    return LibrarianBenchmark(config, base)


__all__ = ["create_benchmark"]
