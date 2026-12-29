from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "market_robustness.fast_metrics",
            ["cpp/fast_metrics.cpp"],
            extra_compile_args=["-O3"],
        )
    ]
)