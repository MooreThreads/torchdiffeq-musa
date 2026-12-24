import os
import re
import setuptools


# for simplicity we actually store the version in the __version__ attribute in the source
here = os.path.realpath(os.path.dirname(__file__))
with open(os.path.join(here, 'torchdiffeq', '__init__.py')) as f:
    meta_match = re.search(r"^__version__ = ['\"]([^'\"]*)['\"]", f.read(), re.M)
    if meta_match:
        version = meta_match.group(1)
    else:
        raise RuntimeError("Unable to find __version__ string.")


ext_modules = []
cmdclass = {}
try:
    import torch_musa  # noqa: F401
    from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension

    ext_modules.append(
        MUSAExtension(
            name="torchdiffeq._impl._musa_fp64_ops",
            sources=["torchdiffeq/_impl/csrc/musa_fp64_ops.mu"],
            extra_compile_args={"cxx": ["-O3"], "mcc": ["-O3"]},
        )
    )
    cmdclass["build_ext"] = BuildExtension
except ImportError:
    pass


setuptools.setup(
    name="torchdiffeq",
    version=version,
    author="Ricky Tian Qi Chen",
    author_email="rtqichen@cs.toronto.edu",
    description="ODE solvers and adjoint sensitivity analysis in PyTorch.",
    url="https://github.com/rtqichen/torchdiffeq",
    packages=setuptools.find_packages(),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    install_requires=['torch>=1.5.0', 'scipy>=1.4.0'],
    python_requires='~=3.6',
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
    ],
)
