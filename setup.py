# setup.py
from setuptools import setup, Extension
import pybind11
import numpy as np
from setuptools.command.build_ext import build_ext
import sys
import os

# 自定義建構指令，確保包含正確的頭文件路徑
class BuildExt(build_ext):
    def build_extensions(self):
        # 如果使用 gcc/g++，添加適當的編譯標誌
        if self.compiler.compiler_type == 'unix':
            for e in self.extensions:
                e.extra_compile_args.extend([
                    '-std=c++17',
                    '-O3',
                    '-Wall',
                    '-lfftw3f'
                ])
                e.extra_link_args = ['-lstdc++']
        super().build_extensions()

ext_modules = [
    Extension(
        'audiopre',
        sources=['PyAudioProcessing.cpp', 'AudioPreprocessing.cpp'],
        include_dirs=[
            pybind11.get_include(),
            np.get_include(),
            '.'  # 包含當前目錄，以便找到 AudioPreprocessing.h
        ],
        libraries=['fftw3f'],  # 鏈接 FFTW 庫
        language='c++'
    ),
]

setup(
    name='audiopre',
    version='0.1',
    description='Audio preprocessing library compatible with torchaudio',
    author='Your Name',
    author_email='your.email@example.com',
    cmdclass={'build_ext': BuildExt},
    ext_modules=ext_modules,
    install_requires=['numpy'],
    python_requires='>=3.6',
    zip_safe=False,
)