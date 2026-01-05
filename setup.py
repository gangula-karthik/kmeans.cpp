from setuptools import setup, Extension
import pybind11
import platform
import os

# Base compile flags
cpp_args = ['-std=c++14']
link_args = []
library_dirs = []

# Prepare include dirs
include_dirs = [pybind11.get_include(), 'include', 'kmeans_cpp']

# Add OpenMP flags for macOS (clang + libomp) or other platforms
if platform.system() == 'Darwin':
    cpp_args += ['-Xpreprocessor', '-fopenmp']
    link_args += ['-lomp']
    # Homebrew/install paths for libomp
    brew_opt_paths = [
        '/opt/homebrew/opt/libomp',
        '/usr/local/opt/libomp',
        '/opt/homebrew',
        '/usr/local'
    ]
    for p in brew_opt_paths:
        inc = os.path.join(p, 'include')
        lib = os.path.join(p, 'lib')
        if os.path.exists(inc) and inc not in include_dirs:
            include_dirs.append(inc)
        if os.path.exists(lib) and lib not in library_dirs:
            library_dirs.append(lib)
else:
    # On Linux, use -fopenmp for compile and link
    cpp_args += ['-fopenmp']
    link_args += ['-fopenmp']

ext_modules = [
    Extension(
        'kmeans_cpp.kmeans_cpp',
        ['kmeans_cpp/bindings.cpp', 'src/factory.cpp', 'src/kmeans_cpu.cpp'],
        include_dirs=include_dirs,
        language='c++',
        extra_compile_args=cpp_args,
        extra_link_args=link_args,
        library_dirs=library_dirs,
    ),
]

setup(
    name='kmeans-cpp',
    version='0.1.0',
    author='Karthik Gangula',
    author_email='your.email@example.com',
    description='A fast C++ KMeans implementation with Python bindings',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/kmeans-cpp',
    packages=['kmeans_cpp'],
    ext_modules=ext_modules,
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: C++',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    python_requires='>=3.8',
    install_requires=['pybind11'],
    extras_require={
        'dev': ['pytest', 'numpy'],
    },
    test_suite='tests',
)