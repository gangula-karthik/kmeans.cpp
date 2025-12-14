from setuptools import setup, Extension
import pybind11

cpp_args = ['-std=c++11']

ext_modules = [
    Extension(
        'kmeans_cpp',    
        ['bindings.cpp'],
        include_dirs=[pybind11.get_include(), '.'],
        language='c++',
        extra_compile_args=cpp_args,
    ),
]

setup(
    name='kmeans_cpp',
    version='0.0.1',
    author='gangula-karthik',
    description='C++ KMeans bindings',
    ext_modules=ext_modules,
)