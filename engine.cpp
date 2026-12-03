#pragma once
#include <iostream>
#include<random>
#include<vector>
#include<omp.h>
#include<string>
#include<iomanip>
#include<complex>
#define lapack_complex_float std::complex<float>
#define lapack_complex_double std::complex<double>
#include "Benchmark.cpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
std::vector<std::vector<BenchMarkStruct>> benchmarking_run_funct();
std::vector<std::vector<std::vector<BenchMarkStruct>>> Benchmark_executor_suite(int no_of_times = 10)
{
	std::vector<std::vector<std::vector<BenchMarkStruct>>> PYTHON_EXPORTER;
	for (int i = 0; i < no_of_times; i++)
	{
		PYTHON_EXPORTER.push_back(benchmarking_run_funct());
	}
	return PYTHON_EXPORTER;
}
PYBIND11_MODULE(engine, cpp_engine)
{
	pybind11::class_<BenchMarkStruct>(cpp_engine, "BenchingClass")
			.def_readonly("Type", &BenchMarkStruct::Type)
			.def_readonly("time", &BenchMarkStruct::time)
			.def_readonly("M", &BenchMarkStruct::M)
			.def_readonly("block_size", &BenchMarkStruct::block_size)
			.def_readonly("no_of_threads", &BenchMarkStruct::no_of_threads)
			.def_readonly("residuals", &BenchMarkStruct::residuals);
	cpp_engine.def("Benchmarkingsuite", &Benchmark_executor_suite, pybind11::arg("no_of_times") = 10);
}