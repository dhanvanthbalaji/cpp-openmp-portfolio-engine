#pragma once
#include<string>
#include<vector>
/*2024BCS0012 Dhanvanth Balaji*/
struct BenchMarkStruct
{
    std::string Type; /*Blocked(LU/Cholesky)/Unblocked/(LU/Cholesky)*/
    double time;
    int M;
    int block_size;
    int no_of_threads;
    double residuals;
};
inline BenchMarkStruct python_transferer(const std::string& type, double duration, int M, int size_of_block, int threads_no, double residual)
{
    BenchMarkStruct entry;
    entry.Type = type;
    entry.time = duration;
    entry.M = M;
    entry.block_size = size_of_block;
    entry.no_of_threads = threads_no;
    entry.residuals = residual;
    return entry;
}
std::vector<std::vector<BenchMarkStruct>> benchmarking_run_funct();