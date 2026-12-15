#pragma once
#include<vector>

std::vector<double> Serial_LU(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M);
std::vector<double> Parallel_UB_LU(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M);
std::vector<double> Parallel_Blocked_LU(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M, int block_size);
std::vector<double> Serial_Cholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M);
std::vector<double> Parallel_UB_Cholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M);
std::vector<double> Parallel_Blocked_Cholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, int block_size, std::vector<double>& B, int M);
std::vector<double> covariance_matrix_calc_par(std::vector<double>& finan_matrix, int M, int N);
std::vector<double> covariance_matrix_calc(std::vector<double>& finan_matrix, int M, int N);
void empty_creation(std::vector<double>& L_mat, int M);