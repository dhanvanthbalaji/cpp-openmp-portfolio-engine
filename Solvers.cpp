#include <iostream>
#include<random>
#include<vector>
#include<omp.h>
#include<string>
#include<iomanip>
/*Helper functions*/
void Cleaner_matrix(std::vector<double>& L_mat, int M);
void identity_creation(std::vector<double>& L_mat, int M);
std::vector<double> forward_sub(std::vector<double>& Left, std::vector<double>& Right, int M);
std::vector<double> backward_sub(std::vector<double>& Left, std::vector<double>& Right, int M);
void normalization(std::vector<double>& unnorm_vector, int M);

/*X any Y creators*/
void average_matrix_calc(std::vector<double>& finan_matrix, std::vector<double>& average_x_mat, int M, int N);
void average_matrix_calc_par(std::vector<double>& finan_matrix, std::vector<double>& average_x_mat, int M, int N);

/*Covariance calculations*/
std::vector<double> covariance_matrix_calc(std::vector<double>& finan_matrix, int M, int N);
std::vector<double> covariance_matrix_calc_par(std::vector<double>& finan_matrix, int M, int N);


/*serial LU*/
int LU_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M);

/*parallel LU Unblocked*/
void LU_Decomposition_Unblocked_par(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M);

/*parallel LU Blocked*/
void LU_Decomposition_par(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M, int start, int end);
void tiling_LU_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M, int block_size);

/*Serial Cholesky Prerequistes*/
void transpose_matrix_converter(std::vector<double>& covar_mat, std::vector<double>& trans_mat, int M);

/*Serial Cholesky*/
void Cholesky_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M);

/*Parallel Cholesky Prerequistes*/
void transpose_matrix_converter_par(std::vector<double>& covar_mat, std::vector<double>& trans_mat, int M);

/*Unblocked Parallel Cholesky*/
void Cholesky_Decomposition_Par(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M);

/*Blocked Parallel Cholesky*/
void CCholesky_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, int M, int start, int end);
void tiler_CCholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, int block_size, int M);

/*Solver files*/
std::vector<double> Serial_LU(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M)
{
    LU_Decomposition(covar_mat, L_mat, U_mat, B, M);
    std::vector<double> X_vect = forward_sub(L_mat, B, M);
    std::vector<double> Y_vect = backward_sub(U_mat, X_vect, M);
    return Y_vect;
}
std::vector<double> Parallel_UB_LU(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M)
{
    LU_Decomposition_Unblocked_par(covar_mat, L_mat, U_mat, B, M);
    std::vector<double> X_vect = forward_sub(L_mat, B, M);
    std::vector<double> Y_vect = backward_sub(U_mat, X_vect, M);
    return Y_vect;
}
std::vector<double> Parallel_Blocked_LU(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M, int block_size)
{
    tiling_LU_Decomposition(covar_mat, L_mat, U_mat, B, M, block_size);
    std::vector<double> X_vect = forward_sub(L_mat, B, M);
    std::vector<double> Y_vect = backward_sub(U_mat, X_vect, M);
    return Y_vect;
}
std::vector<double> Serial_Cholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M)
{
    Cholesky_Decomposition(covar_mat, L_mat, L_mat_transpo, B, M);
    std::vector<double> X_vect = forward_sub(L_mat, B, M);
    std::vector<double> Y_vect = backward_sub(L_mat_transpo, X_vect, M);
    return Y_vect;
}
std::vector<double> Parallel_UB_Cholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M)
{
    Cholesky_Decomposition_Par(covar_mat, L_mat, L_mat_transpo, B, M);
    std::vector<double> X_vect = forward_sub(L_mat, B, M);
    std::vector<double> Y_vect = backward_sub(L_mat_transpo, X_vect, M);
    return Y_vect;
}
std::vector<double> Parallel_Blocked_Cholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, int block_size, std::vector<double>& B, int M)
{
    tiler_CCholesky(covar_mat, L_mat, L_mat_transpo, block_size, M);
    std::vector<double> X_vect = forward_sub(L_mat, B, M);
    std::vector<double> Y_vect = backward_sub(L_mat_transpo, X_vect, M);
    return Y_vect;
}