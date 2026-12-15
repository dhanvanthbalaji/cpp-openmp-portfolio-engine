#include <iostream>
#include<random>
#include<vector>
#include<cmath>
#include<stdexcept>
/*2024BCS0012 Dhanvanth Balaji*/
void average_matrix_calc(std::vector<double>& finan_matrix, std::vector<double>& average_x_mat, int M, int N)
{
    if (M <= 0 || N <= 0)
    {
        throw std::invalid_argument("The number of assets/ number of days  are 0/negative which is impossible.");
    }
    else if (finan_matrix.size() != (static_cast<size_t>(M) * static_cast<size_t>(N)))
    {
        throw std::invalid_argument("The size of finan_mat is not correct to do creation of average matrix for M assets during N Period\n");
    }
    else if (average_x_mat.size() != static_cast<size_t>(M))
    {
        throw std::invalid_argument("The size of finan_mat is not correct to do creation of average matrix for M assets during N Period\n");
    }
    else {}
    for (int i = 0; i < M; i++)
    {
        double accum_sum = 0.0;
        for (int j = 0; j < N; j++)
        {
            accum_sum += finan_matrix[i*N + j];
        }
        average_x_mat[i] = accum_sum/(double)N;
    }
}
std::vector<double> covariance_matrix_calc(std::vector<double>& finan_matrix, int M, int N)
{
    if (N < 2 || M <= 0)
    {
        throw std::invalid_argument("Error: Either the number of days per assets are lesser than 2 or there is a no/negative number of assets!\n");
    }
    else if (finan_matrix.size() != static_cast<size_t>(N) * static_cast<size_t>(M))
    {
        throw std::invalid_argument("The Matrix dimensions do not match the number of assets and its possible combinations\n");
    }
    else {}
    std::vector<double> mean_xi(M, 0.0);
    std::vector<double> covar_i_j(M * static_cast<size_t>(M));
    average_matrix_calc(finan_matrix, mean_xi, M, N);
    for (int i = 0; i < M; i++)
    {
        for (int j = i; j < M; j++)
        {
            
            double covariance = 0.0;
            for (int k = 0; k < N;k++)
            {
                double x_deviation = finan_matrix[i*N + k] - mean_xi[i];
                double y_deviation = finan_matrix[j*N + k] - mean_xi[j];
                double co_var_dev = x_deviation * y_deviation;
                covariance += co_var_dev;

            }
            covar_i_j[i*M + j] = covariance / (N - 1);
            covar_i_j[j*M + i] = covariance / (N - 1);
            if (i == j)
            {
                covar_i_j[i*M + j] += 1e-7;
            }
        }
    }
    return covar_i_j;
}
/*-----------------------------------------------------LU FACTORIZATION-------------------------------------------------------------------------------------------------*/
void Cleaner_matrix(std::vector<double>& L_mat, int M);
int LU_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M)
{
    if (M <= 0)
    {
        throw std::invalid_argument("The number of assets are 0/negative which is impossible.");
    }
    else if (covar_mat.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)) || (B.size() != static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of covar_mat or B is not correct to do LU Decomposition for M assets\n");
    }
    else if (L_mat.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of L_mat is not sufficent to find the LU decomposition of M number of assets\n");
    }
    else if (U_mat.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of U_mat is not sufficent to find the LU decomposition of M number of assets\n");
    }
    else {}
    Cleaner_matrix(L_mat, M);
    Cleaner_matrix(U_mat, M);
    for (int i = 0; i < M; i++)
    {
        double max_value = std::abs(covar_mat[i*M + i]);
        int max_index = i;
        for (int j = i+1; j < M; j++)
        {
            if (max_value < std::abs(covar_mat[j*M + i]))
            {
                max_index = j;
                max_value = std::abs(covar_mat[j*M + i]);
            }
        }
        for (int k = 0; k < M; k++)
        {
            double swapper = covar_mat[max_index*M + k];
            covar_mat[max_index*M + k] = covar_mat[i*M + k];
            covar_mat[i*M + k] = swapper;
        }
        for (int m = 0; m < i; m++)
        {
            double swapper_1 = L_mat[max_index*M + m];
            L_mat[max_index*M + m] = L_mat[i*M + m];
            L_mat[i*M + m] = swapper_1;
        }
        double swapper_2 = B[max_index];
        B[max_index] = B[i];
        B[i] = swapper_2;
        if ((std::abs(covar_mat[i * M + i]) <= 1e-9))
        {
            throw std::runtime_error("The Diagonal elements have values that is lesser than 0.000000001 (10^-9)\n");
        }
        for (int l = i + 1; l < M; l++)
        {
            double multiplier = covar_mat[l*M + i] / covar_mat[i*M + i];
            for (int k = 0; k < M; k++)
            {
                covar_mat[l*M + k] -= (covar_mat[i*M + k] * multiplier);
            }
            L_mat[l*M + i] = multiplier;
        }

    }
    U_mat = covar_mat;
    for (int i = 0; i < M; i++)
    {
        L_mat[i * M + i] = 1.0;
        for (int j = 0; j < i; j++)
        {
            U_mat[i*M + j] = 0.0;
        }
    }
    return 1;
}
std::vector<double> forward_sub(std::vector<double>& Left, std::vector<double>& Right, int M);
std::vector<double> backward_sub(std::vector<double>& Left, std::vector<double>& Right, int M);
void normalization(std::vector<double>& unnorm_vector, int M);
/*--------------------------------------------Cholesky Decomposition---------------------------------------------------------------------*/
void transpose_matrix_converter(std::vector<double>& covar_mat, std::vector<double>& trans_mat, int M)
{
    if (M <= 0)
    {
        throw std::invalid_argument("The number of assets are 0/negative which is impossible.");
    }
    else if (covar_mat.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of covar_mat is not correct to do Cholesky Decomposition for M assets\n");
    }
    else if (trans_mat.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of trans_mat is not correct to do Cholesky Decomposition for M assets\n");
    }
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < M; j++)
        {
            trans_mat[i*M + j] = covar_mat[j*M + i];
        }
    }
}
void Cholesky_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M)
{
    if (M <= 0)
    {
        throw std::invalid_argument("The number of assets are 0/negative which is impossible.");
    }
    else if (covar_mat.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)) || (B.size() != static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of covar_mat or B is not correct to do Cholesky Decomposition for M assets\n");
    }
    else if (L_mat.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of L_mat is not sufficent to find the Cholesky decomposition of M number of assets\n");
    }
    else if (L_mat_transpo.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of L_mat_transpo is not sufficent to find the Cholesky decomposition of M number of assets\n");
    }
    else {}
    Cleaner_matrix(L_mat, M);
    /*final offshots*/
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j <= i; j++)
        {
            double summation = 0.0;
            for (int k = 0; k < j; k++)
            {
                summation += L_mat[i*M + k] * L_mat[j*M +k];
            }
            if (i == j)
            {
                double value = covar_mat[i * M + j] - summation;
                if (value <= 1e-18)
                {
                    throw std::runtime_error("The diagonal element is very small leading to the an imagainary value to be outputed after square root (i.e. NAN in any programming language)\n");
                }
                L_mat[i*M + j] = std::sqrt(value);
            }
            else
            {
                L_mat[i*M + j] = (covar_mat[i*M + j] - summation) / L_mat[j*M + j];
            }
        }
    }
    Cleaner_matrix(L_mat_transpo, M);
    transpose_matrix_converter(L_mat, L_mat_transpo, M);
}