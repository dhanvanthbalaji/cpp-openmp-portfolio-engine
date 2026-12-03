#include <iostream>
#include<random>
#include<vector>
#include<omp.h>
#include<cmath>

/*2024BCS0012 Dhanvanth Balaji*/
void Cleaner_matrix(std::vector<double>& L_mat, int M);
void average_matrix_calc_par(std::vector<double>& finan_matrix, std::vector<double>& average_x_mat, int M, int N)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++)
    {
        double accum_sum = 0.0;
        for (int j = 0; j < N; j++)
        {
            accum_sum += finan_matrix[i*N + j];
        }
        average_x_mat[i] = accum_sum / (double)N;
    }
}
std::vector<double> covariance_matrix_calc_par(std::vector<double>& finan_matrix, int M, int N)
{
    std::vector<double> mean_xi(M, 0.0);
    std::vector<double> covar_i_j(M*static_cast<size_t>(M));
    average_matrix_calc_par(finan_matrix, mean_xi, M, N);
    #pragma omp parallel for schedule(guided)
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
void identity_creation(std::vector<double>& L_mat, int M);

int LU_Decomposition_Unblocked_par(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M)
{
    identity_creation(L_mat, M);
    for (int i = 0; i < M; i++)
    {
        double max_value = std::abs(covar_mat[i * M + i]);
        int max_index = i;
        for (int j = i + 1; j < M; j++)
        {
            if (max_value < std::abs(covar_mat[j * M + i]))
            {
                max_index = j;
                max_value = std::abs(covar_mat[j * M + i]);
            }
        }
        for (int k = 0; k < M; k++)
        {
            double swapper = covar_mat[max_index * M + k];
            covar_mat[max_index * M + k] = covar_mat[i * M + k];
            covar_mat[i * M + k] = swapper;
        }
        for (int m = 0; m < i; m++)
        {
            double swapper_1 = L_mat[max_index * M + m];
            L_mat[max_index * M + m] = L_mat[i * M + m];
            L_mat[i * M + m] = swapper_1;
        }
        double swapper_2 = B[max_index];
        B[max_index] = B[i];
        B[i] = swapper_2;
        if ((std::abs(covar_mat[i * M + i]) <= 1e-9))return -1;
        #pragma omp parallel for schedule(guided)
        for (int l = i + 1; l < M; l++)
        {
            double multiplier = covar_mat[l * M + i] / covar_mat[i * M + i];
            for (int k = i; k < M; k++)
            {
                covar_mat[l * M + k] -= (covar_mat[i * M + k] * multiplier);
            }
            L_mat[l * M + i] = multiplier;
        }

    }
    //U_mat
    U_mat = covar_mat;
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < i; j++)
        {
            U_mat[i * M + j] = 0.0;
        }
    }
    return 1;
}




int LU_Decomposition_par(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M, int start, int end)
{
    for (int i = start; i < end; i++)
    {
        double max_value = std::abs(covar_mat[i*M + i]);
        int max_index = i;
        for (int j = i + 1; j < M; j++)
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
        if ((std::abs(covar_mat[i*M + i]) <= 1e-9))return -1;
        #pragma omp parallel for schedule(guided)
        for (int l = i + 1; l < M; l++)
        {
            double multiplier = covar_mat[l*M + i] / covar_mat[i*M + i];
            for (int k = i; k < end; k++)
            {
                covar_mat[l*M + k] -= (covar_mat[i*M + k] * multiplier);
            }
            L_mat[l*M + i] = multiplier;
        }

    }

    return 1;
}
void tiling_LU_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& U_mat, std::vector<double>& B, int M, int block_size)
{
    /*Manual Splitting*/
    if (M <= 0 || block_size <= 0 || static_cast<size_t>(M) * M != covar_mat.size())return;
    if (M < block_size)
    {
        block_size = M;
    }
    identity_creation(L_mat, M);
    std::vector<int> list_sizes((M / block_size) + 1);
    int start = 0;
    int end = block_size;
    int no = 0;
    list_sizes[no++] = end;
    while (end < M)
    {
        start = end;
        if ((M - start) > block_size)
        {
            end += block_size;
            list_sizes[no++] = end;
        }
        else
        {
            end = M;
            list_sizes[no++] = end;
        }
    }
    /*Tiling/Blocking Phase*/
    start = 0;
    end = list_sizes[0];
    for (int starter_index = 0; starter_index < no; starter_index++)
    {
        end = list_sizes[starter_index];
        if (LU_Decomposition_par(covar_mat, L_mat, U_mat, B, M, start, end) == -1)return;
        #pragma omp parallel for schedule(static)
        for (int i = end; i < M; i++)
        {
            for (int j = start + 1; j < end; j++)
            {
                double sum = 0.0;
                for (int k = start; k < j; k++)
                {
                    sum += covar_mat[k*M + i] * L_mat[j*M + k];
                }
                covar_mat[j * M + i] -= sum;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int k = end; k < M; k++)
        {
            for (int j = start; j < end; j++)
            {
                double common_value = L_mat[k * M + j];
                for (int i = end; i < M; i++)
                {
                    covar_mat[k*M + i] -= (covar_mat[j*M + i] * common_value);
                }
            }
        }
        start = end;
    }
    //U_mat
    U_mat = covar_mat;
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < i; j++)
        {
            U_mat[i*M + j] = 0.0;
        }
    }
}
/*--------------------------------------------Cholesky Decomposition---------------------------------------------------------------------*/
void transpose_matrix_converter_par(std::vector<double>& covar_mat, std::vector<double>& trans_mat, int M)
{
    #pragma omp parallel for
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < M; j++)
        {
            trans_mat[i*M + j] = covar_mat[j*M + i];
        }
    }
}
void Cholesky_Decomposition_Par(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, std::vector<double>& B, int M)
{
    Cleaner_matrix(L_mat, M);
    /*final offshots*/
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j <= i; j++)
        {
            double summation = 0.0;
            #pragma omp parallel for reduction(+:summation)
            for (int k = 0; k < j; k++)
            {
                summation += L_mat[i*M + k] * L_mat[j*M + k];
            }
            if (i == j)
            {
                L_mat[i*M + j] = std::sqrt(covar_mat[i*M + j] - summation);
            }
            else
            {
                L_mat[i*M + j] = (covar_mat[i*M + j] - summation) / L_mat[j*M + j];
            }
        }
    }
    Cleaner_matrix(L_mat_transpo, M);
    transpose_matrix_converter_par(L_mat, L_mat_transpo, M);
}
void inplace_creator(std::vector<double>& covar_mat, std::vector<double>& L_mat, int M)
{
    Cleaner_matrix(L_mat, M);
    for (int i = 0; i < M; i++)
    {
        for (int j = i; j < M; j++)
        {
            L_mat[j*M + i] = covar_mat[j*M + i];
        }
    }
}

void CCholesky_Decomposition(std::vector<double>& covar_mat, std::vector<double>& L_mat, int M, int start, int end)
{
   
    /*final offshots*/
    for (int i = start; i < end; i++)
    {
        /*Phase 1*/
        /*Diagonals*/
        double summation = 0.0;
        for (int k = start; k < i; k++)
        {

            summation += L_mat[i*M + k] * L_mat[i*M + k];
        }
        double diag = (L_mat[i * M + i] - summation);
        if (diag <= 1e-12)return;
        L_mat[i*M + i] = std::sqrt(diag);
        /*off diagonals*/
        for (int j = i + 1; j < end; j++)
        {
            double summation = 0.0;
            for (int k = start; k < i; k++)
            {

                summation += L_mat[i*M + k] * L_mat[j*M + k];
            }
            L_mat[j*M + i] = (L_mat[j*M + i] - summation) / L_mat[i*M + i];
        }

    }
    
    for (int i = start; i < end; i++)
    {
        #pragma omp parallel for schedule(static)
        for (int j = end; j < M; j++)
        {
            double summation = 0.0;
            for (int k = start; k < i; k++)
            {

                summation += L_mat[i*M + k] * L_mat[j*M + k];
            }
            L_mat[j*M + i] = (L_mat[j*M + i] - summation) / L_mat[i*M + i];
        }
    }
}
void tiler_CCholesky(std::vector<double>& covar_mat, std::vector<double>& L_mat, std::vector<double>& L_mat_transpo, int &block_size, int M)
{
    if (M <= 0 || block_size <= 0 || static_cast<size_t>(M)*M != covar_mat.size())return;
    inplace_creator(covar_mat, L_mat, M);
    std::vector<int> list(((M / block_size) + 1));
    int i = 0;
    int j = 0;
    /*This is block size list array pushing*/
    while (i < M)
    {

        if (M - i <= block_size)
        {
            i = M;
            list[j] = M;
            break;
        }
        else
        {
            i += block_size;
            list[j++] = i;
        }
    }
    int start = 0;
    int end = 0;
    for (int k = 0; k <= j; k++)
    {
        end = list[k];
        CCholesky_Decomposition(covar_mat, L_mat, M, start, end);
        #pragma omp parallel for schedule(dynamic)
        for (int m = end; m < M; m++)
        {
            for (int n = end; n <= m; n++)
            {
                double sum = 0.0;
                for (int y = start; y < end; y++)
                {
                    sum += L_mat[m*M + y] * L_mat[n*M + y];
                }
                L_mat[m * M + n] -= sum;
            }
        }
        start = end;
    }
    Cleaner_matrix(L_mat_transpo, M);
    transpose_matrix_converter_par(L_mat, L_mat_transpo, M);
}