#include <iostream>
#include<random>
#include<vector>
#include<omp.h>
#include<cmath>
#include<stdexcept>
void Cleaner_matrix(std::vector<double>& L_mat, int M)
{
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < M; j++)
        {
            L_mat[i * M + j] = 0.00;
        }
    }
}
void identity_creation(std::vector<double>& L_mat, int M)
{
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < M; j++)
        {
            if (i == j)
            {
                L_mat[i * M + j] = 1.0;
            }
            else
            {
                L_mat[i * M + j] = 0.0;
            }
        }
    }
}
void empty_creation(std::vector<double>& L_mat, int M)
{
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < M; j++)
        {
            L_mat[static_cast<size_t>(i) * M + j] = 0.0;
        }
    }
}
std::vector<double> forward_sub(std::vector<double>& Left, std::vector<double>& Right, int M)
{
    if (M <= 0)
    {
        throw std::invalid_argument("The value of M cannot be less than 1\n");
    }
    if (Left.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of the left matrix is not M*M\n");
    }
    if (Right.size() != (static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of the right matrix is not M\n");
    }
    std::vector<double> answers(M, 0.0);
    for (int i = 0; i < M; i++)
    {
        if (!(std::abs(Left[i * M + i]) > 1e-15))
        {
            throw std::runtime_error("The values of the matrix under runtime has very low numbers, pls feed a valid matrix\n");
        }
        double sum = Right[i];
        for (int j = 0; j <= i - 1; j++)
        {
            sum -= Left[i * M + j] * answers[j];
        }
        answers[i] = sum / Left[i * M + i];
    }
    return answers;
}
std::vector<double> backward_sub(std::vector<double>& Left, std::vector<double>& Right, int M)
{
    if (M <= 0)
    {
        throw std::invalid_argument("The value of M cannot be less than 0\n");
    }
    if (Left.size() != (static_cast<size_t>(M) * static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of the left matrix is not M*M\n");
    }
    if (Right.size() != (static_cast<size_t>(M)))
    {
        throw std::invalid_argument("The size of the right matrix is not M\n");
    }
    std::vector<double> answers(M, 0.0);
    for (int i = M - 1; i >= 0; i--)
    {
        if (!(std::abs(Left[i * M + i]) > 1e-15))
        {
            throw std::runtime_error("The values of the matrix under runtime has very low numbers, pls feed a valid matrix\n");
        }
        double sum = Right[i];
        for (int j = i + 1; j < M; j++)
        {
            sum -= Left[i * M + j] * answers[j];
        }
        answers[i] = sum / Left[i * M + i];
    }
    return answers;
}
void normalization(std::vector<double>& unnorm_vector, int M)
{
    if (M <= 0)
    {
        throw std::invalid_argument("The value of M cannot be less than 0\n");
    }
    if (unnorm_vector.size() != static_cast<size_t>(M))
    {
        throw std::invalid_argument("The size of unnorm_vector is not M\n");
    }
    double norm_sum = 0.0;
    for (int i = 0; i < M; i++)
    {
        norm_sum += unnorm_vector[i];
    }
    if (!(std::abs(norm_sum) > 1e-15))
    {
        throw std::runtime_error("The values of the matrix under runtime has very low numbers, pls feed a valid matrix\n");
    }
    for (int j = 0; j < M; j++)
    {
        unnorm_vector[j] /= norm_sum;
    }
}