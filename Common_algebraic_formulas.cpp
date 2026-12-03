#include <iostream>
#include<random>
#include<vector>
#include<omp.h>
#include<cmath>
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
    std::vector<double> answers(M, 0.0);
    for (int i = 0; i < M; i++)
    {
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
    std::vector<double> answers(M, 0.0);
    for (int i = M - 1; i >= 0; i--)
    {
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
    double norm_sum = 0.0;
    for (int i = 0; i < M; i++)
    {
        norm_sum += unnorm_vector[i];
    }
    for (int j = 0; j < M; j++)
    {
        unnorm_vector[j] /= norm_sum;
    }
}