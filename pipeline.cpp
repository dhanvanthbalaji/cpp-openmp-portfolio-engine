#include<iostream>
#include<stdexcept>
#include<vector>
#include<cmath>
#include "engine.hpp"
#include "pipeline.hpp"
void normalization(std::vector<double>& unnorm_vector, int M);
std::vector<double> find_finan_proccessed(int N, int M, std::vector<double> portfolio)
{
	if (N <= 0 || M <= 0)
	{
		throw std::invalid_argument("The size of the matrix has to be positive and greater than 0\n");
	}
	if ((portfolio.size() != static_cast<size_t>(N)* static_cast<size_t>(M)))
	{
		throw std::invalid_argument("The matrix hasent been copied properly as teh size is not meeting\n");
	}
	for (size_t i = 0; i < portfolio.size(); i++)
	{
		if (!(std::isfinite(portfolio[i])))
		{
			throw std::invalid_argument("The values in the matrix are not finite\n");
		}
	}
	std::vector<double> finan_matrix(static_cast<size_t>(M) * static_cast<size_t>(N));
	std::vector<double> L_mat(static_cast<size_t>(M) * static_cast<size_t>(M));
	std::vector<double> B(static_cast<size_t>(M), 1.0);
	std::vector<double> L_mat_transpo(static_cast<size_t>(M) * static_cast<size_t>(M));
	finan_matrix = covariance_matrix_calc_par(portfolio, M, N);
	std::vector<double> unnorm_vect(static_cast<size_t>(M));
	try
	{
		/*Cholesky Decomposition*/
		unnorm_vect = Parallel_Blocked_Cholesky(finan_matrix, L_mat, L_mat_transpo, 64, B, M);
	}
	catch (const std::runtime_error&)
	{
		/*LU decomposition*/
		unnorm_vect = Parallel_Blocked_LU(finan_matrix, L_mat, L_mat_transpo, B, M, 64);
	}
	normalization(unnorm_vect, M);
	return unnorm_vect;
}