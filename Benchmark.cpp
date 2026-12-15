#include <iostream>
#include<random>
#include<vector>
#include<omp.h>
#include<string>
#include<cmath>
#include<iomanip>
#include<cfloat>
#include<algorithm>
#define lapack_complex_float std::complex<float>
#define lapack_complex_double std::complex<double>
#define LAPACK_COMPLEX_CPP
#include <complex>
#include <lapacke.h>
#include<cblas.h>
#include "Benchmarking.hpp"
#include "engine.hpp"
#include<stdexcept>

inline void omp_cooldown_period(double seconds = 0.05)
{
    double starter_1 = omp_get_wtime();
    while ((omp_get_wtime() - starter_1) < seconds)
    {
        #pragma omp flush
    }
}


/*--------------------------------------------------------MATRIX CREATION---------------------------------------------------------------------------------------------------*/
void define_random_finan_mat(std::vector<double>& finan_matrix, int M, int N)
{
    if (N < 2 || M <= 0)
    {
        throw std::invalid_argument("Error: Either the number of days per assets are lesser than 2 or there is a no/negative number of assets!\n");
    }
    else if (finan_matrix.size() != static_cast<size_t>(N) * static_cast<size_t>(M))
    {
        throw std::invalid_argument("The Matrix dimensions do not match the number of assets and its possible combinations\n");
    }
    else if (N <= M)
    {
        throw std::invalid_argument("The number of periods musy be strictly greater than the number of assets in the portfolio\n");
    }
    else {}
    std::random_device rd;
    std::default_random_engine engine(rd());
    std::student_t_distribution<double> dist(4.0);
    /*realistic market simulated scale factor and mean drift*/
    double scale_factor = 0.015;
    double mean_drift = 0.0003;
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < N; j++)
        {
            finan_matrix[static_cast<size_t>(i) * N + j] = (mean_drift + (dist(engine) * scale_factor));
        }
    }
}
void B_matrix(std::vector<double>& new_vector, int M)
{
    if(M <= 0)
    {
        throw std::invalid_argument("The number of assets cannot be 0/negative in size otherwise it is impossible to cretae an optimal portfolio\n");
    }
    else if (new_vector.size() != static_cast<size_t>(M))
    {
        throw std::invalid_argument("The Matrix dimensions do not match the number of assets and its possible combinations\n");
    }
    for (int i = 0; i < M; i++)
    {
        new_vector[i] = 1.0;
    }
}
double compute_infinite_backward_error(std::vector<double>& covar_mat, std::vector<double>& X, int M)
{
    if (M <= 0)
    {
        throw std::invalid_argument("The number of assets cannot be 0/negative in size otherwise it is impossible to cretae an optimal portfolio\n");
    }
    else if (covar_mat.size() != static_cast<size_t>(M) * static_cast<size_t>(M))
    {
        throw std::invalid_argument("The Matrix dimensions do not match the number of assets and its possible combinations\n");
    }
    else if (X.size() != static_cast<size_t>(M))
    {
        throw std::invalid_argument("The Matrix dimensions do not match the number of assets and its possible combinations\n");
    }
    double max = 0.0;
    for (int j = 0; j < M; j++)
    {
        double dot = 0.0;
        for (int i = 0; i < M; i++)
        {
            dot += covar_mat[static_cast<size_t>(j) * M + i] * X[i];
        }
        double total = std::abs(1.0 - dot);
        max = std::max(max, total);
    }
    double max_1 = 0.0;
    for (int j = 0; j < M; j++)
    {
        double t = 0.0;
        for (int i = 0; i < M; i++)
        {
            t += std::abs(covar_mat[static_cast<size_t>(j) * M + i]);
        }
        max_1 = std::max(max_1, t);
    }
    double max_2 = 0.0;
    for (int j = 0; j < M; j++)
    {
        double t = std::abs(X[j]);
        if (!std::isfinite(t))
        {
            throw std::runtime_error("Non-finite entry encountered in solution vector X\n");
        }
        max_2 = std::max(max_2, t);
    }
    double infinite_backward_error = max / ((max_2*max_1) + 1.0);
    if (!std::isfinite(infinite_backward_error))
    {
        throw std::runtime_error("The value that is being calulated as infinite backward error is not finite (i.e. it has exploded to a large value)\n");
    }
    return infinite_backward_error;
}

/*---------------------------------------------------------Running the Benchmarking------------------------------------------------------------------------------------------------*/
std::vector<std::vector<BenchMarkStruct>> benchmarking_run_funct()
{   //Stage 0: getting a vector with the type of benchmark
    std::vector<BenchMarkStruct> Result;
    std::vector<BenchMarkStruct> Result_2;
    std::vector<BenchMarkStruct> Result_3;
    std::vector<BenchMarkStruct> Result_4;
    /*Stage 1: Finding the optimal block size*/
    int M = 2048;
    int N = 2048 + 128;
    /*Original*/
    std::vector<double> B(M);
    B_matrix(B, M);
    std::vector<double> tester(static_cast<size_t>(M) * N);
    define_random_finan_mat(tester, M, N);
    tester = covariance_matrix_calc_par(tester, M, N);
    /*Copies for Serial*/
    /*Serial Cholesky*/
    auto tester_SCholesky = tester;
    auto B_SCholesky = B;
    /*Serial LU*/
    auto B_SLU = B;
    auto tester_SLU = tester;
    /*Copies for the parallel Cholesky and parallel LU */
    /*Parallel Cholesky*/
        /*Unblocked*/
    auto tester_Cholesky = tester;
    auto B_UBCholesky = B;
    /*Blocked*/
    auto tester_BCholesky = tester;
    auto B_BCholesky = B;
    /*Parallel LU*/
        /*Unblocked*/
    auto tester_LU = tester;
    auto B_LU = B;
    /*Blocked*/
    auto tester_BLU = tester;
    auto B_BLU = B;

    /*Standard matrices*/
    std::vector<double> L_mat((static_cast<size_t>(M) * M), 0.0);
    auto U_mat = L_mat;

    double start_SC = omp_get_wtime();
    std::vector<double> X = Serial_Cholesky(tester_SCholesky, L_mat, U_mat, B_SCholesky, M);
    double end_SC = omp_get_wtime();
    Result.push_back(python_transferer("Serial Cholesky", (end_SC - start_SC), M, -1, 1, compute_infinite_backward_error(tester, X, M)));

    empty_creation(L_mat, M);
    empty_creation(U_mat, M);

    double start_UNB_SC = omp_get_wtime();
    std::vector<double> X_UB_C = Parallel_UB_Cholesky(tester_Cholesky, L_mat, U_mat, B_UBCholesky, M);
    double end_UNB_SC = omp_get_wtime();
    Result.push_back(python_transferer("Parallel Unblocked Cholesky", (end_UNB_SC - start_UNB_SC), M, -1, -1, compute_infinite_backward_error(tester, X_UB_C, M)));

    empty_creation(L_mat, M);
    empty_creation(U_mat, M);

    double start_LU = omp_get_wtime();
    std::vector<double> X_LU = Serial_LU(tester_SLU, L_mat, U_mat, B_SLU, M);
    double end_LU = omp_get_wtime();
    Result.push_back(python_transferer("Serial LU", (end_LU - start_LU), M, -1, 1, compute_infinite_backward_error(tester, X_LU, M)));

    empty_creation(L_mat, M);
    empty_creation(U_mat, M);

    double start_UB_PLU = omp_get_wtime();
    std::vector<double> X_UB_PLU = Parallel_UB_LU(tester_LU, L_mat, U_mat, B_LU, M);
    double end_UB_PLU = omp_get_wtime();
    Result.push_back(python_transferer("Parallel Unblocked LU", (end_UB_PLU - start_UB_PLU), M, -1, -1, compute_infinite_backward_error(tester, X_UB_PLU, M)));

    double minimum_val_LU = DBL_MAX;
    int min_LU = 0;
    double minimum_val_Cholesky = DBL_MAX;
    int min_Cholesky = 0;
    std::vector<int> block_sizes = { 16, 32, 64, 128, 256 };
    for (int i = 0; i < 5; i++)
    {
        empty_creation(L_mat, M);
        empty_creation(U_mat, M);
        B_matrix(B_BLU, M);

        double start_B_LU = omp_get_wtime();
        std::vector<double> X_PBLU = Parallel_Blocked_LU(tester_BLU, L_mat, U_mat, B_BLU, M, block_sizes[i]);
        double end_B_LU = omp_get_wtime();
        if (minimum_val_LU > (end_B_LU - start_B_LU))
        {
            minimum_val_LU = (end_B_LU - start_B_LU);
            min_LU = i;
        }
        tester_BLU = tester;
        Result.push_back(python_transferer("Parallel Blocked LU", (end_B_LU - start_B_LU), M, block_sizes[i], -1, compute_infinite_backward_error(tester, X_PBLU, M)));

        empty_creation(L_mat, M);
        empty_creation(U_mat, M);
        B_matrix(B_BCholesky, M);

        double start_BCholesky = omp_get_wtime();
        std::vector<double> X_PBC = Parallel_Blocked_Cholesky(tester_BCholesky, L_mat, U_mat, block_sizes[i], B_BCholesky, M);
        double end_BCholesky = omp_get_wtime();
        if (minimum_val_Cholesky > (end_BCholesky - start_BCholesky))
        {
            minimum_val_Cholesky = (end_BCholesky - start_BCholesky);
            min_Cholesky = i;
        }
        tester_BCholesky = tester;

        Result.push_back(python_transferer("Parallel Blocked Cholesky", (end_BCholesky - start_BCholesky), M, block_sizes[i], -1, compute_infinite_backward_error(tester, X_PBC, M)));
    }
    /*Stage 2: Matrix Stage*/
    std::vector<int> M_arr;
    std::vector<int> N_arr;
    for (int i = 0; i < 16; i++)
    {
        std::random_device rd;
        std::default_random_engine engine(rd());
        std::uniform_int_distribution<int> dist(i * 256 + 1, (i + 1) * 256);
        int M = dist(engine);
        std::random_device rd_1;
        std::default_random_engine engine_1(rd_1());
        std::uniform_int_distribution<int> dist_1(1, M);
        int N = M + dist_1(engine_1);
        M_arr.push_back(M);
        N_arr.push_back(N);
    }
    double start_B_LU = 0.0;
    double end_B_LU = 0.0;
    double start_BCholesky = 0.0;
    double end_BCholesky = 0.0;
    double maximum_speedup_LU = DBL_MIN;
    int opt_MLU = 0;
    int opt_NLU = 0;

    double maximum_speedup_Cholesky = DBL_MIN;
    int opt_MC = 0;
    int opt_NC = 0;
    for (int i = 0; i < std::min(M_arr.size(), N_arr.size()); i++)
    {

        M = M_arr[i];
        N = N_arr[i];
        /**/
        /*Original*/
        std::vector<double> B(M);
        B_matrix(B, M);
        std::vector<double> tester(static_cast<size_t>(M) * N);
        define_random_finan_mat(tester, M, N);
        tester = covariance_matrix_calc_par(tester, M, N);
        /*Copies for Serial*/
        /*Serial Cholesky*/
        auto tester_SCholesky = tester;
        auto B_SCholesky = B;
        /*Serial LU*/
        auto B_SLU = B;
        auto tester_SLU = tester;
        /*Copies for the parallel Cholesky and parallel LU */
        /*Parallel Cholesky*/
            /*Unblocked*/
        auto tester_Cholesky = tester;
        auto B_UBCholesky = B;
        /*Blocked*/
        auto tester_BCholesky = tester;
        auto B_BCholesky = B;
        /*Parallel LU*/
            /*Unblocked*/
        auto tester_LU = tester;
        auto B_LU = B;
        /*Blocked*/
        auto tester_BLU = tester;
        auto B_BLU = B;
        /**/
        std::vector<double> L_mat((static_cast<size_t>(M) * M), 0.0);
        auto U_mat = L_mat;

        start_SC = omp_get_wtime();
        std::vector<double> X_PBC = Serial_Cholesky(tester_SCholesky, L_mat, U_mat, B_SCholesky, M);
        end_SC = omp_get_wtime();
        double T_serial_cholesky = end_SC - start_SC;
        Result_2.push_back(python_transferer("Serial Cholesky", (end_SC - start_SC), M, block_sizes[min_Cholesky], 1, compute_infinite_backward_error(tester, X_PBC, M)));

        empty_creation(L_mat, M);
        empty_creation(U_mat, M);

        start_UNB_SC = omp_get_wtime();
        std::vector<double> X_UBC = Parallel_UB_Cholesky(tester_Cholesky, L_mat, U_mat, B_UBCholesky, M);
        end_UNB_SC = omp_get_wtime();
        Result_2.push_back(python_transferer("Parallel Unblocked Cholesky", (end_UNB_SC - start_UNB_SC), M, block_sizes[min_Cholesky], omp_get_max_threads(), compute_infinite_backward_error(tester, X_UBC, M)));

        empty_creation(L_mat, M);
        empty_creation(U_mat, M);

        start_LU = omp_get_wtime();
        std::vector<double> X_SLU = Serial_LU(tester_SLU, L_mat, U_mat, B_SLU, M);
        end_LU = omp_get_wtime();
        double T_serial_LU = end_LU - start_LU;
        Result_2.push_back(python_transferer("Serial LU", (end_LU - start_LU), M, block_sizes[min_LU], 1, compute_infinite_backward_error(tester, X_SLU, M)));


        empty_creation(L_mat, M);
        empty_creation(U_mat, M);

        start_UB_PLU = omp_get_wtime();
        std::vector<double> X_PUBLU = Parallel_UB_LU(tester_LU, L_mat, U_mat, B_LU, M);
        end_UB_PLU = omp_get_wtime();
        Result_2.push_back(python_transferer("Parallel Unblocked LU", (end_UB_PLU - start_UB_PLU), M, block_sizes[min_LU], omp_get_max_threads(), compute_infinite_backward_error(tester, X_PUBLU, M)));

        empty_creation(L_mat, M);
        empty_creation(U_mat, M);
        B_matrix(B_BLU, M);

        start_B_LU = omp_get_wtime();
        std::vector<double> X_PBLU = Parallel_Blocked_LU(tester_BLU, L_mat, U_mat, B_BLU, M, block_sizes[min_LU]);
        end_B_LU = omp_get_wtime();
        double T_parallel_LU = end_B_LU - start_B_LU;
        double speedup_LU = T_serial_LU / T_parallel_LU;
        if (maximum_speedup_LU < speedup_LU)
        {
            maximum_speedup_LU = speedup_LU;
            opt_MLU = M;
            opt_NLU = N;
        }
        tester_BLU = tester;
        Result_2.push_back(python_transferer("Parallel Blocked LU", (end_B_LU - start_B_LU), M, block_sizes[min_LU], omp_get_max_threads(), compute_infinite_backward_error(tester, X_PBLU, M)));

        empty_creation(L_mat, M);
        empty_creation(U_mat, M);
        B_matrix(B_BCholesky, M);

        start_BCholesky = omp_get_wtime();
        std::vector<double> X_PBCholesky = Parallel_Blocked_Cholesky(tester_BCholesky, L_mat, U_mat, block_sizes[min_Cholesky], B_BCholesky, M);
        end_BCholesky = omp_get_wtime();
        double T_parallel_Cholesky = end_BCholesky - start_BCholesky;
        double speedup_Cholesky = T_serial_cholesky / T_parallel_Cholesky;
        if (maximum_speedup_Cholesky < speedup_Cholesky)
        {
            maximum_speedup_Cholesky = speedup_Cholesky;
            opt_MC = M;
            opt_NC = N;
        }
        Result_2.push_back(python_transferer("Parallel Blocked Cholesky", (end_BCholesky - start_BCholesky), M, block_sizes[min_Cholesky], omp_get_max_threads(), compute_infinite_backward_error(tester, X_PBCholesky, M)));
    }
    /*Stage 3 Threads*/
    std::vector<int> threads_no = { 1, 2, 4, 6, 8, 12, 16 };

    /*LU*/
    maximum_speedup_Cholesky = DBL_MIN;
    maximum_speedup_LU = DBL_MIN;
    double one_thread_speedup_LU = 0.0;
    double one_thread_speedup_Cholesky = 0.0;
    int opt_thread_num_LU = 0;
    {
        int M = opt_MLU;
        int N = opt_NLU;
        /*Original*/
        std::vector<double> B(M);
        B_matrix(B, M);
        std::vector<double> tester(static_cast<size_t>(M) * N);
        define_random_finan_mat(tester, M, N);
        tester = covariance_matrix_calc_par(tester, M, N);
        /*Copies for Serial*/
        /*Serial LU*/
        auto B_SLU = B;
        auto tester_SLU = tester;
        std::vector<double> L_mat((static_cast<size_t>(M) * M), 0.0);
        auto U_mat = L_mat;

        start_LU = omp_get_wtime();
        std::vector<double> X_S = Serial_LU(tester_SLU, L_mat, U_mat, B_SLU, M);
        end_LU = omp_get_wtime();
        double T_serial_LU = end_LU - start_LU;
        Result_3.push_back(python_transferer("Serial LU", (end_LU - start_LU), M, block_sizes[min_LU], 1, compute_infinite_backward_error(tester, X_S, M)));

        empty_creation(L_mat, M);
        empty_creation(U_mat, M);


        omp_set_dynamic(0);
        for (int i = 0; i < 7; i++)
        {
            omp_set_num_threads(threads_no[i]);
            /**/

            /*Copies for the parallel LU */
            /*Parallel LU*/
                /*Unblocked*/
            auto tester_LU = tester;
            auto B_LU = B;
            /*Blocked*/
            auto tester_BLU = tester;
            auto B_BLU = B;
            empty_creation(L_mat, M);
            empty_creation(U_mat, M);
            /**/
            start_UB_PLU = omp_get_wtime();
            std::vector<double> X_UBPLU = Parallel_UB_LU(tester_LU, L_mat, U_mat, B_LU, M);
            end_UB_PLU = omp_get_wtime();
            Result_3.push_back(python_transferer("Parallel Unblocked LU", (end_UB_PLU - start_UB_PLU), M, block_sizes[min_LU], threads_no[i], compute_infinite_backward_error(tester, X_UBPLU, M)));

            empty_creation(L_mat, M);
            empty_creation(U_mat, M);
            B_matrix(B_BLU, M);

            start_B_LU = omp_get_wtime();
            std::vector<double> X_BLU = Parallel_Blocked_LU(tester_BLU, L_mat, U_mat, B_BLU, M, block_sizes[min_LU]);
            end_B_LU = omp_get_wtime();
            double T_parallel_LU = end_B_LU - start_B_LU;
            double speedup_LU = 0.0;
            if (i == 0)
            {
                speedup_LU = 1.0;
            }
            else
            {
                speedup_LU = one_thread_speedup_LU / T_parallel_LU;
            }
            if (maximum_speedup_LU < speedup_LU)
            {
                maximum_speedup_LU = speedup_LU;
                opt_thread_num_LU = threads_no[i];
            }
            if (i == 0)
            {
                one_thread_speedup_LU = T_parallel_LU;
            }
            tester_BLU = tester;
            Result_3.push_back(python_transferer("Parallel Blocked LU", (end_B_LU - start_B_LU), M, block_sizes[min_LU], threads_no[i], compute_infinite_backward_error(tester, X_BLU, M)));
        }
    }
    /*Cholesky*/
    maximum_speedup_Cholesky = DBL_MIN;
    maximum_speedup_LU = DBL_MIN;
    int opt_thread_num_Cholesky = 0;
    {
        int M = opt_MC;
        int N = opt_NC;
        /*Original*/
        std::vector<double> B(M);
        B_matrix(B, M);
        std::vector<double> tester(static_cast<size_t>(M) * N);
        define_random_finan_mat(tester, M, N);
        tester = covariance_matrix_calc_par(tester, M, N);
        /*Copies for Serial*/
        /*Serial Cholesky*/
        auto tester_SCholesky = tester;
        auto B_SCholesky = B;
        std::vector<double> L_mat((static_cast<size_t>(M) * M), 0.0);
        auto U_mat = L_mat;

        start_SC = omp_get_wtime();
        std::vector<double> X_SC = Serial_Cholesky(tester_SCholesky, L_mat, U_mat, B_SCholesky, M);
        end_SC = omp_get_wtime();
        double T_serial_cholesky = end_SC - start_SC;
        Result_3.push_back(python_transferer("Serial Cholesky", (end_SC - start_SC), M, block_sizes[min_Cholesky], 1, compute_infinite_backward_error(tester, X_SC, M)));

        empty_creation(L_mat, M);
        empty_creation(U_mat, M);



        omp_set_dynamic(0);
        for (int i = 0; i < 7; i++)
        {
            omp_set_num_threads(threads_no[i]);
            /**/
            empty_creation(L_mat, M);
            empty_creation(U_mat, M);
            /*Copies for the parallel Cholesky and parallel LU */
            /*Parallel Cholesky*/
                /*Unblocked*/
            auto tester_Cholesky = tester;
            auto B_UBCholesky = B;
            /*Blocked*/
            auto tester_BCholesky = tester;
            auto B_BCholesky = B;

            /**/

            start_UNB_SC = omp_get_wtime();
            std::vector<double> X_UBC = Parallel_UB_Cholesky(tester_Cholesky, L_mat, U_mat, B_UBCholesky, M);
            end_UNB_SC = omp_get_wtime();
            Result_3.push_back(python_transferer("Parallel Unblocked Cholesky", (end_UNB_SC - start_UNB_SC), M, block_sizes[min_Cholesky], threads_no[i], compute_infinite_backward_error(tester, X_UBC, M)));

            empty_creation(L_mat, M);
            empty_creation(U_mat, M);
            B_matrix(B_BCholesky, M);

            start_BCholesky = omp_get_wtime();
            std::vector<double> X_BC = Parallel_Blocked_Cholesky(tester_BCholesky, L_mat, U_mat, block_sizes[min_Cholesky], B_BCholesky, M);
            end_BCholesky = omp_get_wtime();
            double T_parallel_Cholesky = end_BCholesky - start_BCholesky;
            double speedup_Cholesky = 0.0;
            if (i == 0)
            {
                speedup_Cholesky = 1.0;
            }
            else
            {
                speedup_Cholesky = one_thread_speedup_Cholesky / T_parallel_Cholesky;
            }
            if (maximum_speedup_Cholesky < speedup_Cholesky)
            {
                maximum_speedup_Cholesky = speedup_Cholesky;
                opt_thread_num_Cholesky = threads_no[i];
            }
            if (i == 0)
            {
                one_thread_speedup_Cholesky = T_parallel_Cholesky;
            }
            Result_3.push_back(python_transferer("Parallel Blocked Cholesky", (end_BCholesky - start_BCholesky), M, block_sizes[min_Cholesky], threads_no[i], compute_infinite_backward_error(tester, X_BC, M)));
        }
    }
    /*Stage 4:- Ideal LAPACK Comparison*/
    omp_set_dynamic(0);

    std::vector<double> deviations = { -15, -7.5, 0, +7.5, +15 };
    std::random_device r_lp;
    std::default_random_engine engine_r_lp(r_lp());
    std::uniform_int_distribution r_lp_dist(1, 99);
    M = opt_MLU;
    N = opt_NLU;
    int MC = opt_MC;
    int NC = opt_NC;
    for (int i = 0; i < deviations.size(); i++)
    {

        /*LU*/
        double deviated_M = (M + ((M * deviations[i]) / 100.0));
        int deviated_M_new = (int)deviated_M;

        double deviated_N = N + ((M * r_lp_dist(engine_r_lp) / 100.0));
        int deviated_N_new = (int)deviated_N;
        deviated_N_new = std::max((deviated_M_new + 1), deviated_N_new);
        /*Cholesky*/
        double deviated_MC = (MC + ((MC * deviations[i]) / 100.0));
        int deviated_M_newC = (int)deviated_MC;

        double deviated_NC = NC + ((MC * r_lp_dist(engine_r_lp) / 100.0));
        int deviated_N_newC = (int)deviated_NC;
        deviated_N_newC = std::max((deviated_M_newC + 1), deviated_N_newC);


        std::vector<double> tester_stage4(static_cast<size_t>(deviated_M_new) * deviated_N_new);
        std::vector<double> B_stage4(deviated_M_new);
        define_random_finan_mat(tester_stage4, deviated_M_new, deviated_N_new);
        std::vector<double> tester_stage_4_complete;
        tester_stage_4_complete = covariance_matrix_calc_par(tester_stage4, deviated_M_new, deviated_N_new);
        B_matrix(B_stage4, deviated_M_new);
        auto LAPACK_tester = tester_stage_4_complete;
        auto LAPACK_B = B_stage4;
        auto tester_BLU_stage_4 = tester_stage_4_complete;
        auto B_BLU_stage_4 = B_stage4;

        omp_set_num_threads(opt_thread_num_LU);
        /*1(a). LU Decomposition matrix definitions (L, U, covar_matrix, B)*/
        std::vector<double> L_mat_stage_4((static_cast<size_t>(deviated_M_new) * deviated_M_new), 0.0);
        int block_size = block_sizes[min_LU];
        auto U_mat_stage_4 = L_mat_stage_4;
        double start_time_stage_4 = omp_get_wtime();
        std::vector<double> answer = Parallel_Blocked_LU(tester_BLU_stage_4, L_mat_stage_4, U_mat_stage_4, B_BLU_stage_4, deviated_M_new, block_size);
        double end_time_stage_4 = omp_get_wtime();
        Result_4.push_back(python_transferer("Parallel Blocked LU", (end_time_stage_4 - start_time_stage_4), deviated_M_new, block_size, opt_thread_num_LU, compute_infinite_backward_error(tester_stage_4_complete, answer, deviated_M_new)));
        
        openblas_set_num_threads(opt_thread_num_LU);
        /*1(b). LAPACK matrix definitions (B and Tester)*/
        std::vector<lapack_int> ipiv(deviated_M_new);
        double LAPACK_start_time = omp_get_wtime();
        lapack_int info_lu = LAPACKE_dgesv(LAPACK_ROW_MAJOR, deviated_M_new, 1, LAPACK_tester.data(), deviated_M_new, ipiv.data(), LAPACK_B.data(), 1);
        double LAPACK_end_time = omp_get_wtime();
        if (info_lu != 0)
        {
            throw std::runtime_error("Error: the return value is = " + std::to_string(info_lu) + " for the LAPACKE_dgesv()\n");
        }
        Result_4.push_back(python_transferer("LAPACK LU Method", (LAPACK_end_time - LAPACK_start_time), deviated_M_new,-1 ,opt_thread_num_LU , compute_infinite_backward_error(tester_stage_4_complete, LAPACK_B, deviated_M_new)));

        std::vector<double> LAPACK_testerC(static_cast<size_t>(deviated_M_newC) * deviated_N_newC);
        define_random_finan_mat(LAPACK_testerC, deviated_M_newC, deviated_N_newC);
        LAPACK_testerC = covariance_matrix_calc_par(LAPACK_testerC, deviated_M_newC, deviated_N_newC);
        std::vector<double> LAPACK_BC(deviated_M_newC);
        B_matrix(LAPACK_BC, deviated_M_newC);
        auto tester_BCholesky_stage_4 = LAPACK_testerC;
        auto B_BCholesky_stage_4 = LAPACK_BC;
        omp_cooldown_period();

        omp_set_num_threads(opt_thread_num_Cholesky);
        /*2(a). Cholesky Decomposition matrix definitions (L, U, covar_matrix, B)*/
        auto LAPACK_copy = LAPACK_testerC;
        std::vector<double> L_mat_stage_4C((static_cast<size_t>(deviated_M_newC) * deviated_M_newC), 0.0);
        int block_sizeC = block_sizes[min_Cholesky];
        auto U_mat_stage_4C = L_mat_stage_4C;
        double start_time_stage_4C = omp_get_wtime();
        std::vector<double> answerc = Parallel_Blocked_Cholesky(tester_BCholesky_stage_4, L_mat_stage_4C, U_mat_stage_4C, block_sizeC, B_BCholesky_stage_4, deviated_M_newC);
        double end_time_stage_4C = omp_get_wtime();
        Result_4.push_back(python_transferer("Parallel Blocked Cholesky", (end_time_stage_4C - start_time_stage_4C), deviated_M_newC, block_sizeC,opt_thread_num_Cholesky , compute_infinite_backward_error(LAPACK_copy, answerc, deviated_M_newC)));

        /*2(b). LAPACK matrix definitions (B and Tester)*/
        openblas_set_num_threads(opt_thread_num_Cholesky);
        double LAPACK_start_timeC = omp_get_wtime();
        lapack_int info_C = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'L', deviated_M_newC, 1, LAPACK_testerC.data(), deviated_M_newC, LAPACK_BC.data(), 1);
        double LAPACK_end_timeC = omp_get_wtime();
        if (info_C != 0)
        {
            throw std::runtime_error("Error: the return value is = " + std::to_string(info_C) +  " for the LAPACKE_dposv()\n");
        }
        Result_4.push_back(python_transferer("LAPACK Cholesky Method", (LAPACK_end_timeC - LAPACK_start_timeC), deviated_M_newC, -1,opt_thread_num_Cholesky, compute_infinite_backward_error(LAPACK_copy, LAPACK_BC, deviated_M_newC)));
        omp_cooldown_period();
    }
    return { Result, Result_2, Result_3, Result_4 };
}