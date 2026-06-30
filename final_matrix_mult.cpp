#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <thread>
#include <functional>
#include <omp.h>
#include <fstream>
using namespace std;

//this funtion makes it so that each thread handles a range of block rows
void worker_blocked(int startBlock, int endBlock, int n, int blockSize,
                    vector<vector<int>>& A,
                    vector<vector<int>>& B,
                    vector<vector<int>>& C) {

    for (int ii = startBlock; ii < endBlock; ii += blockSize)
        for (int kk = 0; kk < n; kk += blockSize)
            for (int jj = 0; jj < n; jj += blockSize) {

                int i_end = min(ii + blockSize, n);
                int k_end = min(kk + blockSize, n);
                int j_end = min(jj + blockSize, n);

                for (int i = ii; i < i_end; i++)
                    for (int k = kk; k < k_end; k++)
                        for (int j = jj; j < j_end; j++)
                            C[i][j] += A[i][k] * B[k][j];
            }
}

void multiply_naive(int n, vector<vector<int>>& A, vector<vector<int>>& B, vector<vector<int>>& C) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++)
                C[i][j] += A[i][k] * B[k][j];
}

void multiply_cache(int n, vector<vector<int>>& A, vector<vector<int>>& B, vector<vector<int>>& C) {
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

void multiply_blocked(int n, int blockSize,
                      vector<vector<int>>& A,
                      vector<vector<int>>& B,
                      vector<vector<int>>& C) {

    for (size_t ii = 0; ii < n; ii += blockSize)
        for (size_t kk = 0; kk < n; kk += blockSize)
            for (size_t jj = 0; jj < n; jj += blockSize)
                for (size_t i = ii; i < min(ii + blockSize, (size_t)n); i++)
                    for (size_t k = kk; k < min(kk + blockSize, (size_t)n); k++)
                        for (size_t j = jj; j < min(jj + blockSize, (size_t)n); j++)
                        C[i][j] += A[i][k] * B[k][j];
}

void multiply_blocked_parallel(int n, int blockSize, int numThreads,
                               vector<vector<int>>& A,
                               vector<vector<int>>& B,
                               vector<vector<int>>& C) {

    vector<thread> threads;

    int totalBlocks = n;
    int blocksPerThread = totalBlocks / numThreads;

    int start = 0;

    for (int t = 0; t < numThreads; t++) {
        int end = (t == numThreads - 1) ? totalBlocks : start + blocksPerThread;

        threads.push_back(thread(worker_blocked,
                                 start, end, n, blockSize,
                                 ref(A), ref(B), ref(C)));

        start = end;
    }

    for (auto& th : threads) {
        th.join();
    }
}



//this function uses a block mechanism to bring a certain # of data up at a time
//modified to include OMP parallelization
void multiply_blocked_omp(int n, int blockSize,
                          vector<vector<int>>& A,
                          vector<vector<int>>& B,
                          vector<vector<int>>& C) {

    #pragma omp parallel for
    for (int ii = 0; ii < n; ii += blockSize)
        for (int kk = 0; kk < n; kk += blockSize)
            for (int jj = 0; jj < n; jj += blockSize) {

                int i_end = min(ii + blockSize, n);
                int k_end = min(kk + blockSize, n);
                int j_end = min(jj + blockSize, n);

                for (int i = ii; i < i_end; i++)
                    for (int k = kk; k < k_end; k++)
                        for (int j = jj; j < j_end; j++)
                            C[i][j] += A[i][k] * B[k][j];
            }
}

//this function resets the matrix in between runs
void resetMatrix(vector<vector<int>>& C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C[i][j] = 0;
}

double time_function(function<void()> func) {
    auto start = chrono::high_resolution_clock::now();

    func();

    auto end = chrono::high_resolution_clock::now();

    return chrono::duration<double>(end - start).count();
}


int main() {
    ofstream file("results.csv");
    file << "Methods, Threads, Time, Speedup\n";
    int n = 2048;
    int blockSize = 64;
    int numThreads = 8;

    vector<vector<int>> A(n, vector<int>(n));
    vector<vector<int>> Bmat(n, vector<int>(n));
    vector<vector<int>> C(n, vector<int>(n, 0));

    srand(time(0));

    // Fill matrices
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            A[i][j] = rand() % 10;
            Bmat[i][j] = rand() % 10;
        }

    cout << "Method                 | Time (s)\n";
    cout << "----------------------------------\n";

    // 🔹 Naive
    resetMatrix(C, n);
    double t_naive = time_function([&]() {
        multiply_naive(n, A, Bmat, C);
    });
    cout << "Naive                  | " << t_naive << "\n";
    file << "Naive,1," << t_naive << ",1.0\n";

    double baseline = t_naive;

    // 🔹 Cache optimized
    resetMatrix(C, n);
    double t_cache = time_function([&]() {
        multiply_cache(n, A, Bmat, C);
    });
    cout << "Cache optimized        | " << t_cache << "\n";
    file << "Cache Optimized,1," << t_cache << "," << baseline / t_cache << "\n";

    // 🔹 Blocked
    resetMatrix(C, n);
    double t_blocked = time_function([&]() {
        multiply_blocked(n, blockSize, A, Bmat, C);
    });
    cout << "Blocked                | " << t_blocked << "\n";
    file << "Blocked,1," << t_blocked << "," << baseline / t_blocked << "\n";

    // 🔹 std::thread
    resetMatrix(C, n);
    double t_thread = time_function([&]() {
        multiply_blocked_parallel(n, blockSize, numThreads, A, Bmat, C);
    });
    cout << "std::thread (" << numThreads << ") | " << t_thread << "\n";
    file << "std::thread," << numThreads << "," << t_thread
     << "," << baseline / t_thread << "\n";
    
    // 🔹 OpenMP
    resetMatrix(C, n);
    omp_set_num_threads(numThreads);

    double t_omp = time_function([&]() {
        multiply_blocked_omp(n, blockSize, A, Bmat, C);
    });
    cout << "OpenMP (" << numThreads << ")      | " << t_omp << "\n";
    file << "OpenMP," << numThreads << "," << t_omp
     << "," << baseline / t_omp << "\n";

    cout << "Method                 | Time (s) | Speedup\n";
    cout << "-------------------------------------------\n";
    cout << "Naive                  | " << t_naive
     << " | 1.0x\n";
    cout << "Cache optimized        | " << t_cache
     << " | " << baseline / t_cache << "x\n";
    cout << "Blocked                | " << t_blocked
     << " | " << baseline / t_blocked << "x\n";
    cout << "std::thread (" << numThreads << ") | " << t_thread
     << " | " << baseline / t_thread << "x\n";
    cout << "OpenMP (" << numThreads << ")      | " << t_omp
     << " | " << baseline / t_omp << "x\n";
    file.close();
    return 0;
}