#include <iostream>
#include <chrono>
#include <cstdlib>
#include <omp.h>
#include "kd_tree.h"

/**
 * @file main.cpp
 * 
 * @brief Main program file containing timing and benchmark logic for K-D Tree and K-Nearest Neighbors
 */

/**
 * @brief Generate random dataset
 *
 * Creates random n-dimensional points with binary class labels
 *
 * @param n Number of points
 * @param dims Number of dimensions
 * @param seed Random seed
 * 
 * @return Vector of generated points
 */
std::vector<Point> generateData(int n, int dims, unsigned int seed = 11) {
    std::srand(seed);
    std::vector<Point> data(n);

    for (int i = 0; i < n; i++) {
        data[i].features.resize(dims);

        for (int j = 0; j < dims; j++)
            data[i].features[j] = std::rand() % 100;

        data[i].label = i % 2;
    }

    return data;
}

/**
 * @brief Measure execution time
 *
 * Measures K-D Tree build and search time and compares the search against Brute-Force
 *
 * @param numPoints Number of points in the dataset
 * @param dims Number of dimensions
 * @param K Number of neighbors
 * @param numQueries Number of search queries
 * @param printNewline Whether to print an empty line after the output
 * @param runs Number of benchmark runs
 */
void measureTime(int numPoints, int dims, std::size_t K, int numQueries, bool printNewline = true, int runs = 5) {
    std::vector<Point> data = generateData(numPoints, dims, 11);
    std::vector<Point> queries = generateData(numQueries, dims, 42);

    double totalBuildMs = 0.0;
    double totalKdTreeSearchMs = 0.0;
    double totalBruteForceSearchMs = 0.0;

    for (int run = 0; run < runs; run++) {
        // Copy data because buildTree mutates order
        std::vector<Point> dataCopy = data;

        auto startBuild = std::chrono::high_resolution_clock::now();
        KDNode* root = buildTree(dataCopy);
        auto endBuild = std::chrono::high_resolution_clock::now();
        totalBuildMs += std::chrono::duration<double, std::milli>(endBuild - startBuild).count();

        auto startKdSearch = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < numQueries; i++)
            getNeighbors(root, queries[i].features, K);

        auto endKdSearch = std::chrono::high_resolution_clock::now();
        totalKdTreeSearchMs += std::chrono::duration<double, std::milli>(endKdSearch - startKdSearch).count();

        auto startBruteForceSearch = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < numQueries; i++)
            bruteForceNeighbors(data, queries[i].features, K);

        auto endBruteForceSearch = std::chrono::high_resolution_clock::now();
        totalBruteForceSearchMs += std::chrono::duration<double, std::milli>(endBruteForceSearch - startBruteForceSearch).count();

        deleteTree(root);
    }

    double avgBuildMs = totalBuildMs / runs;
    double avgKdSearchMs = totalKdTreeSearchMs / runs;
    double avgBruteForceSearchMs = totalBruteForceSearchMs / runs;

    std::cout << "Dataset: " << numPoints << " points, " << dims << "D, K = " << K << ", Queries = " << numQueries << "\n";
    std::cout << "K-D Tree build time: " << avgBuildMs << " ms\n";
    std::cout << "K-D Tree search time: " << avgKdSearchMs << " ms\n";
    std::cout << "Brute-Force search time: " << avgBruteForceSearchMs << " ms\n";
    std::cout << "Search speedup: " << (avgBruteForceSearchMs / avgKdSearchMs) << "x\n";

    if (printNewline)
        std::cout << "\n";
}

int main() {
    omp_set_max_active_levels(3);
    int dims = 5;
    std::size_t K = 5;
    int numQueries = 1000;

    measureTime(20000, dims, K, numQueries);
    measureTime(100000, dims, K, numQueries);
    measureTime(500000, dims, K, numQueries, false);

    return 0;
}