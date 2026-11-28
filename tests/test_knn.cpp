#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include "kd_tree.h"

void testSquareDistance() {
    std::vector a = {1.0, 2.0, 3.0};
    std::vector b = {4.0, 6.0, 3.0};
    assert(std::abs(squareDistance(a, b) - 25.0) < 1e-6);
    std::cout << "SquareDistance test passed." << std::endl;
}

void testKdTreeMatchesBruteForce() {
    std::vector<Point> points = {
        {{2.0, 3.0}, 0},
        {{5.0, 4.0}, 1},
        {{9.0, 6.0}, 1},
        {{4.0, 7.0}, 0},
        {{8.0, 1.0}, 1},
        {{7.0, 2.0}, 0}
    };

    std::vector<Point> pointsCopy = points;
    KDNode* root = buildTree(pointsCopy);
    std::vector query = {6.0, 3.0};

    std::vector<Point> kdNeighbors = getNeighbors(root, query, 3);
    std::vector<Point> bruteForce = bruteForceNeighbors(points, query, 3);

    assert(kdNeighbors.size() == 3);
    assert(predictLabel(kdNeighbors) == predictLabel(bruteForce));

    for (std::size_t i = 0; i < 3; i++)
        assert(std::abs(squareDistance(kdNeighbors[i].features, query) - squareDistance(bruteForce[i].features, query)) < 1e-6);

    deleteTree(root);
    std::cout << "KdTreeMatchesBruteForce test passed." << std::endl;
}

void testPredictLabel() {
    std::vector<Point> neighbors = {
        {{1.0, 1.0}, 1},
        {{2.0, 2.0}, 0},
        {{3.0, 3.0}, 1}
    };

    assert(predictLabel(neighbors) == 1);
    std::cout << "PredictLabel test passed." << std::endl;
}

int main() {
    testSquareDistance();
    testKdTreeMatchesBruteForce();
    testPredictLabel();
    std::cout << "All tests passed." << std::endl;
    return 0;
}