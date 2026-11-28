#pragma once
#include <cstddef>
#include <vector>
#include <queue>
#include <utility>

/**
 * @file kd_tree.h
 *
 * @brief Header file containing structures and function prototypes for K-D Tree and K-Nearest Neighbors
 */

/**
 * @brief Single n-dimensional data point
 *
 * Stores feature coordinates and a binary class label
 */
struct Point {
    std::vector<double> features;
    int label;
};

/**
 * @brief K-D Tree node
 *
 * Holds one point and pointers to the left and right subtrees
 */
struct KDNode {
    Point point;
    KDNode* left;
    KDNode* right;
};

/**
 * @brief Squared Euclidean distance
 *
 * Computes the squared distance between two feature vectors without taking the square root
 *
 * @param a First feature vector
 * @param b Second feature vector
 *
 * @return Squared Euclidean distance
 */
double squareDistance(const std::vector<double>& a, const std::vector<double>& b);

/**
 * @brief Balanced K-D Tree builder
 *
 * Splits the points at the median and switches the axis on each level.
 * The upper levels are built in parallel using OpenMP
 *
 * @param points Points to build the tree from (sorted in-place)
 * @param depth Current recursion depth
 *
 * @return Root of the constructed subtree
 */
KDNode* buildTree(std::vector<Point>& points, int depth = 0);

/**
 * @brief Recursive K-D Tree nearest neighbor search
 *
 * Visits the closer side first and skips the other side if it cannot hold a closer point
 *
 * @param node Current tree node
 * @param query Query point coordinates
 * @param pq Max-heap with the K closest candidates as (distance, node) pairs
 * @param K Number of nearest neighbors to find
 * @param depth Current recursion depth
 */
void searchTree(KDNode* node, const std::vector<double>& query, std::priority_queue<std::pair<double, KDNode*>>& pq, std::size_t K, int depth = 0);

/**
 * @brief K-Nearest Neighbors search using K-D Tree
 *
 * Searches the tree and collects the K closest points from the priority queue
 *
 * @param root Root of the K-D Tree
 * @param query Query point coordinates
 * @param K Number of neighbors to retrieve
 *
 * @return Vector containing the K nearest points, the farthest one first
 */
std::vector<Point> getNeighbors(KDNode* root, const std::vector<double>& query, std::size_t K);

/**
 * @brief K-Nearest Neighbors Brute-Force search
 *
 * Checks every point and keeps the K closest ones, used as a baseline for comparison
 *
 * @param points Full dataset of points
 * @param query Query point coordinates
 * @param K Number of neighbors to retrieve
 *
 * @return Vector containing the K nearest points, the farthest one first
 */
std::vector<Point> bruteForceNeighbors(const std::vector<Point>& points, const std::vector<double>& query, std::size_t K);

/**
 * @brief Majority vote label classifier
 *
 * Counts the labels of the neighbors and returns the more common one, a tie returns 0
 *
 * @param neighbors Vector of K nearest neighbors
 *
 * @return Predicted class label (0 or 1)
 */
int predictLabel(const std::vector<Point>& neighbors);

/**
 * @brief Recursive tree destructor
 *
 * Frees all nodes of the tree
 *
 * @param node Root of the tree to delete
 */
void deleteTree(KDNode* node);