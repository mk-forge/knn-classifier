#include <algorithm>
#include "kd_tree.h"

double squareDistance(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;

    for (std::size_t i = 0; i < a.size(); i++) {
        double difference = a[i] - b[i];
        sum += difference * difference;
    }

    return sum;
}

KDNode* buildTree(std::vector<Point>& points, int depth) {
    if (points.empty()) return nullptr;

    int axis = depth % points[0].features.size();
    std::sort(points.begin(), points.end(), [axis](const Point& a, const Point& b) {
        return a.features[axis] < b.features[axis];
    });

    std::size_t mid = points.size() / 2;
    auto* node = new KDNode{points[mid], nullptr, nullptr};

    std::vector<Point> left(points.begin(), points.begin() + mid);
    std::vector<Point> right(points.begin() + mid + 1, points.end());

    // Higher depths add overhead
    if (depth < 3) {
        #pragma omp parallel sections
        {
            #pragma omp section
            node->left = buildTree(left, depth + 1);

            #pragma omp section
            node->right = buildTree(right, depth + 1);
        }
    } else {
        node->left = buildTree(left, depth + 1);
        node->right = buildTree(right, depth + 1);
    }

    return node;
}

void searchTree(KDNode* node, const std::vector<double>& query, std::priority_queue<std::pair<double, KDNode*>>& pq, std::size_t K, int depth) {
    if (!node) return;

    int axis = depth % query.size();
    double distance = squareDistance(node->point.features, query);

    if (pq.size() < K || distance < pq.top().first) {
        if (pq.size() == K)
            pq.pop();

        pq.emplace(distance, node);
    }

    double difference = query[axis] - node->point.features[axis];

    if (difference < 0) {
        searchTree(node->left, query, pq, K, depth + 1);

        if (pq.size() < K || (difference * difference) < pq.top().first)
            searchTree(node->right, query, pq, K, depth + 1);
    } else {
        searchTree(node->right, query, pq, K, depth + 1);

        if (pq.size() < K || (difference * difference) < pq.top().first)
            searchTree(node->left, query, pq, K, depth + 1);
    }
}

std::vector<Point> getNeighbors(KDNode* root, const std::vector<double>& query, std::size_t K) {
    std::priority_queue<std::pair<double, KDNode*>> pq;
    searchTree(root, query, pq, K, 0);
    std::vector<Point> result;

    while (!pq.empty()) {
        result.push_back(pq.top().second->point);
        pq.pop();
    }

    return result;
}

std::vector<Point> bruteForceNeighbors(const std::vector<Point>& points, const std::vector<double>& query, std::size_t K) {
    std::priority_queue<std::pair<double, std::size_t>> pq;

    for (std::size_t i = 0; i < points.size(); i++) {
        double distance = squareDistance(points[i].features, query);

        if (pq.size() < K || distance < pq.top().first) {
            if (pq.size() == K)
                pq.pop();

            pq.emplace(distance, i);
        }
    }

    std::vector<Point> result;
    while (!pq.empty()) {
        result.push_back(points[pq.top().second]);
        pq.pop();
    }

    return result;
}

int predictLabel(const std::vector<Point>& neighbors) {
    int class0Votes = 0;
    int class1Votes = 0;

    for (const Point& neighbor : neighbors) {
        if (neighbor.label == 0)
            class0Votes++;
        else
            class1Votes++;
    }

    return (class1Votes > class0Votes) ? 1 : 0;
}

void deleteTree(KDNode* node) {
    if (!node) return;
    deleteTree(node->left);
    deleteTree(node->right);
    delete node;
}