FROM gcc:13-bookworm

WORKDIR /app
COPY . .

RUN g++ -O3 -fopenmp src/main.cpp src/kd_tree.cpp -o knn_classifier

RUN useradd -m appuser
USER appuser

CMD ["./knn_classifier"]