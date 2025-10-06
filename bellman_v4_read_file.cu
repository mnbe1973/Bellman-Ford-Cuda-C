#include <stdio.h>
#include <limits.h>
#include <cuda_runtime.h>
//next line, how to compile in command prompt
//nvcc bellman_v4_read_file.cu -o bellman_v4_read20240225

#define V 9716 // Number of vertices in graph 
#define E 26999 // Number of edges in graph
#define N 10 // Number of source and target nodes

// Device function to perform relaxation
//Bellman Ford - Parallell
__global__ void relax(int *u, int *v, int *w, int *dist, int *pred) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i < E){
        for(int j = 0; j < N; ++j) {
            int src = u[i], dest = v[i], weight = w[i];
            if(dist[j*V + src] != INT_MAX && dist[j*V + src] + weight < dist[j*V + dest]){
                dist[j*V + dest] = dist[j*V + src] + weight;
                pred[j*V + dest] = src;
            }
        }
    }
}
void read_array_from_file(const char* filename, int* array, int size) {
    FILE* file = fopen(filename, "r");
    if (file == NULL) {
        printf("Cannot open %s\n", filename);
        exit(1);
    }

    for (int i = 0; i < size; i++) {
        fscanf(file, "%d", &array[i]);
    }

    fclose(file);
}
int main() {
    int size = 26999;  // Update this to your actual array size

    int* h_u = (int*)malloc(size * sizeof(int));
    int* h_v = (int*)malloc(size * sizeof(int));
    int* h_w = (int*)malloc(size * sizeof(int));

    read_array_from_file("u.txt", h_u, size);
    read_array_from_file("v.txt", h_v, size);
    read_array_from_file("w.txt", h_w, size);

    //shorter examples of the txt file content
			
    //int h_u[E] = {0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 5, 7};
    //int h_v[E] = {1, 2, 3, 4, 5, 6, 7, 0, 7, 5, 4, 4, 6};
    //int h_w[E] = {4, 8, 7, 9, 10, 2, 1, 8, 11, 4, 14, 10, 6};

    //int h_u[E] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7, 7};
    //int h_v[E] = {1, 7, 0, 2, 7, 0, 1, 3, 5, 2, 4, 5, 3, 5, 2, 3, 4, 5, 7, 0, 6};
    //int h_w[E] = {4, 8, 4, 8, 11, 8, 8, 7, 4, 7, 9, 14, 9, 10, 4, 14, 10, 2, 1, 8, 1};


    int h_src[N] = { 0,2,7,10,4,5,7,8,9,10}; //start node 
    int h_target[N] = { 7, 4, 5,34,456,1234,678,54,67,458}; //end node, 0->7,2->4,...10->34...10->458
    //these 10 different start to end runs mimics 10 parallell BF runs from node A to node B via other nodes along the route
    // for RTX6000 with 24 Gb VRAM 10 parallell runs was max number with V=9716, i.e. n!  n=4 gives 12 runs i.e first run with 10 runs, 	//second run with the remaining 2 and so forth.	 
    int *d_u, *d_v, *d_w, *d_dist, *d_pred;

    cudaMalloc((void **)&d_u, sizeof(int)*E);
    cudaMalloc((void **)&d_v, sizeof(int)*E);
    cudaMalloc((void **)&d_w, sizeof(int)*E);
    cudaMalloc((void **)&d_dist, sizeof(int)*V*N);
    cudaMalloc((void **)&d_pred, sizeof(int)*V*N);

    cudaMemcpy(d_u, h_u, sizeof(int)*E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, sizeof(int)*E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w, sizeof(int)*E, cudaMemcpyHostToDevice);

    int h_dist[V*N], h_pred[V*N];
    for (int i = 0; i < V*N; i++) {
        h_dist[i] = INT_MAX;
        h_pred[i] = -1;
    }

    for(int i = 0; i < N; ++i){
        h_dist[i*V + h_src[i]] = 0;
    }
    
    cudaMemcpy(d_dist, h_dist, sizeof(int)*V*N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pred, h_pred, sizeof(int)*V*N, cudaMemcpyHostToDevice);

    int numThreads = 256;
    int numBlocks = (E + numThreads - 1) / numThreads;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record the start event
    cudaEventRecord(start, NULL);

    // Relax edges |V| - 1 times
    for(int i = 0; i < V - 1; i++) {
        relax<<<numBlocks, numThreads>>>(d_u, d_v, d_w, d_dist, d_pred);
    }
    
    // Wait for GPU to finish before accessing on host
    cudaDeviceSynchronize();

    // Record the stop event
    cudaEventRecord(stop, NULL);

    // Wait for the stop event to complete
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Time taken: %.6f ms\n", ms);

    cudaMemcpy(h_dist, d_dist, sizeof(int)*V*N, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pred, d_pred, sizeof(int)*V*N, cudaMemcpyDeviceToHost);

    for(int i = 0; i < N; ++i){
        if (h_dist[i*V + h_target[i]] == INT_MAX)
            printf("No path found from %d to %d.\n", h_src[i], h_target[i]);
        else {
            printf("Shortest path length from %d to %d: %d\n", h_src[i], h_target[i], h_dist[i*V + h_target[i]]);
            printf("Path: ");
            int node = h_target[i];
            while(node != h_src[i]) {
                printf("%d ", node);
                node = h_pred[i*V + node];
            }
            printf("%d\n", h_src[i]);
        }
    }

    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_w);
    cudaFree(d_dist);
    cudaFree(d_pred);

    return 0;
}
