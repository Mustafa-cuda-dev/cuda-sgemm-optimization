#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

#define TILE_WIDTH 32

#define CHECK_CUDA(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                              \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

__global__ void matMulNaive(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int N)
{
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}

__global__ void matMulTiled(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int N)
{
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];
    int tx = threadIdx.x, ty = threadIdx.y;
    size_t row = blockIdx.y * TILE_WIDTH + ty;
    size_t col = blockIdx.x * TILE_WIDTH + tx;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;
    for (int t = 0; t < numTiles; ++t) {
        size_t aCol = t * TILE_WIDTH + tx;
        size_t bRow = t * TILE_WIDTH + ty;
        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < N && col  < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; k += 4) {
            sum0 += As[ty][k]   * Bs[k][tx];
            sum1 += As[ty][k+1] * Bs[k+1][tx];
            sum2 += As[ty][k+2] * Bs[k+2][tx];
            sum3 += As[ty][k+3] * Bs[k+3][tx];
        }
        __syncthreads();
    }
    float sum = sum0 + sum1 + sum2 + sum3;
    if (row < N && col < N)
        C[row * N + col] = sum;
}

void matMulCPU(const float* A, const float* B, float* C, int N)
{
    for (int row = 0; row < N; ++row)
        for (int col = 0; col < N; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k)
                sum += A[row * N + k] * B[k * N + col];
            C[row * N + col] = sum;
        }
}

bool verify(const float* ref, const float* gpu, int N,
            float absTol, float relTol, int* mismatchCount)
{
    int mismatches = 0;
    for (int i = 0; i < N * N; ++i) {
        float diff = fabsf(ref[i] - gpu[i]);
        float tol  = absTol + relTol * fabsf(ref[i]);
        if (diff > tol) {
            if (mismatches < 5)
                fprintf(stderr, "  mismatch at idx %d: ref=%.6f gpu=%.6f diff=%.3e\n",
                        i, ref[i], gpu[i], diff);
            mismatches++;
        }
    }
    *mismatchCount = mismatches;
    return mismatches == 0;
}

float runNaiveTimed(const float* dA, const float* dB, float* dC,
                    int N, dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    matMulNaive<<<grid, block>>>(dA, dB, dC, N);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return ms;
}

float runTiledTimed(const float* dA, const float* dB, float* dC,
                    int N, dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    matMulTiled<<<grid, block>>>(dA, dB, dC, N);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return ms;
}

int main()
{
    const int sizes[]  = {512, 1024, 2048};
    const int numSizes = sizeof(sizes) / sizeof(sizes[0]);
    const float ABS_TOL = 1.0e-2f;
    const float REL_TOL = 1.0e-3f;

    int deviceId = 0;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&deviceId));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, deviceId));
    printf("Device: %s (compute capability %d.%d, %d SMs)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    for (int s = 0; s < numSizes; ++s) {
        int N = sizes[s];
        size_t bytes = (size_t)N * (size_t)N * sizeof(float);
        printf("================ N = %d ================\n", N);

        float* hA       = (float*)malloc(bytes);
        float* hB       = (float*)malloc(bytes);
        float* hC_naive = (float*)malloc(bytes);
        float* hC_tiled = (float*)malloc(bytes);
        float* hC_ref   = (float*)malloc(bytes);

        srand(42);
        for (int i = 0; i < N * N; ++i) {
            hA[i] = ((float)rand()/(float)RAND_MAX)*2.0f - 1.0f;
            hB[i] = ((float)rand()/(float)RAND_MAX)*2.0f - 1.0f;
        }

        auto cpuStart = std::chrono::high_resolution_clock::now();
        matMulCPU(hA, hB, hC_ref, N);
        auto cpuEnd = std::chrono::high_resolution_clock::now();
        double cpuMs = std::chrono::duration<double,std::milli>(cpuEnd-cpuStart).count();
        printf("CPU reference time: %.2f ms\n", cpuMs);

        float *dA, *dB, *dC;
        CHECK_CUDA(cudaMalloc(&dA, bytes));
        CHECK_CUDA(cudaMalloc(&dB, bytes));
        CHECK_CUDA(cudaMalloc(&dC, bytes));
        CHECK_CUDA(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

        dim3 block(TILE_WIDTH, TILE_WIDTH);
        dim3 grid((N+TILE_WIDTH-1)/TILE_WIDTH, (N+TILE_WIDTH-1)/TILE_WIDTH);

        CHECK_CUDA(cudaMemset(dC, 0, bytes));
        float naiveMs = runNaiveTimed(dA, dB, dC, N, grid, block);
        CHECK_CUDA(cudaMemcpy(hC_naive, dC, bytes, cudaMemcpyDeviceToHost));
        int naiveMis = 0;
        bool naiveOK = verify(hC_ref, hC_naive, N, ABS_TOL, REL_TOL, &naiveMis);
        double naiveGF = (2.0*N*(double)N*N)/(naiveMs*1.0e6);
        printf("[Naive] kernel=%9.3f ms | %9.2f GFLOP/s | %s (%d mismatches)\n",
               naiveMs, naiveGF, naiveOK?"PASS":"FAIL", naiveMis);

        CHECK_CUDA(cudaMemset(dC, 0, bytes));
        float tiledMs = runTiledTimed(dA, dB, dC, N, grid, block);
        CHECK_CUDA(cudaMemcpy(hC_tiled, dC, bytes, cudaMemcpyDeviceToHost));
        int tiledMis = 0;
        bool tiledOK = verify(hC_ref, hC_tiled, N, ABS_TOL, REL_TOL, &tiledMis);
        double tiledGF = (2.0*N*(double)N*N)/(tiledMs*1.0e6);
        printf("[Tiled] kernel=%9.3f ms | %9.2f GFLOP/s | %s (%d mismatches)\n",
               tiledMs, tiledGF, tiledOK?"PASS":"FAIL", tiledMis);

        free(hA); free(hB); free(hC_naive); free(hC_tiled); free(hC_ref);
        CHECK_CUDA(cudaFree(dA));
        CHECK_CUDA(cudaFree(dB));
        CHECK_CUDA(cudaFree(dC));
    }
    return 0;
}
