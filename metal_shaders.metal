#include <metal_stdlib>
using namespace metal;

constant int TILE = 16;

// One thread computes one output element C[row][col] by walking the full row of A
// and column of B through global (device) memory on every access.
kernel void matmul_gpu_naive(
    device const int* A [[buffer(0)]],
    device const int* B [[buffer(1)]],
    device       int* C [[buffer(2)]],
    constant     int& n [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int row = (int)gid.y;
    int col = (int)gid.x;
    if (row >= n || col >= n) return;

    int sum = 0;
    for (int k = 0; k < n; k++)
        sum += A[row * n + k] * B[k * n + col];
    C[row * n + col] = sum;
}

// Each threadgroup cooperatively loads a TILE×TILE sub-block of A and B into
// fast threadgroup memory before computing the partial dot products, reducing
// global memory bandwidth by a factor of TILE.
kernel void matmul_gpu_tiled(
    device const int* A [[buffer(0)]],
    device const int* B [[buffer(1)]],
    device       int* C [[buffer(2)]],
    constant     int& n [[buffer(3)]],
    threadgroup  int* tileA [[threadgroup(0)]],
    threadgroup  int* tileB [[threadgroup(1)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    int row = (int)gid.y;
    int col = (int)gid.x;
    int sum = 0;

    int numTiles = (n + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; t++) {
        int aCol = t * TILE + (int)lid.x;
        int bRow = t * TILE + (int)lid.y;

        tileA[lid.y * TILE + lid.x] = (row < n && aCol < n) ? A[row * n + aCol] : 0;
        tileB[lid.y * TILE + lid.x] = (bRow < n && col < n) ? B[bRow * n + col] : 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < TILE; k++)
            sum += tileA[lid.y * TILE + k] * tileB[k * TILE + lid.x];

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < n && col < n)
        C[row * n + col] = sum;
}
