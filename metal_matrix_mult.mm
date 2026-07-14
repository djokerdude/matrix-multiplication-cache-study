#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <iostream>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>

using namespace std;

static const int TILE = 16;

// Resolves the metallib path relative to the executable so the binary can be
// called from any working directory.
static NSString* metallib_path() {
    NSString* exe = [[[NSProcessInfo processInfo] arguments] firstObject];
    NSString* dir = [exe stringByDeletingLastPathComponent];
    return [dir stringByAppendingPathComponent:@"metal_shaders.metallib"];
}

struct Pipelines {
    id<MTLComputePipelineState> gpu_naive;
    id<MTLComputePipelineState> gpu_tiled;
};

static Pipelines make_pipelines(id<MTLDevice> device) {
    NSError* err = nil;
    NSString* path = metallib_path();
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:path]
                                             error:&err];
    if (!lib) {
        cerr << "Failed to load " << [path UTF8String] << ": "
             << [[err localizedDescription] UTF8String] << "\n";
        exit(1);
    }

    auto make = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) { cerr << "Kernel not found: " << [name UTF8String] << "\n"; exit(1); }
        NSError* e = nil;
        auto ps = [device newComputePipelineStateWithFunction:fn error:&e];
        if (!ps) { cerr << [[e localizedDescription] UTF8String] << "\n"; exit(1); }
        return ps;
    };

    return { make(@"matmul_gpu_naive"), make(@"matmul_gpu_tiled") };
}

// Dispatch one kernel and return wall-clock elapsed seconds.
// Pass tiled=true to allocate threadgroup memory for the tiled kernel.
static double dispatch(id<MTLCommandQueue> queue,
                       id<MTLComputePipelineState> pipeline,
                       id<MTLBuffer> bufA, id<MTLBuffer> bufB,
                       id<MTLBuffer> bufC, id<MTLBuffer> bufN,
                       int n, bool tiled)
{
    memset(bufC.contents, 0, (size_t)n * n * sizeof(int));

    auto t0 = chrono::high_resolution_clock::now();

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

    [enc setComputePipelineState:pipeline];
    [enc setBuffer:bufA offset:0 atIndex:0];
    [enc setBuffer:bufB offset:0 atIndex:1];
    [enc setBuffer:bufC offset:0 atIndex:2];
    [enc setBuffer:bufN offset:0 atIndex:3];

    if (tiled) {
        [enc setThreadgroupMemoryLength:(NSUInteger)(TILE * TILE * sizeof(int)) atIndex:0];
        [enc setThreadgroupMemoryLength:(NSUInteger)(TILE * TILE * sizeof(int)) atIndex:1];
    }

    // dispatchThreads handles non-multiples of TILE automatically.
    MTLSize grid = MTLSizeMake((NSUInteger)n, (NSUInteger)n, 1);
    MTLSize tg   = MTLSizeMake(TILE, TILE, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];

    [cmd commit];
    [cmd waitUntilCompleted];

    auto t1 = chrono::high_resolution_clock::now();
    return chrono::duration<double>(t1 - t0).count();
}

int main() {
    @autoreleasepool {
        srand((unsigned)time(nullptr));

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { cerr << "Metal not available on this system.\n"; return 1; }

        cout << "GPU: " << [device.name UTF8String] << "\n\n";

        auto [gpu_naive, gpu_tiled] = make_pipelines(device);
        id<MTLCommandQueue> queue = [device newCommandQueue];

        ofstream csv("metal_results.csv");
        csv << "Method,MatrixSize,Time,Speedup\n";

        const vector<int> sizes = {256, 512, 1024, 2048};

        for (int n : sizes) {
            size_t sz = (size_t)n * n * sizeof(int);

            // MTLResourceStorageModeShared: CPU and GPU share the same physical
            // memory — zero-copy on Apple Silicon unified memory.
            id<MTLBuffer> bufA = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufN = [device newBufferWithBytes:&n
                                                     length:sizeof(int)
                                                    options:MTLResourceStorageModeShared];

            int* pA = (int*)bufA.contents;
            int* pB = (int*)bufB.contents;
            for (int i = 0; i < n * n; i++) {
                pA[i] = rand() % 10;
                pB[i] = rand() % 10;
            }

            // Warmup: the first dispatch can include shader JIT compilation time.
            dispatch(queue, gpu_naive, bufA, bufB, bufC, bufN, n, false);
            dispatch(queue, gpu_tiled, bufA, bufB, bufC, bufN, n, true);

            double t_naive = dispatch(queue, gpu_naive, bufA, bufB, bufC, bufN, n, false);
            double t_tiled = dispatch(queue, gpu_tiled, bufA, bufB, bufC, bufN, n, true);
            double speedup = t_naive / t_tiled;

            cout << "n = " << n << "\n";
            cout << "  GPU Naive  | " << t_naive << " s\n";
            cout << "  GPU Tiled  | " << t_tiled << " s  (" << speedup << "x vs GPU Naive)\n\n";

            csv << "GPU Naive," << n << "," << t_naive << ",1.0\n";
            csv << "GPU Tiled," << n << "," << t_tiled << "," << speedup << "\n";
        }

        csv.close();
        cout << "Results saved to metal_results.csv\n";
    }
    return 0;
}
