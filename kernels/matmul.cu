#include "matmul.cuh"

#include <cuda_runtime.h>

namespace adhya {

__global__ void matmul_naive_kernel(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    // x indexes rows of A / C (0..M), y indexes cols of B / C (0..N).
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < M && y < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            // C[x,y] += A[x,i] * B[i,y], fused into one rounding step.
            sum = __fmaf_rn(A[x * K + i], B[i * N + y], sum);
        }
        C[x * N + y] = sum;
    }
}

void matmul_naive(const Tensor& A, const Tensor& B, Tensor& C,
                  int M, int N, int K) {
    dim3 threads(16, 16);
    dim3 blocks((M + threads.x - 1) / threads.x,
                (N + threads.y - 1) / threads.y);
    matmul_naive_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

// Tile width for the coalesced kernel. The block is a 1-D group of
// BLOCKSIZE*BLOCKSIZE threads; with BLOCKSIZE == 32 a warp spans exactly one row
// of the tile, so its 32 lanes hit 32 consecutive columns.
static constexpr int BLOCKSIZE = 32;

__global__ void matmul_coalesced_kernel(const float* A, const float* B,
                                        float* C, int M, int N, int K) {
    // Both indices come from the linear threadIdx.x. The row is constant across
    // a group of BLOCKSIZE consecutive threads while the column advances by one
    // per thread, so consecutive lanes in a warp address consecutive columns.
    // The result: B[i*N+y] reads and C[x*N+y] writes collapse into a single
    // 128-byte coalesced transaction per warp, and A[x*K+i] is a broadcast read.
    int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);  // row of A / C
    int y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);  // col of B / C
    if (x < M && y < N) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            sum = __fmaf_rn(A[x * K + i], B[i * N + y], sum);
        }
        C[x * N + y] = sum;
    }
}

void matmul_coalesced(const Tensor& A, const Tensor& B, Tensor& C,
                      int M, int N, int K) {
    dim3 threads(BLOCKSIZE * BLOCKSIZE);
    dim3 blocks((M + BLOCKSIZE - 1) / BLOCKSIZE,
                (N + BLOCKSIZE - 1) / BLOCKSIZE);
    matmul_coalesced_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

__global__ void matmul_shared_kernel(const float* A, const float* B, float* C,
                                     int M, int N, int K) {
    // Which 32x32 output tile of C this block computes.
    const int cRow = blockIdx.x;
    const int cCol = blockIdx.y;

    // Position of this thread inside the tile. threadCol is the consecutive
    // index so global loads of A, B and the store to C stay coalesced.
    const int threadRow = threadIdx.x / BLOCKSIZE;
    const int threadCol = threadIdx.x % BLOCKSIZE;

    __shared__ float As[BLOCKSIZE * BLOCKSIZE];
    __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

    // Advance pointers to the starting positions of this block's tiles:
    // A to the first tile of row-block cRow, B to the first tile of
    // column-block cCol, C to the output tile (cRow, cCol).
    A += cRow * BLOCKSIZE * K;
    B += cCol * BLOCKSIZE;
    C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE;

    // Global coordinates of this thread's output element, for bounds checks
    // (N=50257 in the lm_head shape is not a multiple of BLOCKSIZE).
    const int row = cRow * BLOCKSIZE + threadRow;
    const int col = cCol * BLOCKSIZE + threadCol;

    float tmp = 0.0f;
    // Outer loop: slide the A tile along its columns and the B tile along its
    // rows, one BLOCKSIZE chunk of the K dimension per iteration.
    for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
        // Each thread loads one element of A and one of B into shared memory,
        // zero-filling out-of-range positions so they don't affect the dot
        // product (a zero-filled row/col only ever pairs with garbage that is
        // multiplied by 0, or is itself never read by an in-range thread).
        As[threadRow * BLOCKSIZE + threadCol] =
            (row < M && bkIdx + threadCol < K) ? A[threadRow * K + threadCol]
                                               : 0.0f;
        Bs[threadRow * BLOCKSIZE + threadCol] =
            (bkIdx + threadRow < K && col < N) ? B[threadRow * N + threadCol]
                                               : 0.0f;

        // Block until the cache is fully populated.
        __syncthreads();

        // Advance pointers onto the next chunk of the K dimension.
        A += BLOCKSIZE;
        B += BLOCKSIZE * N;

        // Dot product over the currently cached block.
        for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx) {
            tmp = __fmaf_rn(As[threadRow * BLOCKSIZE + dotIdx],
                            Bs[dotIdx * BLOCKSIZE + threadCol], tmp);
        }

        // Sync again so faster threads don't overwrite the cache while slower
        // ones are still reading it.
        __syncthreads();
    }
    if (row < M && col < N) {
        C[threadRow * N + threadCol] = tmp;
    }
}

void matmul_shared(const Tensor& A, const Tensor& B, Tensor& C,
                   int M, int N, int K) {
    dim3 threads(BLOCKSIZE * BLOCKSIZE);
    dim3 blocks((M + BLOCKSIZE - 1) / BLOCKSIZE,
                (N + BLOCKSIZE - 1) / BLOCKSIZE);
    matmul_shared_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

// 1D-blocktiling parameters. Each block computes a BM x BN tile of C, caching
// BM x BK of A and BK x BN of B in shared memory per outer-loop step. Each
// thread computes a TM-tall column strip of the tile, so the block needs
// (BM * BN) / TM = 512 threads — and each shared tile holds exactly 512
// elements, so every thread loads exactly one element of As and one of Bs.
namespace tile1d {
constexpr int BM = 64;  // rows of C per block
constexpr int BN = 64;  // cols of C per block
constexpr int BK = 8;   // K-chunk cached per outer-loop iteration
constexpr int TM = 8;   // results per thread
}  // namespace tile1d

__global__ void matmul_blocktile_1d_kernel(const float* A, const float* B,
                                           float* C, int M, int N, int K) {
    using namespace tile1d;
    // Which BM x BN output tile of C this block computes.
    const int cRow = blockIdx.x;
    const int cCol = blockIdx.y;

    // Position of this thread's output strip: column threadCol, rows
    // [threadRow * TM, threadRow * TM + TM) of the tile. threadCol is the
    // consecutive index so the C writes coalesce.
    const int threadCol = threadIdx.x % BN;
    const int threadRow = threadIdx.x / BN;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    // Advance pointers to this block's starting tiles.
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    // Loading indices: the thread block reshapes to 64x8 to fill As and 8x64
    // to fill Bs, one element per thread, with the column index consecutive
    // in threadIdx.x so both global reads coalesce.
    const int innerColA = threadIdx.x % BK;
    const int innerRowA = threadIdx.x / BK;
    const int innerColB = threadIdx.x % BN;
    const int innerRowB = threadIdx.x / BN;

    // Per-thread accumulators for the TM outputs, held in registers.
    float threadResults[TM] = {0.0f};

    for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
        // Populate the shared caches, zero-filling out-of-range positions
        // (lm_head's N is not a multiple of BN).
        As[innerRowA * BK + innerColA] =
            (cRow * BM + innerRowA < M && bkIdx + innerColA < K)
                ? A[innerRowA * K + innerColA]
                : 0.0f;
        Bs[innerRowB * BN + innerColB] =
            (bkIdx + innerRowB < K && cCol * BN + innerColB < N)
                ? B[innerRowB * N + innerColB]
                : 0.0f;
        __syncthreads();

        // Advance the blocktile for the outer loop.
        A += BK;
        B += BK * N;

        // Per-thread results. dotIdx is the outer loop so each Bs entry is
        // read from shared memory once into a register and reused across the
        // TM accumulators.
        for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
            const float tmpB = Bs[dotIdx * BN + threadCol];
            for (int resIdx = 0; resIdx < TM; ++resIdx) {
                threadResults[resIdx] =
                    __fmaf_rn(As[(threadRow * TM + resIdx) * BK + dotIdx],
                              tmpB, threadResults[resIdx]);
            }
        }
        __syncthreads();
    }

    // Write out the column strip.
    const int col = cCol * BN + threadCol;
    for (int resIdx = 0; resIdx < TM; ++resIdx) {
        const int row = cRow * BM + threadRow * TM + resIdx;
        if (row < M && col < N) {
            C[(threadRow * TM + resIdx) * N + threadCol] =
                threadResults[resIdx];
        }
    }
}

void matmul_blocktile_1d(const Tensor& A, const Tensor& B, Tensor& C,
                         int M, int N, int K) {
    using namespace tile1d;
    dim3 threads((BM * BN) / TM);
    dim3 blocks((M + BM - 1) / BM, (N + BN - 1) / BN);
    matmul_blocktile_1d_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

// 2D-blocktiling parameters. Each block computes a BM x BN tile of C with
// (BM * BN) / (TM * TN) = 256 threads, each computing a TM x TN sub-tile of
// results held in registers as an outer product. Per outer-loop step the
// block caches BM x BK of A and BK x BN of B in shared memory; with 256
// threads and 1024-element tiles, each thread loads 4 elements of each.
namespace tile2d {
constexpr int BM = 128;  // rows of C per block
constexpr int BN = 128;  // cols of C per block
constexpr int BK = 8;    // K-chunk cached per outer-loop iteration
constexpr int TM = 8;    // result rows per thread
constexpr int TN = 8;    // result cols per thread
constexpr int NUM_THREADS = (BM * BN) / (TM * TN);
}  // namespace tile2d

__global__ void matmul_blocktile_2d_kernel(const float* A, const float* B,
                                           float* C, int M, int N, int K) {
    using namespace tile2d;
    // Which BM x BN output tile of C this block computes.
    const int cRow = blockIdx.x;
    const int cCol = blockIdx.y;

    // Position of this thread's TM x TN sub-tile within the output tile.
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    // Advance pointers to this block's starting tiles.
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    // Loading indices: the block reshapes to strideA rows x BK cols for As
    // and strideB rows x BN cols for Bs, with the column index consecutive in
    // threadIdx.x so global reads coalesce. Each thread loads BM / strideA
    // (= 4) elements of As and BK / strideB (= 4) of Bs, stepping by the
    // stride between rows.
    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;
    const int strideA = NUM_THREADS / BK;
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;
    const int strideB = NUM_THREADS / BN;

    // Register caches: the TM x TN accumulators plus the As-column and Bs-row
    // fragments the outer product is computed from.
    float threadResults[TM * TN] = {0.0f};
    float regM[TM];
    float regN[TN];

    for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
        // Populate the shared caches, zero-filling out-of-range positions
        // (lm_head's N is not a multiple of BN).
        for (int off = 0; off < BM; off += strideA) {
            As[(innerRowA + off) * BK + innerColA] =
                (cRow * BM + innerRowA + off < M && bkIdx + innerColA < K)
                    ? A[(innerRowA + off) * K + innerColA]
                    : 0.0f;
        }
        for (int off = 0; off < BK; off += strideB) {
            Bs[(innerRowB + off) * BN + innerColB] =
                (bkIdx + innerRowB + off < K && cCol * BN + innerColB < N)
                    ? B[(innerRowB + off) * N + innerColB]
                    : 0.0f;
        }
        __syncthreads();

        // Advance the blocktile for the outer loop.
        A += BK;
        B += BK * N;

        for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
            // Load this dotIdx's As column / Bs row fragments into registers
            // once, then the TM x TN outer product touches registers only:
            // 2 * TM shared loads per TM * TN FMAs.
            for (int i = 0; i < TM; ++i)
                regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
            for (int i = 0; i < TN; ++i)
                regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
            for (int m = 0; m < TM; ++m)
                for (int n = 0; n < TN; ++n)
                    threadResults[m * TN + n] = __fmaf_rn(
                        regM[m], regN[n], threadResults[m * TN + n]);
        }
        __syncthreads();
    }

    // Write out the TM x TN sub-tile.
    for (int m = 0; m < TM; ++m) {
        const int row = cRow * BM + threadRow * TM + m;
        for (int n = 0; n < TN; ++n) {
            const int col = cCol * BN + threadCol * TN + n;
            if (row < M && col < N) {
                C[(threadRow * TM + m) * N + threadCol * TN + n] =
                    threadResults[m * TN + n];
            }
        }
    }
}

void matmul_blocktile_2d(const Tensor& A, const Tensor& B, Tensor& C,
                         int M, int N, int K) {
    using namespace tile2d;
    dim3 threads(NUM_THREADS);
    dim3 blocks((M + BM - 1) / BM, (N + BN - 1) / BN);
    matmul_blocktile_2d_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

// Vectorized-memory-access parameters. Same blocking as tile2d, but global
// loads and stores move float4s (one 128-bit instruction instead of four
// 32-bit ones), and As is stored transposed in shared memory so the inner
// loop reads both caches contiguously. With 256 threads, each thread loads
// exactly one float4 of A and one of B per outer-loop step.
namespace vec4 {
constexpr int BM = 128;  // rows of C per block
constexpr int BN = 128;  // cols of C per block
constexpr int BK = 8;    // K-chunk cached per outer-loop iteration
constexpr int TM = 8;    // result rows per thread
constexpr int TN = 8;    // result cols per thread
constexpr int NUM_THREADS = (BM * BN) / (TM * TN);
}  // namespace vec4

__global__ void matmul_vectorized_kernel(const float* A, const float* B,
                                         float* C, int M, int N, int K) {
    using namespace vec4;
    // Which BM x BN output tile of C this block computes.
    const int cRow = blockIdx.x;
    const int cCol = blockIdx.y;

    // Position of this thread's TM x TN sub-tile within the output tile.
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    // As is transposed (indexed [k][m]) so that regM loads below read TM
    // consecutive floats, matching Bs and letting the compiler vectorize
    // both shared reads.
    __shared__ float As[BK * BM];
    __shared__ float Bs[BK * BN];

    // Advance pointers to this block's starting tiles.
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    // Loading indices in float4 units: the block reshapes to 128 rows x 2
    // float4-columns for A and 8 rows x 32 float4-columns for B, one float4
    // per thread per outer-loop step.
    const int innerRowA = threadIdx.x / (BK / 4);
    const int innerColA = threadIdx.x % (BK / 4);
    const int innerRowB = threadIdx.x / (BN / 4);
    const int innerColB = threadIdx.x % (BN / 4);

    // Register caches: the TM x TN accumulators plus the As-column and Bs-row
    // fragments the outer product is computed from.
    float threadResults[TM * TN] = {0.0f};
    float regM[TM];
    float regN[TN];

    for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
        // Populate the shared caches with float4 loads, zero-filling
        // out-of-range positions. The launcher guarantees K and N are
        // multiples of 4, so each float4 is entirely in range or entirely
        // out and the guards stay all-or-nothing.
        float4 tmpA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (cRow * BM + innerRowA < M && bkIdx + innerColA * 4 < K)
            tmpA = *reinterpret_cast<const float4*>(
                &A[innerRowA * K + innerColA * 4]);
        // Transpose while writing: float4 in, four scattered scalars out.
        As[(innerColA * 4 + 0) * BM + innerRowA] = tmpA.x;
        As[(innerColA * 4 + 1) * BM + innerRowA] = tmpA.y;
        As[(innerColA * 4 + 2) * BM + innerRowA] = tmpA.z;
        As[(innerColA * 4 + 3) * BM + innerRowA] = tmpA.w;

        float4 tmpB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (bkIdx + innerRowB < K && cCol * BN + innerColB * 4 < N)
            tmpB = *reinterpret_cast<const float4*>(
                &B[innerRowB * N + innerColB * 4]);
        *reinterpret_cast<float4*>(&Bs[innerRowB * BN + innerColB * 4]) = tmpB;
        __syncthreads();

        // Advance the blocktile for the outer loop.
        A += BK;
        B += BK * N;

        for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
            for (int i = 0; i < TM; ++i)
                regM[i] = As[dotIdx * BM + threadRow * TM + i];
            for (int i = 0; i < TN; ++i)
                regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
            for (int m = 0; m < TM; ++m)
                for (int n = 0; n < TN; ++n)
                    threadResults[m * TN + n] = __fmaf_rn(
                        regM[m], regN[n], threadResults[m * TN + n]);
        }
        __syncthreads();
    }

    // Write out the TM x TN sub-tile as float4 stores, guarded at float4
    // granularity (all-or-nothing since N % 4 == 0).
    for (int m = 0; m < TM; ++m) {
        const int row = cRow * BM + threadRow * TM + m;
        if (row >= M) continue;
        for (int n = 0; n < TN; n += 4) {
            const int col = cCol * BN + threadCol * TN + n;
            if (col < N) {
                *reinterpret_cast<float4*>(
                    &C[(threadRow * TM + m) * N + threadCol * TN + n]) =
                    make_float4(threadResults[m * TN + n],
                                threadResults[m * TN + n + 1],
                                threadResults[m * TN + n + 2],
                                threadResults[m * TN + n + 3]);
            }
        }
    }
}

void matmul_vectorized(const Tensor& A, const Tensor& B, Tensor& C,
                       int M, int N, int K) {
    // float4 accesses need every row of A/B/C to keep 16-byte alignment,
    // which holds iff K (for A) and N (for B and C) are multiples of 4.
    // Shapes that fail (lm_head's N = 50257) fall back to the scalar
    // 2D-blocktiled kernel.
    if (N % 4 != 0 || K % 4 != 0) {
        matmul_blocktile_2d(A, B, C, M, N, K);
        return;
    }
    using namespace vec4;
    dim3 threads(NUM_THREADS);
    dim3 blocks((M + BM - 1) / BM, (N + BN - 1) / BN);
    matmul_vectorized_kernel<<<blocks, threads>>>(
        A.data_as<float>(), B.data_as<float>(), C.data_as<float>(), M, N, K);
}

}  // namespace adhya
