#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define NUM_RUNS 10

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err = (call);                                                 \
        if (err != cudaSuccess) {                                                 \
            std::cerr << "CUDA Error at line " << __LINE__ << ": "                \
                      << cudaGetErrorString(err) << std::endl;                    \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                         \
    } while (0)

// =========================================================================
// 1. GLOBAL MEMORY KERNELS
// =========================================================================
__global__ void vectorAddGlobal(const int32_t *A, const int32_t *B, int32_t *C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

__global__ void reduceGlobal(const int32_t *C, unsigned long long *partialSum, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        atomicAdd(&partialSum[0],
                  static_cast<unsigned long long>(static_cast<long long>(C[i])));
    }
}

// =========================================================================
// 2. SHARED MEMORY KERNELS
// =========================================================================
__global__ void vectorAddShared(const int32_t *A, const int32_t *B, int32_t *C, int N) {
    __shared__ int32_t sA[BLOCK_SIZE];
    __shared__ int32_t sB[BLOCK_SIZE];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    sA[tid] = (i < N) ? A[i] : 0;
    sB[tid] = (i < N) ? B[i] : 0;
    __syncthreads();

    if (i < N) {
        C[i] = sA[tid] + sB[tid];
    }
}

__global__ void reduceShared(const int32_t *C, long long *partialSum, int N) {
    __shared__ long long sdata[BLOCK_SIZE];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (i < N) ? static_cast<long long>(C[i]) : 0LL;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partialSum[blockIdx.x] = sdata[0];
    }
}

// =========================================================================
// 3. REGISTER MEMORY KERNELS (1 Element/Thread -> 3,907 Blocks ตามหน้า 17-20)
// =========================================================================
__global__ void vectorAddRegister(const int32_t *A, const int32_t *B, int32_t *C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int32_t a = A[i];
        int32_t b = B[i];
        int32_t sum = a + b;
        C[i] = sum;
    }
}

__global__ void reduceRegisterShared(const int32_t *C, long long *partialSum, int N) {
    __shared__ long long sdata[BLOCK_SIZE];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Register accumulation
    long long localSum = 0LL;
    if (i < N) {
        localSum += static_cast<long long>(C[i]);
    }

    // Store partial sum in Shared Memory
    sdata[tid] = localSum;
    __syncthreads();

    // Parallel Reduction in Shared Memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partialSum[blockIdx.x] = sdata[0];
    }
}

// =========================================================================
// Stage 2: รวมผลย่อย partialSum[0..numBlocks-1] ทั้งหมดให้เหลือค่าสุดท้ายบน GPU
// =========================================================================
__global__ void reduceFinalStage(const long long *partialSum, long long *finalSum, int numBlocks) {
    __shared__ long long sdata[BLOCK_SIZE];
    int tid = threadIdx.x;

    long long sum = 0LL;
    for (int idx = tid; idx < numBlocks; idx += blockDim.x) {
        sum += partialSum[idx];
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        finalSum[0] = sdata[0];
    }
}

// =========================================================================
// CSV LOADER (แยกไฟล์ vector_A.csv และ vector_B.csv)
// =========================================================================
bool parseInt32Token(const std::string &tok, int32_t &val) {
    if (tok.empty()) return false;
    char *end = nullptr;
    long v = std::strtol(tok.c_str(), &end, 10);
    if (end == tok.c_str() || *end != '\0') return false;
    val = static_cast<int32_t>(v);
    return true;
}

bool loadVectorCSV(const std::string &filename, std::vector<int32_t> &out) {
    std::ifstream file(filename);
    if (!file.is_open()) return false;

    out.clear();
    out.reserve(1000000);

    std::vector<int32_t> col0, col1;
    int mode = 0;
    bool isFirstLine = true;
    std::string line;

    while (std::getline(file, line)) {
        if (isFirstLine && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        isFirstLine = false;

        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        for (char &ch : line) {
            if (ch == ',' || ch == ';' || ch == '"') ch = ' ';
        }

        std::istringstream iss(line);
        std::string tok;
        std::vector<int32_t> vals;
        bool validLine = true;

        while (iss >> tok) {
            int32_t v = 0;
            if (!parseInt32Token(tok, v)) {
                validLine = false;
                break;
            }
            vals.push_back(v);
        }
        if (!validLine || vals.empty()) continue;

        if (mode == 0) {
            if (vals.size() == 2) {
                mode = 2;
                col0.reserve(1000000);
                col1.reserve(1000000);
                col0.push_back(vals[0]);
                col1.push_back(vals[1]);
            } else {
                mode = 1;
                for (int32_t x : vals) out.push_back(x);
            }
        } else if (mode == 2) {
            if (vals.size() == 2) {
                col0.push_back(vals[0]);
                col1.push_back(vals[1]);
            } else {
                mode = 1;
                for (size_t k = 0; k < col0.size(); k++) {
                    out.push_back(col0[k]);
                    out.push_back(col1[k]);
                }
                col0.clear();
                col1.clear();
                for (int32_t x : vals) out.push_back(x);
            }
        } else {
            for (int32_t x : vals) out.push_back(x);
        }
    }

    if (mode == 2) {
        bool isIndex = (col0.size() >= 2 && (col0[0] == 0 || col0[0] == 1));
        for (size_t k = 1; k < col0.size() && isIndex; k++) {
            if (col0[k] != col0[k - 1] + 1) isIndex = false;
        }
        if (isIndex) {
            out = std::move(col1);
        } else {
            for (size_t k = 0; k < col0.size(); k++) {
                out.push_back(col0[k]);
                out.push_back(col1[k]);
            }
        }
    }

    return !out.empty();
}

// =========================================================================
// BENCHMARK HELPER
// =========================================================================
struct MethodResult {
    std::string addLabel;
    std::string redLabel;
    double h2dMs = 0.0;
    double addMs = 0.0;
    double redMs = 0.0;
    double d2hMs = 0.0;
    double kernelMs = 0.0;
    double totalMs = 0.0;
    double addBwGBs = 0.0;
    double redBwGBs = 0.0;
    long long sumC = 0;
    int mismatches = 0;
};

void launchAdd(int mode, const int32_t *d_A, const int32_t *d_B, int32_t *d_C, int N, int gridSize) {
    if (mode == 0) {
        vectorAddGlobal<<<gridSize, BLOCK_SIZE>>>(d_A, d_B, d_C, N);
    } else if (mode == 1) {
        vectorAddShared<<<gridSize, BLOCK_SIZE>>>(d_A, d_B, d_C, N);
    } else {
        vectorAddRegister<<<gridSize, BLOCK_SIZE>>>(d_A, d_B, d_C, N);
    }
}

void launchReduce(int mode, const int32_t *d_C, unsigned long long *d_globalSum,
                  long long *d_partialSum, long long *d_finalSum, int N, int gridSize) {
    if (mode == 0) {
        reduceGlobal<<<gridSize, BLOCK_SIZE>>>(d_C, d_globalSum, N);
    } else if (mode == 1) {
        reduceShared<<<gridSize, BLOCK_SIZE>>>(d_C, d_partialSum, N);
        reduceFinalStage<<<1, BLOCK_SIZE>>>(d_partialSum, d_finalSum, gridSize);
    } else {
        reduceRegisterShared<<<gridSize, BLOCK_SIZE>>>(d_C, d_partialSum, N);
        reduceFinalStage<<<1, BLOCK_SIZE>>>(d_partialSum, d_finalSum, gridSize);
    }
}

MethodResult benchmarkGPU(int mode,
                          const std::string &addLabel,
                          const std::string &redLabel,
                          const std::vector<int32_t> &h_A,
                          const std::vector<int32_t> &h_B,
                          const std::vector<int32_t> &h_C_cpu,
                          std::vector<int32_t> &h_C_gpu,
                          int32_t *d_A, int32_t *d_B, int32_t *d_C,
                          unsigned long long *d_globalSum,
                          long long *d_partialSum,
                          long long *d_finalSum,
                          cudaEvent_t evStart, cudaEvent_t evStop,
                          int N, size_t bytes, int gridSize) {
    MethodResult res;
    res.addLabel = addLabel;
    res.redLabel = redLabel;

    // Warm-up 1 รอบ
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, bytes));
    CUDA_CHECK(cudaMemset(d_globalSum, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_finalSum, 0, sizeof(long long)));
    launchAdd(mode, d_A, d_B, d_C, N, gridSize);
    launchReduce(mode, d_C, d_globalSum, d_partialSum, d_finalSum, N, gridSize);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double h2dTotal = 0.0, addTotal = 0.0, redTotal = 0.0, d2hTotal = 0.0, wallTotal = 0.0;
    long long gpuSum = 0;

    for (int r = 0; r < NUM_RUNS; r++) {
        // ล้างค่าผลลัพธ์เดิมก่อนจับเวลาทุกรอบ
        CUDA_CHECK(cudaMemset(d_C, 0, bytes));
        CUDA_CHECK(cudaMemset(d_globalSum, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_finalSum, 0, sizeof(long long)));
        CUDA_CHECK(cudaDeviceSynchronize());

        float t = 0.0f;
        auto wallStart = std::chrono::high_resolution_clock::now();

        // H2D
        CUDA_CHECK(cudaEventRecord(evStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        h2dTotal += t;

        // Kernel 1: Vector Addition
        CUDA_CHECK(cudaEventRecord(evStart));
        launchAdd(mode, d_A, d_B, d_C, N, gridSize);
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        addTotal += t;

        // Kernel 2: Vector Reduction (Shared/Register รวม Stage 1 + Stage 2)
        CUDA_CHECK(cudaEventRecord(evStart));
        launchReduce(mode, d_C, d_globalSum, d_partialSum, d_finalSum, N, gridSize);
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        redTotal += t;

        // D2H
        CUDA_CHECK(cudaEventRecord(evStart));
        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        if (mode == 0) {
            CUDA_CHECK(cudaMemcpy(&gpuSum, d_globalSum, sizeof(long long), cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK(cudaMemcpy(&gpuSum, d_finalSum, sizeof(long long), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        d2hTotal += t;

        auto wallEnd = std::chrono::high_resolution_clock::now();
        wallTotal += std::chrono::duration<double, std::milli>(wallEnd - wallStart).count();
    }

    res.h2dMs = h2dTotal / NUM_RUNS;
    res.addMs = addTotal / NUM_RUNS;
    res.redMs = redTotal / NUM_RUNS;
    res.d2hMs = d2hTotal / NUM_RUNS;
    res.kernelMs = res.addMs + res.redMs;
    res.totalMs = wallTotal / NUM_RUNS;
    res.addBwGBs = (res.addMs > 0.0) ? (3.0 * bytes) / (res.addMs * 1e6) : 0.0;
    res.redBwGBs = (res.redMs > 0.0) ? (1.0 * bytes) / (res.redMs * 1e6) : 0.0;
    res.sumC = gpuSum;

    int mismatches = 0;
    for (int i = 0; i < N; i++) {
        if (h_C_cpu[i] != h_C_gpu[i]) mismatches++;
    }
    res.mismatches = mismatches;
    return res;
}

int main(int argc, char *argv[]) {
    // 1. ตรวจสอบการ์ดจอ CUDA
    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount == 0) {
        std::cerr << "Error: No CUDA-capable GPU detected." << std::endl;
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // 2. อ่านไฟล์ CSV
    std::string fileA = (argc >= 3) ? argv[1] : "vector_A.csv";
    std::string fileB = (argc >= 3) ? argv[2] : "vector_B.csv";

    std::vector<int32_t> h_A, h_B;
    if (!loadVectorCSV(fileA, h_A)) {
        std::cerr << "Error: Cannot open or read '" << fileA << "'.\n";
        return 1;
    }
    if (!loadVectorCSV(fileB, h_B)) {
        std::cerr << "Error: Cannot open or read '" << fileB << "'.\n";
        return 1;
    }
    if (h_A.size() != h_B.size()) {
        std::cerr << "Error: Size mismatch! A=" << h_A.size() << ", B=" << h_B.size() << "\n";
        return 1;
    }

    int N = static_cast<int>(h_A.size());
    size_t bytes = static_cast<size_t>(N) * sizeof(int32_t);
    int gridSize = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t partialBytes = static_cast<size_t>(gridSize) * sizeof(long long);

    std::cout << "GPU Device      : " << prop.name
              << " (Compute Capability " << prop.major << "." << prop.minor << ")\n";
    std::cout << "Files           : " << fileA << ", " << fileB << "\n";
    std::cout << "Elements (N)    : " << N << " (~"
              << std::fixed << std::setprecision(2) << (2.0 * bytes / (1024.0 * 1024.0))
              << " MB for A+B)\n";
    std::cout << "CUDA Config     : BLOCK_SIZE=" << BLOCK_SIZE
              << ", GRID_SIZE=" << gridSize << ", RUNS=" << NUM_RUNS << "\n\n";

    std::vector<int32_t> h_C_cpu(N, 0);
    std::vector<int32_t> h_C_gpu(N, 0);

    // 3. CPU Sequential Baseline
    volatile int32_t sink = 0;
    double cpuAddTotalMs = 0.0;
    double cpuRedTotalMs = 0.0;
    long long cpuSum = 0;

    // Warm-up CPU 1 รอบ
    for (int i = 0; i < N; i++) h_C_cpu[i] = h_A[i] + h_B[i];
    for (int i = 0; i < N; i++) cpuSum += h_C_cpu[i];

    for (int r = 0; r < NUM_RUNS; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; i++) {
            h_C_cpu[i] = h_A[i] + h_B[i];
        }
        auto t1 = std::chrono::high_resolution_clock::now();

        long long sum = 0;
        for (int i = 0; i < N; i++) {
            sum += h_C_cpu[i];
        }
        auto t2 = std::chrono::high_resolution_clock::now();

        cpuSum = sum;
        sink = h_C_cpu[r % N];
        cpuAddTotalMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
        cpuRedTotalMs += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    (void)sink;

    double cpuAddMs = cpuAddTotalMs / NUM_RUNS;
    double cpuRedMs = cpuRedTotalMs / NUM_RUNS;
    double cpuTotalMs = cpuAddMs + cpuRedMs;

    // 4. จองหน่วยความจำ GPU
    int32_t *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    unsigned long long *d_globalSum = nullptr;
    long long *d_partialSum = nullptr, *d_finalSum = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMalloc(&d_globalSum, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_partialSum, partialBytes));
    CUDA_CHECK(cudaMalloc(&d_finalSum, sizeof(long long)));

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));

    // 5. ทดลองครบทั้ง 3 รูปแบบ Memory
    MethodResult rGlobal = benchmarkGPU(
        0, "Global Memory", "Global Memory",
        h_A, h_B, h_C_cpu, h_C_gpu,
        d_A, d_B, d_C, d_globalSum, d_partialSum, d_finalSum,
        evStart, evStop, N, bytes, gridSize);

    MethodResult rShared = benchmarkGPU(
        1, "Shared Memory", "Shared Memory",
        h_A, h_B, h_C_cpu, h_C_gpu,
        d_A, d_B, d_C, d_globalSum, d_partialSum, d_finalSum,
        evStart, evStop, N, bytes, gridSize);

    MethodResult rReg = benchmarkGPU(
        2, "Register Memory", "Register + Shared",
        h_A, h_B, h_C_cpu, h_C_gpu,
        d_A, d_B, d_C, d_globalSum, d_partialSum, d_finalSum,
        evStart, evStop, N, bytes, gridSize);

    MethodResult results[3] = {rGlobal, rShared, rReg};

    // =====================================================================
    // 6. แสดงผลสำหรับกรอกลงตาราง 1, 2 และ 3
    // =====================================================================
    std::cout << "================= TABLE 1: VECTOR ADDITION (AVG " << NUM_RUNS << " RUNS) =================\n";
    std::cout << std::left
              << std::setw(20) << "Method"
              << std::setw(8)  << "Threads"
              << std::setw(8)  << "Blocks"
              << std::setw(13) << "Time (ms)"
              << std::setw(11) << "Speedup"
              << std::setw(12) << "BW (GB/s)"
              << "Check\n";
    std::cout << std::string(78, '-') << "\n";

    std::cout << std::left << std::setw(20) << "CPU Sequential"
              << std::setw(8) << "-"
              << std::setw(8) << "-"
              << std::fixed << std::setprecision(4) << std::setw(13) << cpuAddMs
              << std::setprecision(2) << std::setw(11) << "1.00x"
              << std::setw(12) << "-"
              << "Baseline\n";

    for (const auto &r : results) {
        double sp = (r.addMs > 0.0) ? (cpuAddMs / r.addMs) : 0.0;
        std::ostringstream spStr;
        spStr << std::fixed << std::setprecision(2) << sp << "x";
        std::cout << std::left << std::setw(20) << r.addLabel
                  << std::setw(8) << BLOCK_SIZE
                  << std::setw(8) << gridSize
                  << std::fixed << std::setprecision(4) << std::setw(13) << r.addMs
                  << std::setw(11) << spStr.str()
                  << std::setprecision(2) << std::setw(12) << r.addBwGBs
                  << (r.mismatches == 0 ? "PASS" : "FAIL") << "\n";
    }

    std::cout << "\n================= TABLE 2: VECTOR REDUCTION (AVG " << NUM_RUNS << " RUNS) ================\n";
    std::cout << std::left
              << std::setw(20) << "Method"
              << std::setw(8)  << "Threads"
              << std::setw(8)  << "Blocks"
              << std::setw(13) << "Time (ms)"
              << std::setw(11) << "Speedup"
              << std::setw(11) << "BW (GB/s)"
              << std::setw(10) << "Sum C"
              << "Check\n";
    std::cout << std::string(86, '-') << "\n";

    std::cout << std::left << std::setw(20) << "CPU Sequential"
              << std::setw(8) << "-"
              << std::setw(8) << "-"
              << std::fixed << std::setprecision(4) << std::setw(13) << cpuRedMs
              << std::setw(11) << "1.00x"
              << std::setw(11) << "-"
              << std::setw(10) << cpuSum
              << "Baseline\n";

    for (const auto &r : results) {
        double sp = (r.redMs > 0.0) ? (cpuRedMs / r.redMs) : 0.0;
        std::ostringstream spStr;
        spStr << std::fixed << std::setprecision(2) << sp << "x";
        bool ok = (r.sumC == cpuSum && r.mismatches == 0);
        std::cout << std::left << std::setw(20) << r.redLabel
                  << std::setw(8) << BLOCK_SIZE
                  << std::setw(8) << gridSize
                  << std::fixed << std::setprecision(4) << std::setw(13) << r.redMs
                  << std::setw(11) << spStr.str()
                  << std::setprecision(2) << std::setw(11) << r.redBwGBs
                  << std::setw(10) << r.sumC
                  << (ok ? "PASS" : "FAIL") << "\n";
    }

    std::cout << "\n================= TOTAL TIME (INCL. H2D & D2H TRANSFER) ==================\n";
    std::cout << "CPU Total (Add+Red) : " << std::fixed << std::setprecision(4)
              << cpuTotalMs << " ms\n\n";
    std::cout << std::left
              << std::setw(18) << "Memory"
              << std::setw(11) << "H2D (ms)"
              << std::setw(12) << "Kernel (ms)"
              << std::setw(11) << "D2H (ms)"
              << std::setw(12) << "Total (ms)"
              << std::setw(10) << "Sp(Kern)"
              << "Sp(Total)\n";
    std::cout << std::string(84, '-') << "\n";
    for (const auto &r : results) {
        std::ostringstream spK, spT;
        spK << std::fixed << std::setprecision(2) << (cpuTotalMs / r.kernelMs) << "x";
        spT << std::fixed << std::setprecision(2) << (cpuTotalMs / r.totalMs) << "x";
        std::cout << std::left << std::setw(18) << r.addLabel
                  << std::fixed << std::setprecision(4)
                  << std::setw(11) << r.h2dMs
                  << std::setw(12) << r.kernelMs
                  << std::setw(11) << r.d2hMs
                  << std::setw(12) << r.totalMs
                  << std::setw(10) << spK.str()
                  << spT.str() << "\n";
    }

    std::cout << "\n================= MEMORY USAGE SUMMARY (FOR TABLE 3) =====================\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Global A+B+C        : " << (3.0 * bytes / (1024.0 * 1024.0))
              << " MiB (" << (3 * bytes) << " bytes)\n";
    std::cout << "Global partialSum   : " << (partialBytes / 1024.0)
              << " KiB (" << partialBytes << " bytes) for Shared/Register Reduction\n";
    std::cout << "Shared per Block    : Add = " << (2 * BLOCK_SIZE * sizeof(int32_t))
              << " B (sA+sB), Reduce = " << (BLOCK_SIZE * sizeof(long long)) << " B (sdata)\n";
    std::cout << "Sample C[0..4]      : ";
    int preview = std::min(N, 5);
    for (int i = 0; i < preview; i++) {
        std::cout << h_C_cpu[i] << (i + 1 < preview ? ", " : "\n");
    }
    std::cout << "==========================================================================\n";

    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_globalSum));
    CUDA_CHECK(cudaFree(d_partialSum));
    CUDA_CHECK(cudaFree(d_finalSum));
    return 0;
}