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

// ---------------- CUDA Kernels (Global Memory) ----------------
// GPU: แต่ละเธรดคำนวณสมาชิก C[i] = A[i] + B[i]
__global__ void vectorAddGlobal(const int32_t *A, const int32_t *B, int32_t *C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

// GPU: รวมสมาชิกของ C ด้วย atomicAdd จากหลายเธรด
__global__ void reduceGlobal(const int32_t *C, unsigned long long *partialSum, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        atomicAdd(&partialSum[0],
                  static_cast<unsigned long long>(static_cast<long long>(C[i])));
    }
}

// ---------------- CSV Loader (แยกไฟล์ A และ B) ----------------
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
    // mode: 0 = ยังไม่เจอข้อมูล, 1 = อ่านทุกตัวเลข, 2 = ตรวจพบ 2 คอลัมน์ต่อบรรทัด
    int mode = 0;
    bool isFirstLine = true;
    std::string line;

    while (std::getline(file, line)) {
        // ตัด UTF-8 BOM ถ้าไฟล์ถูกบันทึกจาก Excel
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

        // ข้ามบรรทัด header หรือบรรทัดที่มีข้อความที่ไม่ใช่ตัวเลข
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
            std::cout << "[Note] " << filename
                      << ": Detected (index, value) format -> using column 2.\n";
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
    std::cout << "GPU Device      : " << prop.name
              << " (Compute Capability " << prop.major << "." << prop.minor << ")\n";

    // 2. อ่านไฟล์ vector_A.csv และ vector_B.csv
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
        std::cerr << "Error: Size mismatch! A has " << h_A.size()
                  << " elements, B has " << h_B.size() << " elements.\n";
        return 1;
    }

    int N = static_cast<int>(h_A.size());
    size_t bytes = static_cast<size_t>(N) * sizeof(int32_t);
    int gridSize = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    std::cout << "Files           : " << fileA << ", " << fileB << "\n";
    std::cout << "Elements (N)    : " << N << " (~"
              << std::fixed << std::setprecision(2) << (2.0 * bytes / (1024.0 * 1024.0))
              << " MB for A+B)\n";

    int preview = std::min(N, 10);
    std::cout << "Sample A[0.." << preview - 1 << "] : ";
    for (int i = 0; i < preview; i++) std::cout << h_A[i] << (i + 1 < preview ? ", " : "\n");
    std::cout << "Sample B[0.." << preview - 1 << "] : ";
    for (int i = 0; i < preview; i++) std::cout << h_B[i] << (i + 1 < preview ? ", " : "\n");

    std::cout << "CUDA Config     : BLOCK_SIZE=" << BLOCK_SIZE
              << ", GRID_SIZE=" << gridSize << ", RUNS=" << NUM_RUNS << "\n\n";

    std::vector<int32_t> h_C_cpu(N, 0);
    std::vector<int32_t> h_C_gpu(N, 0);

    // 3. CPU Sequential Baseline
    volatile int32_t sink = 0;
    double cpuAddTotalMs = 0.0;
    double cpuRedTotalMs = 0.0;
    long long cpuSum = 0;

    // CPU รอบอุ่นเครื่อง: บวกเวกเตอร์และรวมผลลัพธ์ C
    for (int i = 0; i < N; i++) h_C_cpu[i] = h_A[i] + h_B[i];
    for (int i = 0; i < N; i++) cpuSum += h_C_cpu[i];

    for (int r = 0; r < NUM_RUNS; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        // CPU: คำนวณ C[i] = A[i] + B[i] ทีละสมาชิก
        for (int i = 0; i < N; i++) {
            h_C_cpu[i] = h_A[i] + h_B[i];
        }
        auto t1 = std::chrono::high_resolution_clock::now();

        long long sum = 0;
        // CPU: รวมสมาชิกทั้งหมดของเวกเตอร์ C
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

    double cpuAddAvgMs = cpuAddTotalMs / NUM_RUNS;
    double cpuRedAvgMs = cpuRedTotalMs / NUM_RUNS;
    double cpuAllAvgMs = cpuAddAvgMs + cpuRedAvgMs;

    // 4. จองหน่วยความจำบน GPU
    int32_t *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    unsigned long long *d_partialSum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMalloc(&d_partialSum, sizeof(unsigned long long)));

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));

    // GPU รอบอุ่นเครื่อง: สั่งเคอร์เนลบวกเวกเตอร์และรวมผลลัพธ์
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_partialSum, 0, sizeof(unsigned long long)));
    // GPU: เรียกเคอร์เนลคำนวณ C[i] = A[i] + B[i]
    vectorAddGlobal<<<gridSize, BLOCK_SIZE>>>(d_A, d_B, d_C, N);
    // GPU: เรียกเคอร์เนลรวมสมาชิกของ C
    reduceGlobal<<<gridSize, BLOCK_SIZE>>>(d_C, d_partialSum, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. ทดสอบ GPU Global Memory (เฉลี่ย NUM_RUNS รอบ)
    double gpuH2DTotalMs = 0.0;
    double gpuAddTotalMs = 0.0;
    double gpuRedTotalMs = 0.0;
    double gpuD2HTotalMs = 0.0;
    double gpuAllTotalMs = 0.0;
    long long gpuSum = 0;

    for (int r = 0; r < NUM_RUNS; r++) {
        CUDA_CHECK(cudaMemset(d_partialSum, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaDeviceSynchronize());

        float t = 0.0f;
        auto wallStart = std::chrono::high_resolution_clock::now();

        // Host -> Device
        CUDA_CHECK(cudaEventRecord(evStart));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        gpuH2DTotalMs += t;

        // GPU: เรียกเคอร์เนลคำนวณ C[i] = A[i] + B[i]
        CUDA_CHECK(cudaEventRecord(evStart));
        vectorAddGlobal<<<gridSize, BLOCK_SIZE>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        gpuAddTotalMs += t;

        // GPU: เรียกเคอร์เนลรวมสมาชิกทั้งหมดของ C
        CUDA_CHECK(cudaEventRecord(evStart));
        reduceGlobal<<<gridSize, BLOCK_SIZE>>>(d_C, d_partialSum, N);
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        gpuRedTotalMs += t;

        // Device -> Host
        CUDA_CHECK(cudaEventRecord(evStart));
        CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&gpuSum, d_partialSum, sizeof(long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        CUDA_CHECK(cudaEventElapsedTime(&t, evStart, evStop));
        gpuD2HTotalMs += t;

        auto wallEnd = std::chrono::high_resolution_clock::now();
        gpuAllTotalMs += std::chrono::duration<double, std::milli>(wallEnd - wallStart).count();
    }

    double gpuH2DAvgMs = gpuH2DTotalMs / NUM_RUNS;
    double gpuAddAvgMs = gpuAddTotalMs / NUM_RUNS;
    double gpuRedAvgMs = gpuRedTotalMs / NUM_RUNS;
    double gpuD2HAvgMs = gpuD2HTotalMs / NUM_RUNS;
    double gpuKernelAvgMs = gpuAddAvgMs + gpuRedAvgMs;
    double gpuTotalAvgMs = gpuAllTotalMs / NUM_RUNS;

    // Effective Memory Bandwidth (GB/s)
    double addBwGBs = (gpuAddAvgMs > 0.0) ? (3.0 * bytes) / (gpuAddAvgMs * 1e6) : 0.0;
    double redBwGBs = (gpuRedAvgMs > 0.0) ? (1.0 * bytes) / (gpuRedAvgMs * 1e6) : 0.0;

    // Speedup
    double addSpeedup = (gpuAddAvgMs > 0.0) ? (cpuAddAvgMs / gpuAddAvgMs) : 0.0;
    double redSpeedup = (gpuRedAvgMs > 0.0) ? (cpuRedAvgMs / gpuRedAvgMs) : 0.0;
    double kernelSpeedup = (gpuKernelAvgMs > 0.0) ? (cpuAllAvgMs / gpuKernelAvgMs) : 0.0;
    double totalSpeedup = (gpuTotalAvgMs > 0.0) ? (cpuAllAvgMs / gpuTotalAvgMs) : 0.0;

    // 6. ตรวจสอบความถูกต้อง
    int mismatches = 0;
    for (int i = 0; i < N; i++) {
        if (h_C_cpu[i] != h_C_gpu[i]) mismatches++;
    }

    // 7. แสดงผลลัพธ์
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "================ RESULTS (AVG " << NUM_RUNS << " RUNS) ================\n";
    std::cout << "[Vector Addition Result]\n";
    std::cout << "  Sample C[0.." << preview - 1 << "] (A+B) : ";
    for (int i = 0; i < preview; i++) {
        std::cout << h_C_gpu[i] << (i + 1 < preview ? ", " : "\n");
    }
    std::cout << "\n";

    std::cout << "[CPU Sequential]\n";
    std::cout << "  Vector Addition Time       : " << cpuAddAvgMs << " ms\n";
    std::cout << "  Vector Reduction Time      : " << cpuRedAvgMs << " ms\n";
    std::cout << "  Total CPU Time             : " << cpuAllAvgMs << " ms\n";
    std::cout << "  Sum C (CPU)                : " << cpuSum << "\n\n";

    std::cout << "[GPU Global Memory]\n";
    std::cout << "  H2D Transfer Time (A,B)    : " << gpuH2DAvgMs << " ms\n";
    std::cout << "  Vector Addition Kernel     : " << gpuAddAvgMs << " ms  (BW: "
              << std::setprecision(2) << addBwGBs << " GB/s)\n" << std::setprecision(4);
    std::cout << "  Vector Reduction Kernel    : " << gpuRedAvgMs << " ms  (BW: "
              << std::setprecision(2) << redBwGBs << " GB/s)\n" << std::setprecision(4);
    std::cout << "  D2H Transfer Time (C,Sum)  : " << gpuD2HAvgMs << " ms\n";
    std::cout << "  GPU Kernel Time (Add+Red)  : " << gpuKernelAvgMs << " ms\n";
    std::cout << "  GPU Total Time (incl. Mem) : " << gpuTotalAvgMs << " ms\n";
    std::cout << "  Sum C (GPU)                : " << gpuSum << "\n\n";

    std::cout << "[Speedup vs CPU]\n";
    std::cout << std::setprecision(2);
    std::cout << "  Addition (Kernel only)     : " << addSpeedup << "x\n";
    std::cout << "  Reduction (Kernel only)    : " << redSpeedup << "x\n";
    std::cout << "  Overall (Kernel only)      : " << kernelSpeedup << "x\n";
    std::cout << "  Overall (incl. Transfer)   : " << totalSpeedup << "x\n\n";

    std::cout << "[Verification]\n";
    std::cout << "  Vector C mismatches        : " << mismatches << "\n";
    std::cout << "  Sum C Match                : " << ((cpuSum == gpuSum && mismatches == 0) ? "PASS" : "FAIL") << "\n";
    std::cout << "====================================================================\n";

    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_partialSum));
    return 0;
}