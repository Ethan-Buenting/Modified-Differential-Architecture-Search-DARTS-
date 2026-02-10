#include "Dense.h"

#include <algorithm>
#include <iostream>
#include <numeric>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

// #ifdef ZEDBOARD
// #include "xllfifo_hw.h"

// // AXI FIFO base + offsets (use the ones from your BSP; names follow the lab handout)
// #ifndef XPAR_AXI_FIFO_0_BASEADDR
// #define XPAR_AXI_FIFO_0_BASEADDR    0x43C00000U  //
// #endif

// #endif

namespace ML {
void DenseLayer::computeNaive(const LayerData& dataIn) const {
    // Keep your variable names
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();

    const LayerData& weightData = getWeightData();
    const LayerData& biasData   = getBiasData();
    LayerData& outputData       = getOutputData();

    const size_t N = inputParams.flat_count();
    const size_t M = outputParams.flat_count();

    auto relu = [](fp32 g) -> fp32 { return g < 0.0f ? 0.0f : g; };

    for (size_t m = 0; m < M; ++m) {
        fp32 sum = 0.0f;

        for (size_t n = 0; n < N; ++n) {
            const size_t wIdx = m * N + n;
            sum += ((const fp32*)dataIn.raw())[n] * ((const fp32*)weightData.raw())[wIdx];
        }

        sum += ((const fp32*)biasData.raw())[m];
        if(activation == Activation::ReLU) { sum = relu(sum); }
        
        outputData.get<fp32>((unsigned)m) = sum;
    }

}

void DenseLayer::computeNaiveQuantized(const LayerData& dataIn) const {
    LayerData& outputData       = getOutputData();
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();
    const size_t N = inputParams.flat_count();
    const size_t M = outputParams.flat_count();

    auto p = ML::DenseLayer::quantize_input_scale(dataIn, N);
    fp32 Si = p.first;
    i8 zi = p.second;
    auto Sw = ML::DenseLayer::quantize_weights_scale(getWeightData(), N*M);
    auto Sb = Si * Sw;
    auto ix = ML::DenseLayer::quantize_input(dataIn, Si, zi, N);
    auto wx = ML::DenseLayer::quantize_weight(getWeightData(), Sw, N*M);
    auto bx = ML::DenseLayer::quantize_bias(getBiasData(), Sb, M);

    // for (fp32 i : ix) {
    //     std::cout << "Quantized value: " + std::to_string(i) + '\n';
    // }

    std::cout
        << "Sw: " + std::to_string(Sw) + '\n'
        << "Si: " + std::to_string(Si) + '\n'
        << "zi: " + std::to_string(zi) + '\n';

    auto relu = [](i32 g, i8 zi) -> i32 { return g < zi ? zi : g; };

    for (size_t m = 0; m < M; ++m) {
        i32 sum = 0;
        i32 sum_wx=0;
        for (size_t n = 0; n < N; ++n) {
            const size_t wIdx = n * M + m;
            sum += static_cast<i32>(ix[n] * wx[wIdx]);
            sum_wx += static_cast<i32>(wx[wIdx]);
        }

        sum += bx[m];
        sum -= sum_wx * static_cast<i32>(zi);
        if(activation == Activation::ReLU) { sum = relu(sum, zi); }
        
        fp32 y = dequantize_single_input(sum, Sb, zi);
        outputData.get<fp32>((unsigned)m) = y;
    }
}

// Compute the convolution using quantization using precomputed quantized values, this is the testing for Lab 6
void DenseLayer::computeQuantized(const LayerData& dataIn) const {
    std::cout << "Into Dense\n";
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();

    const LayerData& weightData = getWeightData();
    const LayerData& biasData   = getBiasData();
    LayerData& outputData       = getOutputData();

    const size_t N = inputParams.flat_count();
    const size_t M = outputParams.flat_count();

    // auto relu = [](i32 g, i8 zi) -> i32 { return g < zi ? zi : g; }; // Done in requant

    for (size_t m = 0; m < M; ++m) {
        i32 sum = 0;
        for (size_t n = 0; n < N; ++n) {
            const size_t wIdx = n * M + m;
            // const size_t wIdx = m * N + n;
            i32 a = static_cast<i32>(reinterpret_cast<const int8_t*>(dataIn.raw())[n]);
            i32 b = static_cast<i32>(reinterpret_cast<const int8_t*>(weightData.raw())[wIdx]);
            sum += a * b;
        }

        // std::cout << "sum: " + std::to_string(sum) + '\n';

        sum += ((const i32*)biasData.raw())[m];
        if(activation == Activation::ReLU) {
            // std::cout << "Requant\n";
            i8 y = requant_single_input(sum, (fp32)quantData.Sb, (fp32)quantData.Si, (i8)quantData.zi);
            // std::cout << "Requant value: " + std::to_string(y) + '\n';
            outputData.get<i8>((unsigned)m) = y;
        } else {
            fp32 y = dequantize_single_input(sum, quantData.Sb, 0);
            outputData.get<fp32>((unsigned)m) = y;
        } 
    }
}

// Compute the convolution using threads
void DenseLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using a tiled approach
void DenseLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using SIMD
void DenseLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution with Zedboard vhdl we designed for lab 3. If ZEDBOARD not detected, false back to computeNaiveQuantized.
// #ifdef ZEDBOARD
// void DenseLayer::computeAccelerated(const LayerData& dataIn) const {
//     LayerData& outputData     = getOutputData();
//     const auto& inputParams   = getInputParams();
//     const auto& outputParams  = getOutputParams();
//     const size_t N = inputParams.flat_count();
//     const size_t M = outputParams.flat_count();

//     // Quantization setup (same as your naive version)
//     auto p = ML::DenseLayer::quantize_input_scale(dataIn, N);
//     fp32 Si = p.first;
//     i8 zi = p.second;
//     auto Sw = ML::DenseLayer::quantize_weights_scale(getWeightData(), N * M);
//     auto Sb = Si * Sw;
//     auto ix = ML::DenseLayer::quantize_input(dataIn, Si, zi, N);
//     auto wx = ML::DenseLayer::quantize_weight(getWeightData(), Sw, N * M);
//     auto bx = ML::DenseLayer::quantize_bias(getBiasData(), Sb, M);

//     // logInfo(std::string("Made it past quantization"));

//     auto relu = [](i32 g, i8 zi) -> i32 { return g < zi ? zi : g; };

//     Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFR_OFFSET, 0x000000A5UL);
//     Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFR_OFFSET, 0x000000A5UL);

//     // --- Outer loop: one neuron (output) at a time ---
//     for (size_t m = 0; m < M; ++m) {
//         i32 sum_wx = 0;
//         // logInfo(std::string("Start of loop"));
//         const ui32 total_bytes = static_cast<ui32>(N) * 4U;
//         // --- Stream N pairs (ix[n], wx[n*M+m]) into MAC ---
//         for (size_t n = 0; n < N; ++n) {
//             const size_t wIdx = n * M + m;
//             const int8_t in_q = ix[n];
//             const int8_t wt_q = wx[wIdx];
//             sum_wx += static_cast<i32>(wt_q);

//             // Pack: upper 8 bits = weight, lower 8 bits = input
//             uint16_t packed16 = static_cast<uint16_t>(
//                 (static_cast<uint8_t>(wt_q) << 8) |
//                 static_cast<uint8_t>(in_q)
//             );

//             uint32_t word32 = static_cast<uint32_t>(packed16);

//             // Write 32 bits (lower 16 used by subset converter)
//             Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFD_OFFSET, word32);

//             // Set TX length before final write to assert TLAST
//             if (n + 1 == N) {
//                 Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TLF_OFFSET, total_bytes);
//             }
//         }

//         // logInfo(std::string("Before spin statement"));
//         // --- Wait for hardware result ---
//         while (Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFO_OFFSET) == 0) { }
//         // logInfo(std::string("After spin statement"));

//         i32 acc_hw = 0;
//         bool done = false;
//         while (!done) {
//             uint32_t len = Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RLF_OFFSET);
//             uint32_t words_now = len & 0x7FFFFFFFUL;
//             for (uint32_t i = 0; i < words_now; i +=4) {
//                 acc_hw = static_cast<i32>(
//                     Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFD_OFFSET)
//                 );
//             }
//             done = ((len >> 31) & 1U);
//         }

//         // --- Zero-point correction, bias, activation ---
//         i32 sum = acc_hw;
//         sum += bx[m];
//         sum -= sum_wx * static_cast<i32>(zi);
//         if (activation == Activation::ReLU) {
//             sum = relu(sum, zi);
//         }

//         // --- Dequantize result ---
//         fp32 y = dequantize_single_input(sum, Sb, zi);
//         outputData.get<fp32>(static_cast<unsigned>(m)) = y;
//     }
// }
// #else
void DenseLayer::computeAccelerated(const LayerData& dataIn) const {
    std::cerr << "ZEDBOARD not detected, falling back to computeNaiveQuantized\n";
    computeNaiveQuantized(dataIn);
}
// #endif

std::pair<fp32, i8> DenseLayer::quantize_input_scale(const LayerData& dataIn, size_t N) {
    const fp32* x = reinterpret_cast<const fp32*>(dataIn.raw());
    if (N == 0) return {1.0f, 0};

    // mean
    fp64 sum = std::accumulate(x, x + N, 0.0);   // double for better accuracy
    fp32 mean = static_cast<float>(sum / static_cast<double>(N));

    // std::cout << "I mean: " + std::to_string(mean) + "\n";

    // max |x - mean|
    fp32 maxAbs = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        fp32 d = std::fabs(x[i] - mean);
        if (d > maxAbs) maxAbs = d;
    }

    // std::cout << "I max: " + std::to_string(maxAbs) + "\n";

    if (maxAbs == 0.0f) return {1.0f, 0};  // degenerate case
    fp32 signed_max = (1 << (NUM_QUANT_BITS - 1)) - 1;
    fp32 Si = signed_max / maxAbs;

    i8 zi = static_cast<i8>(-std::round(mean * Si));
    return {Si, zi};
}

fp32 DenseLayer::quantize_weights_scale(const LayerData& weightData, size_t N) {
    const fp32* w = reinterpret_cast<const fp32*>(weightData.raw());
    if (N == 0) return 1.0f;

    // Find maximum absolute value
    float maxAbs = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        float val = std::fabs(w[i]);
        if (val > maxAbs) maxAbs = val;
    }

    // Prevent division by zero
    if (maxAbs == 0.0f) return 1.0f;

    // Compute scale
    fp32 signed_max = (1 << (NUM_QUANT_BITS - 1)) - 1;
    float Sw =  signed_max / maxAbs;
    return Sw;
}

std::vector<i8> DenseLayer::quantize_input(const LayerData& dataIn, fp32 Si, i8 zi, size_t N) {
    const fp32* x = reinterpret_cast<const fp32*>(dataIn.raw());
    std::vector<i8> ix;
    ix.reserve(N);

    for (size_t i = 0; i < N; ++i) {
        fp32 q = std::round(Si * x[i]) + zi;
        fp32 signed_max = (1 << (NUM_QUANT_BITS - 1)) - 1;
        fp32 signed_min = -1 * (1 << (NUM_QUANT_BITS - 1));
        // std::cout << "signed_min: " + std::to_string(signed_min) + "signed_max: " + std::to_string(signed_max) + '\n';
        q = std::clamp(q, signed_min, signed_max);
        ix.push_back(static_cast<i8>(q));
    }

    return ix;
}

std::vector<i8> DenseLayer::quantize_weight(const LayerData& dataIn, fp32 Sw, size_t N) {
    const fp32* w = reinterpret_cast<const fp32*>(dataIn.raw());
    std::vector<i8> wx;
    wx.reserve(N);

    for (size_t i = 0; i < N; ++i) {
        float q = std::round(Sw * w[i]);
        fp32 signed_max = (1 << (NUM_QUANT_BITS - 1)) - 1;
        fp32 signed_min = -1 * (1 << (NUM_QUANT_BITS - 1));
        q = std::clamp(q, signed_min, signed_max);
        wx.push_back(static_cast<int8_t>(q));
    }
    return wx;
}

std::vector<i32> DenseLayer::quantize_bias(const LayerData& dataIn, fp32 Sb, size_t N) {
    const fp32* b = reinterpret_cast<const fp32*>(dataIn.raw());
    std::vector<i32> bx;
    bx.reserve(N);

    for (size_t i = 0; i < N; ++i) {
        long long qi = std::llround(Sb * b[i]);
        if (qi < static_cast<long long>(INT32_MIN)) qi = INT32_MIN;
        if (qi > static_cast<long long>(INT32_MAX)) qi = INT32_MAX;
        bx.push_back(static_cast<int32_t>(qi));
    }
    return bx;
}

fp32 DenseLayer::dequantize_single_input(const i32 dataIn, fp32 Sb, i8 zi) {
    i32 temp = dataIn - (i32)(zi);
    fp32 Ix = (fp32)temp / Sb;
    return Ix;
}

i8 DenseLayer::requant_single_input(const i32 dataIn, fp32 Sb, fp32 Si_next, i8 zi_next) {
    fp32 combined_scale = Si_next / Sb;
    fp32 requant_value = static_cast<fp32>(dataIn * combined_scale);
    if (requant_value < 0) {
        requant_value = 0;
    }
    requant_value += (fp32)zi_next;
    fp32 signed_min = -128.0;
    fp32 signed_max = 127.0;
    requant_value = std::clamp(requant_value, signed_min, signed_max);
    return static_cast<i8>(requant_value);
}
}  // namespace ML
