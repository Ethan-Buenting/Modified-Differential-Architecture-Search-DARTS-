#include "Convolutional.h"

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
// #define XPAR_AXI_FIFO_0_BASEADDR    0x43C00000U
// #endif

// #endif

namespace ML {
// --- Begin Student Code ---

// Compute the convolution for the layer data

//Convolutional NAIVE was updated for our final project, others were not
void ConvolutionalLayer::computeNaive(const LayerData& dataIn) const {
    // Keep your variable names
    std::cout << "Start convolution\n";
    LayerParams params = getInputParams();
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();
    const auto& weightParams   = getWeightParams();
    const auto& biasParams     = getBiasParams();
    const auto& weightDims     = weightParams.dims;  // [M,C,R,S]
    const auto& inputDims      = inputParams.dims;   // [H,W,C]
    const auto& outputDims     = outputParams.dims;  // [P,Q,M]
    const auto& biasDims       = biasParams.dims;    // [M]

    const size_t P = outputDims[1];
    const size_t Q = outputDims[2];
    size_t M = weightDims[0];
    size_t C = weightDims[1];
    size_t R = weightDims[2];
    size_t S = weightDims[3];

    // Padding to keep images same size as convolutional input
    size_t pad = (R - 1) / 2;
    size_t stride = 1;

    auto steps = [](const std::vector<size_t>& d) {
        std::vector<size_t> s(d.size(), 1);
        for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
        return s;
    };

    const auto inputStep  = steps(inputDims);   // [H,W,C]
    const auto outputStep = steps(outputDims);  // [P,Q,K]
    const auto weightStep = steps(weightDims);  // [R,S,C,K]
    const auto biasStep   = steps(biasDims);    // [K]

    const LayerData& weightData = getWeightData();
    const LayerData& biasData   = getBiasData();
    LayerData& outputData       = getOutputData();

    auto relu = [](fp32 g) -> fp32 { return g < 0.0f ? 0.0f : g; };

    // for (size_t p = 0; p < P; ++p) {
    //     for (size_t q = 0; q < Q; ++q) {
    //         for (size_t m = 0; m < M; ++m) {
    //             fp32 sum = 0.0f;
    //             for (size_t c = 0; c < C; ++c) {
    //                 for (size_t r = 0; r < R; ++r) {
    //                     int h = ((int)p * (int)stride) + (int)r - (int)pad;
    //                     for (size_t s = 0; s < S; ++s) {
    //                         int w = ((int)q * (int)stride) + (int)s - (int)pad;
    //                         if (h >= 0 && h < (int)inputDims[1] && w >=0 && w < (int)inputDims[2]) {
    //                             const size_t inIdx = c*inputStep[0]+h*inputStep[1]+w*inputStep[2];
    //                             const size_t wIdx = m*weightStep[0]+c*weightStep[1]+r*weightStep[2]+s*weightStep[3];
    //                             sum += ((const fp32*)dataIn.raw())[inIdx]*((const fp32*)weightData.raw())[wIdx];
    //                         }
    //                     }
    //                 }
    //             }
    //             sum += ((const fp32*)biasData.raw())[m*biasStep[0]];
    //             sum = relu(sum);
    //             const size_t outIdx = m*outputStep[0]+p*outputStep[1]+q*outputStep[2];

    //             outputData.get<fp32>(static_cast<unsigned>(outIdx)) = sum;
    //         }
    //     }
    // }

    // Inside ConvolutionalLayer.cpp -> computeNaive
// ... inside the loops ...

    for (size_t m = 0; m < M; ++m) {
        for (size_t p = 0; p < P; ++p) {
            for (size_t q = 0; q < Q; ++q) {
                
                fp32 sum = 0.0f;
                
                // --- LOOP OVER INPUT CHANNELS & KERNEL ---
                for (size_t c = 0; c < C; ++c) {
                    for (size_t r = 0; r < R; ++r) {
                        for (size_t s = 0; s < S; ++s) {
                            
                            // [Calculations for h, w, indices...]
                            int h = ((int)p * (int)stride) + (int)r - (int)pad;
                            int w = ((int)q * (int)stride) + (int)s - (int)pad;

                            if (h >= 0 && h < (int)inputDims[1] && w >= 0 && w < (int)inputDims[2]) {
                                // ... index math ...
                                size_t inIdx = c*inputStep[0] + h*inputStep[1] + w*inputStep[2];
                                size_t wIdx  = m*weightStep[0] + c*weightStep[1] + r*weightStep[2] + s*weightStep[3];
                                
                                fp32 val = ((const fp32*)dataIn.raw())[inIdx];
                                fp32 wt  = ((const fp32*)weightData.raw())[wIdx];
                                sum += val * wt;
                            }
                        }
                    }
                }
                
                // Add Bias
                fp32 biasVal = ((const fp32*)biasData.raw())[m * biasStep[0]];
                sum += biasVal;

                // Apply ReLU
                sum = relu(sum);
                const size_t outIdx = m*outputStep[0]+p*outputStep[1]+q*outputStep[2];

                outputData.get<fp32>(static_cast<unsigned>(outIdx)) = sum;
            }
        }
    }
}

// Compute the convolutional with quantized data
void ConvolutionalLayer::computeNaiveQuantized(const LayerData& dataIn) const {
    LayerData& outputData      = getOutputData();
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();
    const auto& weightParams   = getWeightParams();
    const auto& biasParams     = getBiasParams();
    const auto& weightDims     = weightParams.dims;  // [R,S,C,K]
    const auto& inputDims      = inputParams.dims;   // [H,W,C]
    const auto& outputDims     = outputParams.dims;  // [P,Q,K]
    const auto& biasDims       = biasParams.dims;    // [K]
    size_t M = weightDims[0];
    size_t C = weightDims[1];
    size_t R = weightDims[2];
    size_t S = weightDims[3];
    const size_t P = outputDims[0];
    const size_t Q = outputDims[1];
    size_t inputParamCount = inputDims[0] * inputDims[1] * inputDims[2];
    size_t weightParamCount = weightDims[0] * weightDims[1] * weightDims[2] * weightDims[3];

    auto steps = [](const std::vector<size_t>& d) {
        std::vector<size_t> s(d.size(), 1);
        for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
        return s;
    };

    const auto inputStep  = steps(inputDims);   // [H,W,C]
    const auto outputStep = steps(outputDims);  // [P,Q,K]
    const auto weightStep = steps(weightDims);  // [R,S,C,K]
    const auto biasStep   = steps(biasDims);    // [K]
    
    auto p = ML::ConvolutionalLayer::quantize_input_scale(dataIn, inputParamCount);
    
    fp32 Si = p.first;
    i8 zi = p.second;
    auto Sw = ML::ConvolutionalLayer::quantize_weights_scale(getWeightData(), weightParamCount);
    auto Sb = Si * Sw;
    auto ix = ML::ConvolutionalLayer::quantize_input(dataIn, Si, zi, inputParamCount);
    auto wx = ML::ConvolutionalLayer::quantize_weight(getWeightData(), Sw, weightParamCount);
    auto bx = ML::ConvolutionalLayer::quantize_bias(getBiasData(), Sb, biasDims[0]);

    std::cout
        << "Sw: " + std::to_string(Sw) + '\n'
        << "Si: " + std::to_string(Si) + '\n'
        << "zi: " + std::to_string(zi) + '\n';

    auto relu = [](i32 g, i8 zi) -> i32 { return g < zi ? zi : g; };

    for (size_t p = 0; p < P; ++p) {
        for (size_t q = 0; q < Q; ++q) {
            for (size_t m = 0; m < M; ++m) {
                i32 sum = 0;
                i32 sum_wx = 0;
                for (size_t c = 0; c < C; ++c) {
                    for (size_t r = 0; r < R; ++r) {
                        const size_t h = p + r; // Up + r  U=1
                        for (size_t s = 0; s < S; ++s) {
                            const size_t w = q + s; // Uq + s U=1
                            const size_t inIdx = h*inputStep[0]+w*inputStep[1]+c*inputStep[2];
                            const size_t wIdx = m*weightStep[0]+c*weightStep[1]+r*weightStep[2]+s*weightStep[3];
                            sum += static_cast<i32>(ix[inIdx]*wx[wIdx]);
                            sum_wx += static_cast<i32>(wx[wIdx]);
                        }
                    }
                }
                sum += bx[m*biasStep[0]];
                sum -= sum_wx * static_cast<i32>(zi);
                sum = relu(sum, zi);

                fp32 y = dequantize_single_input(sum, Sb);

                const size_t outIdx = p*outputStep[0]+q*outputStep[1]+m*outputStep[2];
                outputData.get<fp32>(static_cast<unsigned>(outIdx)) = y;
            }
        }
    }
}

// Compute the convolution using quantization using precomputed quantized values, this is the testing for Lab 6
void ConvolutionalLayer::computeQuantized(const LayerData& dataIn) const {

    std::cout << "Into convolutional\n";
    
    LayerData& outputData      = getOutputData();
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();
    const auto& weightParams   = getWeightParams();
    const auto& biasParams     = getBiasParams();
    const auto& weightDims     = weightParams.dims;  // [M,R,S,C]
    const auto& inputDims      = inputParams.dims;   // [H,W,C]
    const auto& outputDims     = outputParams.dims;  // [P,Q,M]
    const auto& biasDims       = biasParams.dims;    // [M]
    size_t M = weightDims[0];
    size_t C = weightDims[1];
    size_t R = weightDims[2];
    size_t S = weightDims[3];
    const size_t P = outputDims[0];
    const size_t Q = outputDims[1];

    // std::cout
    //     << "M: " + std::to_string(M)
    //     << " R: " + std::to_string(R)
    //     << " S: " + std::to_string(S)
    //     << " C: " + std::to_string(C)
    //     << " P: " + std::to_string(P)
    //     << " Q: " + std::to_string(Q) + '\n';

    auto steps = [](const std::vector<size_t>& d) {
        std::vector<size_t> s(d.size(), 1);
        for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
        return s;
    };

    const auto inputStep  = steps(inputDims);   // [H,W,C]
    const auto outputStep = steps(outputDims);  // [P,Q,M]
    const auto weightStep = steps(weightDims);  // [M,R,S,C]
    const auto biasStep   = steps(biasDims);    // [M]

    const LayerData& weightData = getWeightData();
    const LayerData& biasData   = getBiasData();
    // auto relu = [](i32 g, i8 zi) -> i32 { return g < zi ? zi : g; }; // Done in requant function

    // Sanity Checks
    assert(dataIn.getParams().elementSize == sizeof(int8_t));
    assert(weightData.getParams().elementSize == sizeof(int8_t));
    size_t totalInputs = inputDims[0] * inputDims[1] * inputDims[2];
    size_t totalWeights = M * R * S * C;

    assert(dataIn.getParams().flat_count() >= totalInputs);
    assert(weightData.getParams().flat_count() >= totalWeights);



    for (size_t p = 0; p < P; ++p) {
        for (size_t q = 0; q < Q; ++q) {
            for (size_t m = 0; m < M; ++m) {
                i32 sum = 0;
                // i32 sum_wx = 0; // Shouldn't need because zero point correction is now done in bias
                for (size_t c = 0; c < C; ++c) {
                    for (size_t r = 0; r < R; ++r) {
                        const size_t h = p + r; // Up + r  U=1
                        for (size_t s = 0; s < S; ++s) {
                            const size_t w = q + s; // Uq + s U=1
                            const size_t inIdx = h*inputStep[0]+w*inputStep[1]+c*inputStep[2];
                            const size_t wIdx = m*weightStep[0]+c*weightStep[1]+r*weightStep[2]+s*weightStep[3];
                            i32 a = static_cast<i32>(reinterpret_cast<const int8_t*>(dataIn.raw())[inIdx]);
                            i32 b = static_cast<i32>(reinterpret_cast<const int8_t*>(weightData.raw())[wIdx]);
                            sum += a * b;
                            // sum_wx += static_cast<i32>(((const i8*)weightData.raw())[wIdx]); // Same as variable declaration
                        }
                    }
                }
                sum += ((const i32*)biasData.raw())[m*biasStep[0]];
                // sum -= sum_wx * static_cast<i32>(zi); // This should be added into the bias during the python precompute
                // sum = relu(sum, 0); // This is going to be done in the requantize function

                i8 y = requant_single_input(sum, (fp32)quantData.Sb, (fp32)quantData.Si, (i8)quantData.zi);

                const size_t outIdx = p*outputStep[0]+q*outputStep[1]+m*outputStep[2];
                outputData.get<i8>(static_cast<unsigned>(outIdx)) = y;
            }
        }
    }

    std::cout << "Conv done\n";
}

// Compute the convolution using threads
void ConvolutionalLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using a tiled approach
void ConvolutionalLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using SIMD
void ConvolutionalLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution with Zedboard vhdl we designed for lab 3. If no ZEDBOARD, falls back to computeNaiveQuantized.
// #ifdef ZEDBOARD
// void ConvolutionalLayer::computeAccelerated(const LayerData& dataIn) const {
//     logInfo(std::string("Made it to the inside of compute Accelerated"));
//     LayerData& outputData      = getOutputData();
//     const auto& inputParams    = getInputParams();
//     const auto& outputParams   = getOutputParams();
//     const auto& weightParams   = getWeightParams();
//     const auto& biasParams     = getBiasParams();

//     const auto& weightDims = weightParams.dims;  // [R,S,C,K]
//     const auto& inputDims  = inputParams.dims;   // [H,W,C]
//     const auto& outputDims = outputParams.dims;  // [P,Q,K]
//     const auto& biasDims   = biasParams.dims;    // [K]

//     size_t C = inputDims[2];
//     size_t R = weightDims[0];
//     size_t S = weightDims[1];
//     size_t K = weightDims[3];
//     const size_t P = outputDims[0];
//     const size_t Q = outputDims[1];
//     size_t inputParamCount = inputDims[0] * inputDims[1] * inputDims[2];
//     size_t weightParamCount = weightDims[0] * weightDims[1] * weightDims[2] * weightDims[3];

//     auto steps = [](const std::vector<size_t>& d) {
//         std::vector<size_t> s(d.size(), 1);
//         for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
//         return s;
//     };
//     const auto inputStep  = steps(inputDims);   // [H,W,C]
//     const auto outputStep = steps(outputDims);  // [P,Q,K]
//     const auto weightStep = steps(weightDims);  // [R,S,C,K]
//     const auto biasStep   = steps(biasDims);    // [K]

//     auto p  = ML::ConvolutionalLayer::quantize_input_scale(dataIn, inputParamCount);
//     fp32 Si = p.first;  
//     i8 zi = p.second;
//     auto Sw = ML::ConvolutionalLayer::quantize_weights_scale(getWeightData(), weightParamCount);
//     auto Sb = Si * Sw;
//     auto ix = ML::ConvolutionalLayer::quantize_input (dataIn, Si, zi, inputParamCount);
//     auto wx = ML::ConvolutionalLayer::quantize_weight(getWeightData(), Sw, weightParamCount);
//     auto bx = ML::ConvolutionalLayer::quantize_bias  (getBiasData(), Sb, biasDims[0]);

//     // logInfo(std::string("Made past quantization"));

//     // auto wait_rx = [&](uint32_t ms)->bool {
//     //     uint32_t iters = ms * 2000U;
//     //     while (iters--) if (Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFO_OFFSET)) return true;
//     //     return false;
//     // };

    
//     Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFR_OFFSET, 0x000000A5UL);
//     Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFR_OFFSET, 0x000000A5UL);


//     // // ALWAYS poll vacancy before TX
//     // while (Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + 0x0CU /*XLLF_TDFV_OFFSET*/) == 0) { /* wait */ }
    
    
//     // Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFD_OFFSET, 0x00000004UL);
    
//     // Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFD_OFFSET, 0x00000005UL);
    
//     // Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFD_OFFSET, 0x00000006UL);

//     // Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TLF_OFFSET, 0x0000000CU);

//     // Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFD_OFFSET, 0x00000003UL);


//     // if (!wait_rx(200)) {
//     //     const ui32 rdfo = Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFO_OFFSET);
//     //     const ui32 rlf  = Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RLF_OFFSET);
//     //     char msg[128];
//     //     std::sprintf(msg, "SMOKE FAIL: no RX. RLF=0x%08X RDFO=%u (MAC TREADY? wiring? base?)", rlf, rdfo);
//     //     logError(std::string(msg));
//     //     return;
//     // }

//     // // Drain the one framed word
//     // const ui32 rlen = Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RLF_OFFSET);
//     // const ui32 nB   = (rlen & 0x7FFFFFFFU);
//     // const bool last = ((rlen >> 31) & 1U) != 0;
//     // ui32 val = 0;
//     // for (ui32 b = 0; b < nB; b += 4U) val = Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFD_OFFSET);

//     // char msg[128];
//     // std::sprintf(msg, "SMOKE PASS: nB=%u last=%d val=0x%08X", nB, last, val);
//     // logInfo(std::string(msg));
    
//     auto relu = [](i32 g, i8 zi) -> i32 { return g < zi ? zi : g; };

//     // --- For each output channel/spatial position, stream one packet and read one acc ---
//     for (size_t m = 0; m < K; ++m) {
//         for (size_t p = 0; p < P; ++p) {
//             for (size_t q = 0; q < Q; ++q) {

//                 // Build the packet: collect R*S*C pairs and track sum_wx for zero-point correction
//                 i32 sum_wx = 0;
//                 size_t N = R * S * C;
//                 // logInfo(std::string("N: ") + std::to_string(N));
//                 const ui32 total_bytes = static_cast<ui32>(N) * 4U;
//                 size_t emitted = 0;
                
//                 for (size_t c = 0; c < C; ++c) {
//                     for (size_t r = 0; r < R; ++r) {
//                         const size_t pVal = p + r; // Up + r U=1
//                         for (size_t s = 0; s < S; ++s) {
//                             // logInfo(std::string("Made it to emitted ") + std::to_string(emitted));

//                             const size_t qVal = q + s; // Uq + s U=1
//                             const size_t inIdx = pVal*inputStep[0]+qVal*inputStep[1]+c*inputStep[2];
//                             const size_t wIdx  = r*weightStep[0] + s*weightStep[1] + c*weightStep[2] + m*weightStep[3];
//                             const i8 wq_v = wx[wIdx];
//                             const i8 iq_v = ix[inIdx];
//                             sum_wx += static_cast<i32>(wq_v);

//                             const uint16_t packed16 = pack_wq_iq(wq_v, iq_v);
//                             const uint32_t word32   = static_cast<uint32_t>(packed16);
                            
//                             Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TDFD_OFFSET, word32);

//                             if(emitted + 1 == N) {
//                                 Xil_Out32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_TLF_OFFSET, total_bytes);
//                             }

//                             ++emitted;
//                         }
//                     }
//                 }
                
//                 // logInfo(std::string("before spin statement"));
//                 // --- Receive single int32 accumulator result ---
//                 while (Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFO_OFFSET) == 0) { /* spin */ }

//                 // logInfo(std::string("Made it past the spin statement"));

//                 i32 acc_hw = 0;
//                 while (true) {
//                     const uint32_t read_len  = Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RLF_OFFSET);
//                     for (uint32_t i = 0; i < (read_len & 0x7FFFFFFFUL); i+=4) {
//                         acc_hw = static_cast<i32>(Xil_In32(XPAR_AXI_FIFO_0_BASEADDR + XLLF_RDFD_OFFSET));
//                     }
//                     if (!(read_len & (1 << 31))) {
//                         break; // This is all the data in this packet, done
//                     }
//                 }

//                 // logInfo(std::string("Made it to the end of the hardware section"));

//                 // Zero-point correction + bias (same math as your naive loop)
//                 i32 sum = acc_hw;
//                 sum += bx[m*biasStep[0]];
//                 sum -= sum_wx * static_cast<i32>(zi);

//                 sum = relu(sum, 0);
//                 fp32 y = static_cast<fp32>(sum) / Sb;

//                 const size_t outIdx = p*outputStep[0] + q*outputStep[1] + m*outputStep[2];
//                 outputData.get<fp32>(static_cast<unsigned>(outIdx)) = y;
//             }
//             // logInfo(std::string("Made it to the end of the 2nd nested loop"));
//         }
//         // logInfo(std::string("Made it to the end of the 1st nested loop"));
//     }
//     // logInfo(std::string("Made it to the end of the big loop"));
// }
// #else
void ConvolutionalLayer::computeAccelerated(const LayerData& dataIn) const {
    std::cerr << "ZEDBOARD not detected, falling back to computeNaiveQuantized\n";
    computeNaiveQuantized(dataIn);
}
// #endif


std::pair<fp32, i8> ConvolutionalLayer::quantize_input_scale(const LayerData& dataIn, size_t N) {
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
    // std::cout << "Zero Point: " + std::to_string(zi) + '\n';
    return {Si, zi};
}

fp32 ConvolutionalLayer::quantize_weights_scale(const LayerData& weightData, size_t N) {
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

std::vector<i8> ConvolutionalLayer::quantize_input(const LayerData& dataIn, fp32 Si, i8 zi, size_t N) {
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

std::vector<i8> ConvolutionalLayer::quantize_weight(const LayerData& dataIn, fp32 Sw, size_t N) {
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

std::vector<i32> ConvolutionalLayer::quantize_bias(const LayerData& dataIn, fp32 Sb, size_t N) {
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

fp32 ConvolutionalLayer::dequantize_single_input(const i32 dataIn, fp32 Sb) {
    // i32 temp = dataIn;
    fp32 Ix = dataIn / Sb;
    return Ix;
}

ui16 ConvolutionalLayer::pack_wq_iq(i8 wq, i8 iq) {
    return static_cast<ui16>(
        (static_cast<ui16>(static_cast<ui8>(wq)) << 8) |
         static_cast<ui16>(static_cast<ui8>(iq))
    );
}

i8 ConvolutionalLayer::requant_single_input(const i32 dataIn, fp32 Sb, fp32 Si_next, i8 zi_next) {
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

void ConvolutionalLayer::computeSeparable(const LayerData& dataIn) const {
    LayerParams params = getInputParams();
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();
    const auto& weightParams   = getWeightParams();
    const auto& biasParams     = getBiasParams();
    const auto& weightDims     = weightParams.dims;  // [M,C,R,S]
    const auto& inputDims      = inputParams.dims;   // [H,W,C]
    const auto& outputDims     = outputParams.dims;  // [P,Q,M]
    const auto& biasDims       = biasParams.dims;    // [M]

    const size_t P = outputDims[1];
    const size_t Q = outputDims[2];
    size_t M = weightDims[0];
    // size_t C = weightDims[1]; // Should be 1 for Depthwise
    size_t R = weightDims[2];
    size_t S = weightDims[3];

    size_t pad = (R - 1) / 2;
    size_t stride = 1;
    if (inputDims[1] > outputDims[1]) stride = 2; // Simple stride detection

    auto steps = [](const std::vector<size_t>& d) {
        std::vector<size_t> s(d.size(), 1);
        for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
        return s;
    };

    const auto inputStep  = steps(inputDims);   // [H,W,C]
    const auto outputStep = steps(outputDims);  // [P,Q,K]
    const auto weightStep = steps(weightDims);  // [R,S,C,K]
    const auto biasStep   = steps(biasDims);    // [K]

    const LayerData& weightData = getWeightData();
    const LayerData& biasData   = getBiasData();
    LayerData& outputData       = getOutputData();

    auto relu = [](fp32 g) -> fp32 { return g < 0.0f ? 0.0f : g; };

    for (size_t p = 0; p < P; ++p) {
        for (size_t q = 0; q < Q; ++q) {
            for (size_t m = 0; m < M; ++m) {
                fp32 sum = 0.0f;
                
                // Depthwise: m-th output depends on m-th input (assuming multiplier=1)
                size_t c_in = m; 

                for (size_t r = 0; r < R; ++r) {
                    int h = ((int)p * (int)stride) + (int)r - (int)pad;
                    for (size_t s = 0; s < S; ++s) {
                        int w = ((int)q * (int)stride) + (int)s - (int)pad;
                        if (h >= 0 && h < (int)inputDims[1] && w >=0 && w < (int)inputDims[2]) {
                            const size_t inIdx = c_in*inputStep[0]+h*inputStep[1]+w*inputStep[2];
                            // Weight index: m is filter index, c is 0 (since C=1)
                            const size_t wIdx = m*weightStep[0] + 0*weightStep[1] + r*weightStep[2] + s*weightStep[3];
                            sum += ((const fp32*)dataIn.raw())[inIdx]*((const fp32*)weightData.raw())[wIdx];
                        }
                    }
                }
                sum += ((const fp32*)biasData.raw())[m*biasStep[0]];
                sum = relu(sum);
                const size_t outIdx = m*outputStep[0]+p*outputStep[1]+q*outputStep[2];

                outputData.get<fp32>(static_cast<unsigned>(outIdx)) = sum;
            }
        }
    }
}

}