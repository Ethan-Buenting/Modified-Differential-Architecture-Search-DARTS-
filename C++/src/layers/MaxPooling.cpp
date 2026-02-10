#include "MaxPooling.h"

#include <algorithm>
#include <iostream>
#include <numeric>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
// --- Begin Student Code ---

const int U = 2;

// Compute the convultion for the layer data
void MaxPoolingLayer::computeNaive(const LayerData& dataIn) const {
    std::cout << "Start MaxPool\n";
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();
    const auto& inputDims      = inputParams.dims;   // [H,W,C]
    const auto& outputDims     = outputParams.dims;  // [P,Q,K]

    size_t C = inputDims[0];
    size_t H = inputDims[1];
    size_t W = inputDims[2];

    size_t R = 3;
    size_t S = 3;

    auto steps = [](const std::vector<size_t>& d) {
        std::vector<size_t> s(d.size(), 1);
        for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
        return s;
    };

    const auto inputStep  = steps(inputDims);   // [H,W,C]
    const auto outputStep = steps(outputDims);  // [P,Q,K]
    LayerData& outputData       = getOutputData();

    const size_t P = outputDims[1];
    const size_t Q = outputDims[2];

    size_t pad = (R - 1) / 2;

    for (size_t c = 0; c < C; ++c) {
        for (size_t p = 0; p < P; ++p) {
            for (size_t q = 0; q < Q; ++q) {
                fp32 maxVal = -10000;
                for (size_t r = 0; r < R; ++r) {
                    int h = ((int)p * (int)U) + (int)r - (int)pad;
                    for (size_t s = 0; s < S; ++s) {
                        int w = ((int)q * (int)U) + (int)s - (int)pad;
                        if (h >= 0 && h < (int)H && w >= 0 && w < (int)W) {
                            const size_t inIdx = c * inputStep[0] + h * inputStep[1] + w * inputStep[2];
                            const fp32 v = ((const fp32*)dataIn.raw())[inIdx];
                            if (v > maxVal) maxVal = v;
                        }
                    }
                }

                const size_t outIdx = c * outputStep[0] + p * outputStep[1] + q * outputStep[2];
                outputData.get<fp32>((unsigned)outIdx) = maxVal;
            }
        }
    }
    std::cout << "H: " + std::to_string(H) + " W: " + std::to_string(W) + " C: " + std::to_string(C) + "\n";
}

void MaxPoolingLayer::computeNaiveQuantized(const LayerData& dataIn) const {
    LayerData& outputData = getOutputData();
    const auto& inputParams = getInputParams();
    const auto& outputParams = getOutputParams();
    const auto& inputDims = inputParams.dims;
    const auto& outputDims = outputParams.dims;

    size_t C = inputDims[2];
    size_t R = 2;
    size_t S = 2;

    auto p = ML::MaxPoolingLayer::quantize_input_scale(dataIn, inputParams.flat_count());
    fp32 Si = p.first;
    i8 zi = p.second;
    auto ix = ML::MaxPoolingLayer::quantize_input(dataIn, Si, zi, inputParams.flat_count());

    auto steps = [](const std::vector<size_t>& d) {
        std::vector<size_t> s(d.size(), 1);
        for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
        return s;
    };

    const auto inputStep  = steps(inputDims);   // [H,W,C]
    const auto outputStep = steps(outputDims);  // [P,Q,K]

    const size_t P = outputDims[0];
    const size_t Q = outputDims[1];

    for (size_t c = 0; c < C; ++c) {
        for (size_t p = 0; p < P; ++p) {
            for (size_t q = 0; q < Q; ++q) {
                const size_t in_y0 = static_cast<size_t>(p) * static_cast<size_t>(U);
                const size_t in_x0 = static_cast<size_t>(q) * static_cast<size_t>(U);

                i8 maxVal = ix[
                    (in_y0 * inputStep[0]) + (in_x0 * inputStep[1]) + (c * inputStep[2])
                ];

                for (size_t r = 0; r < R; ++r) {
                    const size_t pVal = in_y0 + r;
                    for (size_t s = 0; s < S; ++s) {
                        const size_t qVal = in_x0 + s;

                        const size_t inIdx = pVal * inputStep[0] + qVal * inputStep[1] + c * inputStep[2];
                        const i8 v = ix[inIdx];
                        if (v > maxVal) maxVal = v;
                    }
                }

                fp32 y = dequantize_single_input(maxVal, Si, zi);
                const size_t outIdx = p * outputStep[0] + q * outputStep[1] + c * outputStep[2];
                outputData.get<fp32>((unsigned)outIdx) = y;
            }
        }
    }
}

// Compute the convolution using quantization using precomputed quantized values, this is the testing for Lab 6
void MaxPoolingLayer::computeQuantized(const LayerData& dataIn) const {
    const auto& inputParams    = getInputParams();
    const auto& outputParams   = getOutputParams();
    const auto& inputDims      = inputParams.dims;   // [H,W,C]
    const auto& outputDims     = outputParams.dims;  // [P,Q,M]
    size_t C = inputDims[2];

    size_t R = 2;
    size_t S = 2;

    auto steps = [](const std::vector<size_t>& d) {
        std::vector<size_t> s(d.size(), 1);
        for (int i = int(d.size()) - 2; i >= 0; --i) s[i] = s[i + 1] * d[i + 1];
        return s;
    };

    const auto inputStep  = steps(inputDims);   // [H,W,C]
    const auto outputStep = steps(outputDims);  // [P,Q,K]
    LayerData& outputData       = getOutputData();

    const size_t P = outputDims[0];
    const size_t Q = outputDims[1];

    for (size_t c = 0; c < C; ++c) {
        for (size_t p = 0; p < P; ++p) {
            for (size_t q = 0; q < Q; ++q) {
                const size_t in_y0 = static_cast<size_t>(p) * static_cast<size_t>(U);
                const size_t in_x0 = static_cast<size_t>(q) * static_cast<size_t>(U);
                i8 maxVal = ((const i8*)dataIn.raw())[
                    (in_y0 * inputStep[0]) + (in_x0 * inputStep[1]) + (c * inputStep[2])
                ];
                
                for (size_t r = 0; r < R; ++r) {
                    const size_t pVal = in_y0 + r;
                    for (size_t s = 0; s < S; ++s) {
                        const size_t qVal = in_x0 + s;

                        const size_t inIdx = pVal * inputStep[0] + qVal * inputStep[1] + c * inputStep[2];
                        const i8 v = ((const i8*)dataIn.raw())[inIdx];
                        if (v > maxVal) maxVal = v;
                    }
                }

                const size_t outIdx = p * outputStep[0] + q * outputStep[1] + c * outputStep[2];
                outputData.get<i8>((unsigned)outIdx) = maxVal;
            }
        }
    }
}

// Compute the convolution using threads
void MaxPoolingLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
    
}

// Compute the convolution using a tiled approach
void MaxPoolingLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using SIMD
void MaxPoolingLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution with Zedboard vhdl we designed for lab 3
void MaxPoolingLayer::computeAccelerated(const LayerData& dataIn) const {
    computeNaiveQuantized(dataIn);
}

std::pair<fp32, i8> MaxPoolingLayer::quantize_input_scale(const LayerData& dataIn, size_t N) {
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

std::vector<i8> MaxPoolingLayer::quantize_input(const LayerData& dataIn, fp32 Si, i8 zi, size_t N) {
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

fp32 MaxPoolingLayer::dequantize_single_input(const i32 dataIn, fp32 Si, i8 zi) {
    i32 temp = dataIn - (i32)zi;
    fp32 Ix = (fp32)temp / Si;
    return Ix;
}
}  // namespace ML