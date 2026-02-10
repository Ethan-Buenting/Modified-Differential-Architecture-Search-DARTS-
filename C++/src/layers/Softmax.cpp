#include "Softmax.h"

#include <algorithm>
#include <iostream>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
// --- Begin Student Code ---

const int U = 2;

// Compute the convultion for the layer data
void SoftmaxLayer::computeNaive(const LayerData& dataIn) const {
    const auto& outputParams   = getOutputParams();
    LayerData& outputData = getOutputData();

    // const size_t P = outputDims[0];
    // const size_t Q = outputDims[1];
    const size_t N = outputParams.flat_count();
    std::cout << "Past getting output params and data\n";

    const fp32* g = (const fp32*)(dataIn.raw());

    fp32 sum = 0.0f;
    for(size_t i=0; i<N; i++){
        fp32 e = std::exp(g[i]);
        outputData.get<fp32>(i) = e;
        sum += e;
    }

    std::cout << "Past first loop\n";

    fp32 invSum = 1.0 /sum;
    for(size_t i=0; i<N; i++){
        fp32 val = outputData.get<fp32>(i);
        outputData.get<fp32>(i) = (val * invSum);
    }

    std::cout << "Past second loop\n";
    
}

void SoftmaxLayer::computeNaiveQuantized(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

// Compute the convolution using quantization using precomputed quantized values, this is the testing for Lab 6
void SoftmaxLayer::computeQuantized(const LayerData& dataIn) const {
    std::cout << "Into Softmax\n";
    computeNaive(dataIn);
}

// Compute the convolution using threads
void SoftmaxLayer::computeThreaded(const LayerData& dataIn) const {
    // TODO: Your Code Here...
    
}

// Compute the convolution using a tiled approach
void SoftmaxLayer::computeTiled(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution using SIMD
void SoftmaxLayer::computeSIMD(const LayerData& dataIn) const {
    // TODO: Your Code Here...
}

// Compute the convolution with Zedboard vhdl we designed for lab 3
void SoftmaxLayer::computeAccelerated(const LayerData& dataIn) const {
    computeNaive(dataIn);
}

}  // namespace ML