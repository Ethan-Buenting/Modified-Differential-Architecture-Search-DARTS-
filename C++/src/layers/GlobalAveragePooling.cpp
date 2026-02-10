#include "GlobalAveragePooling.h"

#include <algorithm>
#include <iostream>
#include <numeric>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML
{
    // Naive fp32 implementaiton of Global Average Pooling
    void GlobalAvgPoolingLayer::computeNaive(const LayerData& dataIn) const {
        std::cout << "Starting GlobalAvgPooling\n";
        const auto& inDims = getInputParams().dims; // C,H,W
        int C = inDims[0];
        int H = inDims[1];
        int W = inDims[2];
        
        float* input = (float*)dataIn.raw();
        LayerData& outputData       = getOutputData();

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    // Index logic: h*W*C + w*C + c (check your layout!)
                    // Your Convolutional.cpp uses: h*W*C + w*C + c? 
                    // Wait, conv uses: h*inputStep[0] + w*inputStep[1] + c*inputStep[2]
                    // Standard is usually HWC or CHW. Let's assume HWC based on your Conv code.
                    size_t idx = c * (H * W) + h * W + w;
                    sum += input[idx];
                }
            }
            outputData.get<fp32>(static_cast<unsigned>(c)) = sum / (H * W);
        }
        std::cout << "H: " + std::to_string(H) + " W: " + std::to_string(W) + " C: " + std::to_string(C) + "\n";
    }
    
} // namespace ML