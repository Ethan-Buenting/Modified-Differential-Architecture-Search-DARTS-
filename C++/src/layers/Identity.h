#pragma once
#include "Layer.h"
#include <cstring> // For memcpy

namespace ML {
    // Identity layer is the skip_connect layer from DARTS. Was implemented to keep layer numbering the same. All it does is pass forward the same input.
    class IdentityLayer : public Layer {
    public:
        IdentityLayer(const LayerParams inParams, const LayerParams outParams) 
            : Layer(inParams, outParams, LayerType::IDENTITY) {}

        void computeNaive(const LayerData& dataIn) const override;
        void computeNaiveQuantized(const LayerData& dataIn) const override {}
        void computeQuantized(const LayerData& dataIn) const override {}
        void computeThreaded(const LayerData& dataIn) const override {}
        void computeTiled(const LayerData& dataIn) const override {}
        void computeSIMD(const LayerData& dataIn) const override {}
        void computeAccelerated(const LayerData& dataIn) const override {}
    };

}