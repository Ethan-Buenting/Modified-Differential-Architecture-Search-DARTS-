// layers/GlobalAvgPooling.h
#pragma once
#include "Layer.h"
namespace ML {
    // Global Average Pooling layer takes images down to a 1x1xC, essentially flattening them for our dense layer to get the infered image
    class GlobalAvgPoolingLayer : public Layer {
    public:
        GlobalAvgPoolingLayer(const LayerParams inParams, const LayerParams outParams) 
            : Layer(inParams, outParams, LayerType::GLOBAL_AVG_POOL) {}

        virtual void computeNaive(const LayerData& dataIn) const override;
        virtual void computeNaiveQuantized(const LayerData& dataIn) const override {}
        virtual void computeQuantized(const LayerData& dataIn) const override {}
        virtual void computeThreaded(const LayerData& dataIn) const override {}
        virtual void computeTiled(const LayerData& dataIn) const override {}
        virtual void computeSIMD(const LayerData& dataIn) const override {}
        virtual void computeAccelerated(const LayerData& dataIn) const override {}
    };
}