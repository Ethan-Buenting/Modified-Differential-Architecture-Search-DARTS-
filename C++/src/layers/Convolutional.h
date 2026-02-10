#pragma once

#include "../QuantData.h"
#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
class ConvolutionalLayer : public Layer {
   public:
    ConvolutionalLayer(const LayerParams inParams, const LayerParams outParams, const LayerParams weightParams, const LayerParams biasParams)
        : Layer(inParams, outParams, LayerType::CONVOLUTIONAL),
          weightParam(weightParams),
          weightData(weightParams),
          biasParam(biasParams),
          biasData(biasParams) {}

    // Getters
    const LayerParams& getWeightParams() const { return weightParam; }
    const LayerParams& getBiasParams() const { return biasParam; }
    const LayerData& getWeightData() const { return weightData; }
    const LayerData& getBiasData() const { return biasData; }

    // Allocate all resources needed for the layer & Load all of the required data for the layer
    virtual void allocLayer() override {
        Layer::allocLayer();
        weightData.loadData();
        biasData.loadData();
    }

    // Fre all resources allocated for the layer
    virtual void freeLayer() override {
        Layer::freeLayer();
        weightData.freeData();
        biasData.freeData();
    }

    // Virtual functions
    virtual void computeNaive(const LayerData& dataIn) const override;
    virtual void computeNaiveQuantized(const LayerData& dataIn) const override;
    virtual void computeQuantized(const LayerData& dataIn) const override;
    virtual void computeThreaded(const LayerData& dataIn) const override;
    virtual void computeTiled(const LayerData& dataIn) const override;
    virtual void computeSIMD(const LayerData& dataIn) const override;
    virtual void computeAccelerated(const LayerData& dataIn) const override;
    virtual void computeSeparable(const LayerData& dataIn) const override;

    // Helper function for quantization
    static std::pair<fp32, i8> quantize_input_scale(const LayerData& dataIn, size_t N);
    static fp32 quantize_weights_scale(const LayerData& weightData, size_t N);
    static std::vector<i8> quantize_input(const LayerData& dataIn, fp32 Si, i8 zi, size_t N);
    static std::vector<i8> quantize_weight(const LayerData& dataIn, fp32 Sw, size_t N);
    static std::vector<i32> quantize_bias(const LayerData& dataIn, fp32 Sb, size_t N);
    static fp32 dequantize_single_input(const i32 dataIn, fp32 Sb);

    // Helper function to pack weight and activation for hardware Lab 3
    static ui16 pack_wq_iq(i8 wq, i8 iq);

    // Requant function for lab 6
    static i8 requant_single_input(const i32 dataIn, fp32 Sb, fp32 Si_next, i8 zi_next);

    // Better function for quantization that is used for requant in lab 6
    // Uses current layer bias scale, next layer activation scale, current layer zero point
    void setQuant(fp32 Sb, fp32 Si, i8 zi) override {
        QuantData temp;
        temp.Sb = Sb;
        temp.Si = Si;
        temp.zi = zi;
        quantData = temp;
    }

   private:
    LayerParams weightParam;
    LayerData weightData;

    LayerParams biasParam;
    LayerData biasData;

    QuantData quantData;
};

}  // namespace ML
