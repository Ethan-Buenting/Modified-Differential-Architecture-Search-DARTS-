#include "Identity.h"

#include <algorithm>
#include <iostream>
#include <numeric>

#include "../Types.h"
#include "../Utils.h"
#include "Layer.h"

namespace ML {
    // Passes forward the data
    void IdentityLayer::computeNaive(const LayerData& dataIn) const {
        std::cout << "Start Identity\n";
        
        LayerData& outputData = getOutputData();
        size_t temp = getInputParams().flat_count();
        for (size_t i = 0; i < temp; i++) {
            outputData.get<fp32>((unsigned)i) = ((const fp32*)dataIn.raw())[i];
        }
    }
    
} // namespace ML