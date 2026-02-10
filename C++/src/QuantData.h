#pragma once
#include "Types.h"

struct QuantData {
    float Sb = 1.f; // The bias scale of the current layer
    float Si = 1.f; // The activation scale of the next layer
    std::int8_t zi = 0;     // The zero point of the current layer
};