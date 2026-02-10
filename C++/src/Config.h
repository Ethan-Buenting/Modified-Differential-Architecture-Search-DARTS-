#pragma once

// Disable all timers
// #define DISABLE_TIMING

#define INFERENCE_TYPE Layer::InfType::NAIVE

#define TINY 1
#define STL10 2

// Define if what database you are running inference with *TINY WIP, STL10 Not fully implemented
#define DATABASE TINY // Options: "TINY", "STL10"

#define NUM_QUANT_BITS 8
// #define QUANTIZE

#ifdef QUANTIZE
    #define VAR_SIZE 1
#else
    #define VAR_SIZE 4
#endif

namespace ML {
namespace Config {
constexpr bool ENABLE_SIMD = false;
constexpr bool FANCY_LOGGING = true;

// Floating Point Compare Epsilon
constexpr float EPSILON = 0.001;
} // namespace Config
} // namespace ML::Config