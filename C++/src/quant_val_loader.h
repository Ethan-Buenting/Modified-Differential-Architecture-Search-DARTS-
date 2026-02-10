#pragma once
#include <string>
#include <vector>

struct LayerEntry {
    std::string name;           // e.g., "conv2d 1" or "dense 1"
    std::string weight_file;    // e.g., "conv2d_1_weights.bin"
    std::string bias_file;      // e.g., "conv2d_1_bias.bin"
    float weight_scale = 1.0f;  // s_w
    float input_scale  = 1.0f;  // s_x
    int   zero_point   = 0;     // zp_out

    float bias_scale() const { return weight_scale * input_scale; }
};

struct QuantManifest {
    std::string source_dir;
    std::string dest_dir;
    std::vector<LayerEntry> layers;
};

QuantManifest load_manifest(const std::string& path);