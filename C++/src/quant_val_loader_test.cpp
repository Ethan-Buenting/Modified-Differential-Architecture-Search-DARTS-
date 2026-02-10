/*
    Ethan Buenting
    Nov 2025
    This is a test class for the quantization value loader I created in order parse a json file that holds all of the quantization information for CPRE 5870 Lab 6
*/


// #include "quant_val_loader.h"
// #include <iostream>

// int main() {
//     try {
//         QuantManifest manifest = load_manifest("../../lab1/q8_model_data/manifest.json");

//         std::cout << "Source dir: " << manifest.source_dir << "\n";
//         std::cout << "Dest dir: "   << manifest.dest_dir   << "\n";

//         for (const auto& L : manifest.layers) {
//             std::cout << "\nLayer: " << L.name
//                       << "\n  Weight file: " << L.weight_file
//                       << "\n  Bias file:   " << L.bias_file
//                       << "\n  Weight scale: " << L.weight_scale
//                       << "\n  Input scale:  " << L.input_scale
//                       << "\n  Bias scale:   " << L.bias_scale()
//                       << "\n  Zero point:   " << L.zero_point
//                       << "\n";
//         }
//     } catch (const std::exception& e) {
//         std::cerr << "Error loading manifest: " << e.what() << std::endl;
//     }
// }
