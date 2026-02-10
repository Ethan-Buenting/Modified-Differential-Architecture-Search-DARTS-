#include <chrono>
#include <iostream>
#include <sstream>
#include <vector>

#include "Config.h"
#include "Model.h"
#include "quant_val_loader.h"
#include "Types.h"
#include "Utils.h"
#include "layers/Convolutional.h"
#include "layers/Dense.h"
#include "layers/Flatten.h"
#include "layers/Layer.h"
#include "layers/MaxPooling.h"
#include "layers/Softmax.h"

#ifdef ZEDBOARD
#include <file_transfer/file_transfer.h>
#endif

namespace ML {

// Build our ML toy model
Model buildToyModel(const Path modelPath, QuantManifest* qm = nullptr) {
    Model model;

    if (DATABASE == TINY) {
        logInfo("--- Building tiny img Model (CHW Layout) ---");

        // Convolutional Layer to increase channels from 3 to 32 for DARTS model

        // Input: 3x64x64 -> Output: 32x64x64
        model.addLayer<ConvolutionalLayer>(
            LayerParams{sizeof(fp32), {3, 64, 64}},       // CHW Input
            LayerParams{sizeof(fp32), {32, 64, 64}},      // CHW Output
            LayerParams{sizeof(fp32), {32, 3, 3, 3}, modelPath / "stem_conv_w.bin"},
            LayerParams{sizeof(fp32), {32}, modelPath / "stem_conv_b.bin"} 
        );

        // DARTS Layers
        
        // Layer 0: std_conv_3x3 (Stride 1) -> 32x64x64
        model.addLayer<ConvolutionalLayer>(
            LayerParams{sizeof(fp32), {32, 64, 64}},
            LayerParams{sizeof(fp32), {32, 64, 64}},
            LayerParams{sizeof(fp32), {32, 32, 3, 3}, modelPath / "layer0_w.bin"},
            LayerParams{sizeof(fp32), {32}, modelPath / "layer0_b.bin"}
        );

        // Layer 1: max_pool_3x3 (Stride 2) -> 32x32x32
        model.addLayer<MaxPoolingLayer>(
            LayerParams{sizeof(fp32), {32, 64, 64}},
            LayerParams{sizeof(fp32), {32, 32, 32}} 
        );

        // Layer 2: skip_connect -> 32x32x32
        model.addLayer<IdentityLayer>(
            LayerParams{sizeof(fp32), {32, 32, 32}},
            LayerParams{sizeof(fp32), {32, 32, 32}}
        );

        // Layer 3: skip_connect -> 32x32x32
        model.addLayer<IdentityLayer>(
            LayerParams{sizeof(fp32), {32, 32, 32}},
            LayerParams{sizeof(fp32), {32, 32, 32}}

        );

        // Layer 4: max_pool_3x3 (Stride 2) -> 32x16x16
        model.addLayer<MaxPoolingLayer>(
            LayerParams{sizeof(fp32), {32, 32, 32}},
            LayerParams{sizeof(fp32), {32, 16, 16}}
        );

        // Layer 5: std_conv_5x5 (Stride 1) -> 32x16x16
        model.addLayer<ConvolutionalLayer>(
            LayerParams{sizeof(fp32), {32, 16, 16}},
            LayerParams{sizeof(fp32), {32, 16, 16}},
            LayerParams{sizeof(fp32), {32, 32, 5, 5}, modelPath / "layer5_w.bin"},
            LayerParams{sizeof(fp32), {32}, modelPath / "layer5_b.bin"}
        );

        // Layer 6: skip_connect -> 32x16x16
        model.addLayer<IdentityLayer>(
            LayerParams{sizeof(fp32), {32, 16, 16}},
            LayerParams{sizeof(fp32), {32, 16, 16}}
        );

        // Layer 7: max_pool_3x3 (Stride 2) -> 32x8x8
        model.addLayer<MaxPoolingLayer>(
            LayerParams{sizeof(fp32), {32, 16, 16}},
            LayerParams{sizeof(fp32), {32, 8, 8}}
        );

        // Layer 8: std_conv_5x5 (Stride 1) -> 32x8x8
        model.addLayer<ConvolutionalLayer>(
            LayerParams{sizeof(fp32), {32, 8, 8}},
            LayerParams{sizeof(fp32), {32, 8, 8}},
            LayerParams{sizeof(fp32), {32, 32, 5, 5}, modelPath / "layer8_w.bin"},
            LayerParams{sizeof(fp32), {32}, modelPath / "layer8_b.bin"}
        );

        // Layer 9: max_pool_3x3 (Stride 2) -> 32x4x4
        model.addLayer<MaxPoolingLayer>(
            LayerParams{sizeof(fp32), {32, 8, 8}},
            LayerParams{sizeof(fp32), {32, 4, 4}}
        );

        // Final Classifying Layers after DARTS Layers

        // Global Average Pool
        model.addLayer<GlobalAvgPoolingLayer>(
            LayerParams{sizeof(fp32), {32, 4, 4}},
            LayerParams{sizeof(fp32), {32}}
        );

        // Dense
        model.addLayer<DenseLayer>(
            LayerParams{sizeof(fp32), {32}},     
            LayerParams{sizeof(fp32), {200}},    
            LayerParams{sizeof(fp32), {200, 32}, modelPath / "classifier_w.bin"},
            LayerParams{sizeof(fp32), {200}, modelPath / "classifier_b.bin"},
            Activation::None 
        );
        
    } else if (DATABASE == STL10) {
        logInfo("--- Building STL10 Model ---");
        //TODO: Implement STL10 model architecture
    }

    return model;
}

void runBasicTest(const Model& model, const Path& basePath) {
    logInfo("--- Running Basic Test ---");

    // Load an image
    LayerData img = {{sizeof(fp32), {64, 64, 3}, "./data/image_0.bin"}};
    img.loadData();

    // Compare images
    std::cout << "Comparing image 0 to itself (max error): " << img.compare<fp32>(img) << std::endl
              << "Comparing image 0 to itself (T/F within epsilon " << ML::Config::EPSILON << "): " << std::boolalpha
              << img.compareWithin<fp32>(img, ML::Config::EPSILON) << std::endl;

    // Test again with a modified copy
    std::cout << "\nChange a value by 0.1 and compare again" << std::endl;
    
    LayerData imgCopy = img;
    imgCopy.get<fp32>(0) += 0.1;

    // Compare images
    img.compareWithinPrint<fp32>(imgCopy);

    // Test again with a modified copy
    log("Change a value by 0.1 and compare again...");
    imgCopy.get<fp32>(0) += 0.1;

    // Compare Images
    img.compareWithinPrint<fp32>(imgCopy);
}

void runLayerTest(const std::size_t layerNum, const Model& model, const Path& basePath) {
    // Load an image
    logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum + 1) + "---");

    // Construct a LayerData object from a LayerParams one
    // LayerData img(model[layerNum].getInputParams(), test_image_files[layerNum].first);
    // dimVec inDims = {2048};
    Path path = basePath;
    if(layerNum == 0) {
        path = basePath / "image_0.bin";
    } else {
        path = basePath / "image_0_data" / ("layer_" + std::to_string(layerNum - 1) + "_output.bin");
    }
    LayerData img(model[layerNum].getInputParams(), path);
    img.loadData();

    Timer timer("Layer Inference");

    // Debug for lab 3
    logInfo(std::string("Make it starting inference"));

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inferenceLayer(img, layerNum, INFERENCE_TYPE);
    timer.stop();
    
    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(output.getParams(), basePath / "image_0_data" / ("layer_" + std::to_string(layerNum) + "_output.bin"));
    expected.loadData();

    std::cout << "Right before compareWithinPrint() function\n";

    #ifdef QUANTIZE
    output.compareWithinPrint<i8>(expected);
    #else
    output.compareWithinPrint<fp32>(expected);
    #endif
}

void runInferenceTest(const Model& model, const Path& basePath) {
    // Load an image
    logInfo("--- Running Inference Test ---");

    // Construct a LayerData object from a LayerParams one
    LayerData img(model[0].getInputParams(), basePath / "image_0.bin");

    std::cout << "Successfully opened the image\n";

    img.loadData();

    Timer timer("Full Inference");

    // Run inference on the model
    timer.start();
    for (int i=0; i<1; i++){
        std::cout << "Right before inference start\n";
        const LayerData& output = model.inference(img, INFERENCE_TYPE);
        
        std::cout << "After inference\n";
        // Compare the output
        // Construct a LayerData object from a LayerParams one
        LayerData expected(model.getOutputLayer().getOutputParams(), basePath / "image_0_data" / "layer_11_output.bin");
        std::cout << "Created expected layerData object\n";
        expected.loadData();
        std::cout << "loaded expected Data\n";
        output.compareWithinPrint<fp32>(expected);
    }
    timer.stop();
}

// Helper function to grab the labels from metadata.txt from lab 1 images for Inference
static std::vector<int> loadLabels(const Path& metaPath, int expectedCount = 1000) {
    std::vector<int> labels;
    labels.resize(expectedCount, -1);

    std::ifstream in(metaPath);
    if (!in) {
        throw std::runtime_error("Failed to open metadata: " + metaPath);
    }

    std::string line;
    // skip header
    if (!std::getline(in, line)) return labels;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        // tabs or spaces both fine
        for (char& c : line) if (c == '\t') c = ' ';
        std::stringstream ss(line);

        int idx, H, W, C, label;
        std::string dtype;
        if (!(ss >> idx >> H >> W >> C >> label >> dtype)) continue;
        if (0 <= idx && idx < expectedCount) labels[idx] = label;
    }
    return labels;
}

// Function to test validation accuracy of C++ Implementation
void runInferenceAccuracyTest(const Model& model, const Path& basePath) {

    logInfo("--- Running Accuracy Test ---");
    
    const int TEST_COUNT = 100; // Match this to your Python export count
    int results_correct = 0;
    float totalTime = 0.0;

    // 1. Get labels
    Path meta = basePath / "metadata.txt";
    std::vector<int> labels = loadLabels(meta, TEST_COUNT);

    // 2. Run Inference Loop
    for (int i = 0; i < TEST_COUNT; i++) {
        Path path = basePath / ("image_" + std::to_string(i) + ".bin"); 
        
        LayerData img(model[0].getInputParams(), path);
        img.loadData();

        float* raw_data = (float*)img.raw();
        float mean[] = {0.485f, 0.456f, 0.406f};
        float std[]  = {0.229f, 0.224f, 0.225f};
        int Pixels = 64 * 64; // H * W

        for (int c = 0; c < 3; c++) {
            for (int p = 0; p < Pixels; p++) {
                int idx = c * Pixels + p; // CHW Index
                raw_data[idx] = (raw_data[idx] - mean[c]) / std[c];
            }
        }

        Timer timer("Inference Time");
        timer.start();
        const LayerData& output = model.inference(img, INFERENCE_TYPE);
        timer.stop();
        totalTime += timer.getTime();

        if (i == 0) {
            const float* rawOut = (const float*)output.raw();
            std::cout << "\n=== C++ OUTPUT (First 5 Logits) ===\n[ ";
            for(int k=0; k<5; k++) std::cout << rawOut[k] << ", ";
            std::cout << "]\n";
            
            float maxV = -99999.0f;
            int maxI = -1;
            for(int k=0; k<200; k++) { 
                if(rawOut[k] > maxV) { maxV = rawOut[k]; maxI = k; }
            }
            std::cout << "Top Class Index: " << maxI << "\n";
        }

        fp32 best_guess = std::numeric_limits<fp32>::lowest();
        int best_guess_idx = -1;

        const float* outRaw = (const float*)output.raw();
        for(int j = 0; j < 200; j++) {
            if(outRaw[j] > best_guess) {
                best_guess = outRaw[j];
                best_guess_idx = j;
            }
        }

        if (best_guess_idx == labels[i]) {
            results_correct++;
        }

        if (i < 5) {
             std::cout << "Img " << i << ": Pred " << best_guess_idx 
                       << " (Conf: " << best_guess << ") vs Label " << labels[i] 
                       << (best_guess_idx == labels[i] ? " [CORRECT]" : " [WRONG]") << "\n";
        }
    }

    std::cout << "--------------------------------\n";
    std::cout << "Results correct: " << results_correct << " / " << TEST_COUNT << "\n";
    
    fp32 accuracy = static_cast<fp32>(results_correct) / static_cast<fp32>(TEST_COUNT);
    std::cout << "Model Accuracy: " << (accuracy * 100.0f) << "%\n";
    std::cout << "Total Inference Time: " << totalTime << "ms\n";
    std::cout << "Avg Time per Image: " << (totalTime / TEST_COUNT) << "ms\n";
    std::cout << "--------------------------------\n";
}

// void runQuantVSNaive(const Model& model, const Path& basePath, QuantManifest quant) {
//     logInfo("--- Running Quantized vs Naive ---");
//     Path naive_path = basePath / ".." / "data_new";
//     Model naive = buildToyModel(naive_path / "model");

//     LayerData naive_img(naive[0].getInputParams(), naive_path / "image_0.bin");
//     naive_img.loadData();
//     const LayerData& output = naive.inferenceLayer(naive_img, 0, Layer::InfType::NAIVE);

//     LayerData quant_img(model[0].getInputParams(), basePath / "image_0.bin");
//     quant_img.loadData();
//     const LayerData& quant_o = model.inferenceLayer(quant_img, 0, Layer::InfType::QUANTIZED);
// }

void runSignalTrace(Model& model, const Path& basePath) {
    std::cout << "\n=== STARTING SIGNAL TRACE ===\n";
    
    Path imgPath = basePath / "image_0.bin";
    
    LayerData img(model[0].getInputParams(), imgPath);
    img.loadData();

    float* raw = (float*)img.raw();
    float mean[] = {0.485f, 0.456f, 0.406f};
    float std[]  = {0.229f, 0.224f, 0.225f};

    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < 64*64; i++) {
            int idx = c*(64*64) + i;
            raw[idx] = (raw[idx] - mean[c]) / std[c];
        }
    }

    const LayerData* currentInputPtr = &img;

    for(size_t i = 0; i < 13; i++) {
        std::cout << "Running Layer " << i << "... ";

        const LayerData& output = model.inferenceLayer(*currentInputPtr, i, Layer::InfType::NAIVE);
        
        const float* outRaw = (const float*)output.raw();
        size_t count = output.getParams().flat_count();
        
        float maxVal = -10000.0f;
        float sum = 0.0f;
        int nonZeros = 0;
        
        for(size_t k=0; k<count; k++) {
            float v = outRaw[k];
            if(v > maxVal) maxVal = v;
            sum += v;
            if(std::abs(v) > 0.000001f) nonZeros++;
        }
        
        float avg = sum / count;

        std::cout << "[Alive: " << nonZeros << "/" << count << "] "
                  << "Max: " << maxVal << "  Avg: " << avg << "\n";

        if (nonZeros == 0) {
            std::cout << "CRITICAL FAILURE AT LAYER " << i << ": Signal Died (All Zeros)\n";
            exit(0);
        }

        currentInputPtr = &output;
    }
    std::cout << "=== TRACE COMPLETE ===\n";
}

void runTests() {
    // Base input data path (determined from current directory of where you are running the command)
    // Path basePath("data");  // May need to be altered for zedboards loading from SD Cards
    #ifdef QUANTIZE
    Path basePath("data_q"); // Used to upload precomputed quantized values
    #elif DATABASE
    Path basePath("../Python/weights_fused_tiny");
    #else
    Path basePath("data_new");
    #endif

    // Build the model and allocate the buffers
    Model model;
    #ifdef QUANTIZE
    try {
        QuantManifest manifest = load_manifest("data_q/model/manifest.json");
        model = buildToyModel(basePath / "model", &manifest);
    } catch (const std::exception& e) {
        std::cerr << "Error loading manifest: " << e.what() << std::endl;
    }
    #else
    model = buildToyModel(basePath / "model");
    #endif
    model.allocLayers();

    // Run some framework tests as an example of loading data
    // runBasicTest(model, basePath);

    // Run a layer inference test
    // for(int i = 0; i < 1; i++) {
    //     runLayerTest(i, model, basePath);
    // }

    // Run an end-to-end inference test
    // runInferenceTest(model, basePath);

    // Run inference accuracy test with 1000 images from lab 1
    runInferenceAccuracyTest(model, "../Python/val_data_tiny");

    // runSignalTrace(model, "../Python/val_data_tiny");

    // Clean up
    model.freeLayers();
    std::cout << "\n\n----- ML::runTests() COMPLETE -----\n";
}

} // namespace ML

#ifdef ZEDBOARD
extern "C"
int main() {
    try {
        static FATFS fatfs;
        if (f_mount(&fatfs, "/", 1) != FR_OK) {
            throw std::runtime_error("Failed to mount SD card. Is it plugged in?");
        }
        ML::runTests();
    } catch (const std::exception& e) {
        std::cerr << "\n\n----- EXCEPTION THROWN -----\n" << e.what() << '\n';
    }
    std::cout << "\n\n----- STARTING FILE TRANSFER SERVER -----\n";
    FileServer::start_file_transfer_server();
}
#else
int main() {
    ML::runTests();
}
#endif