#include "quant_val_loader.h"
#include <fstream>
#include <sstream>
#include <string>
#include <cctype>
#include <stdexcept>

// helper: trim leading/trailing spaces
static inline std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    size_t b = s.find_last_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, b - a + 1);
}

// extract "string_value" after a colon
static std::string extract_string(const std::string& line) {
    auto pos = line.find(':');
    if (pos == std::string::npos) return "";
    auto q1 = line.find('"', pos);
    if (q1 == std::string::npos) return "";
    auto q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return line.substr(q1 + 1, q2 - q1 - 1);
}

// extract float/int after a colon
static float extract_float(const std::string& line) {
    auto pos = line.find(':');
    if (pos == std::string::npos) return 0.f;
    std::string rest = trim(line.substr(pos + 1));
    if (!rest.empty() && rest.back() == ',') rest.pop_back();
    return std::stof(rest);
}

static int extract_int(const std::string& line) {
    auto pos = line.find(':');
    if (pos == std::string::npos) return 0;
    std::string rest = trim(line.substr(pos + 1));
    if (!rest.empty() && rest.back() == ',') rest.pop_back();
    return std::stoi(rest);
}

QuantManifest load_manifest(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("Could not open manifest: " + path);

    QuantManifest M;
    std::string line;
    LayerEntry cur;
    bool in_layers = false;
    bool in_layer = false;

    while (std::getline(f, line)) {
        std::string L = trim(line);

        if (L.rfind("\"source_dir\"", 0) == 0)
            M.source_dir = extract_string(L);
        else if (L.rfind("\"dest_dir\"", 0) == 0)
            M.dest_dir = extract_string(L);
        else if (L.rfind("\"layers\"", 0) == 0)
            in_layers = true;
        else if (in_layers && L.front() == '"' && L.find("\":") != std::string::npos && L.find('{') != std::string::npos) {
            // layer name start
            auto q1 = L.find('"');
            auto q2 = L.find('"', q1 + 1);
            cur = LayerEntry{};
            cur.name = L.substr(q1 + 1, q2 - q1 - 1);
            in_layer = true;
        } 
        else if (in_layer) {
            if (L.rfind("\"weight_file\"", 0) == 0)
                cur.weight_file = extract_string(L);
            else if (L.rfind("\"bias_file\"", 0) == 0)
                cur.bias_file = extract_string(L);
            else if (L.rfind("\"weight_scale\"", 0) == 0)
                cur.weight_scale = extract_float(L);
            else if (L.rfind("\"input_act_scale\"", 0) == 0)
                cur.input_scale = extract_float(L);
            else if (L.rfind("\"zero_point\"", 0) == 0)
                cur.zero_point = extract_int(L);
            else if (L == "}," || L == "}") {
                M.layers.push_back(cur);
                in_layer = false;
            }
        }
    }

    return M;
}
