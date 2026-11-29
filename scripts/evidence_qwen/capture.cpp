// Capture first-layer head tensors from the pinned llama.cpp b5327 Qwen3 graph.
// Input is UTF-8 text or little-endian int32 token IDs with the suffix .i32.
#include "llama.h"

#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

struct Capture {
    std::string prefix;
    bool save_output;
    int saved = 0;
    bool write_failed = false;
};

enum TensorPart { queries = 1, keys = 2, values = 4, head_output = 8 };

int selected_tensor(const ggml_tensor *tensor, bool save_output) {
    const std::string_view name = ggml_get_name(tensor);
    // The graph uses the same names before and after rotary encoding.
    if (name == "Qcur-0" && tensor->op == GGML_OP_ROPE) return queries;
    if (name == "Kcur-0" && tensor->op == GGML_OP_ROPE) return keys;
    if (name == "Vcur-0" && tensor->ne[0] == 128 && tensor->ne[1] == 8) return values;
    if (save_output && name == "kqv_out-0") return head_output;
    return 0;
}

bool store_tensor(ggml_tensor *tensor, bool ask, void *opaque) {
    auto &capture = *static_cast<Capture *>(opaque);
    const int part = selected_tensor(tensor, capture.save_output);
    if (ask) return part != 0;
    if (part == 0) return true;
    if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
        capture.write_failed = true;
        return false;
    }
    std::vector<char> buffer(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, buffer.data(), 0, buffer.size());
    const char *name = ggml_get_name(tensor);
    std::ofstream dest(capture.prefix + "." + name, std::ios::binary);
    dest.write(buffer.data(), buffer.size());
    dest.close();
    if (!dest) {
        capture.write_failed = true;
        return false;
    }
    std::cerr << name;
    for (int axis = 0; axis < 4; ++axis) std::cerr << ' ' << tensor->ne[axis];
    std::cerr << '\n';
    capture.saved |= part;
    const int requested = queries | keys | values | (capture.save_output ? head_output : 0);
    return capture.saved != requested;
}

std::vector<llama_token> input_tokens(const fs::path &path, const llama_vocab *vocab) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("unable to open the input");
    std::string data{std::istreambuf_iterator<char>(stream), {}};
    if (data.empty()) throw std::runtime_error("empty input");
    if (path.extension() == ".i32") {
        if (data.size() % sizeof(llama_token)) throw std::runtime_error("incomplete token ID");
        std::vector<llama_token> result(data.size() / sizeof(llama_token));
        std::memcpy(result.data(), data.data(), data.size());
        for (auto id : result) {
            if (id < 0 || id >= llama_vocab_n_tokens(vocab)) throw std::runtime_error("invalid token ID");
        }
        return result;
    }
    std::vector<llama_token> result(data.size() + 1);
    const int count = llama_tokenize(vocab, data.data(), data.size(), result.data(), result.size(),
                                     false, true);
    if (count <= 0) throw std::runtime_error("tokenization failed");
    result.resize(count);
    return result;
}

int main(int argc, char **argv) {
    static_assert(sizeof(llama_token) == 4 && std::endian::native == std::endian::little);
    if (argc < 4 || argc > 5) {
        std::cerr << "usage: capture model.gguf input.{txt,i32} output-prefix [trace|trace-f32]\n";
        return 2;
    }
    const std::string mode = argc == 5 ? argv[4] : "qkv";
    if (mode != "qkv" && mode != "trace" && mode != "trace-f32") return 2;
    llama_backend_init();
    auto settings = llama_model_default_params();
    settings.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], settings);
    if (!model) return 1;
    int result = 1;
    llama_context *context = nullptr;
    try {
        auto tokens = input_tokens(argv[2], llama_model_get_vocab(model));
        const auto n = tokens.size();
        if (n > llama_model_n_ctx_train(model)) throw std::runtime_error("input exceeds trained context");
        std::ofstream ids(std::string(argv[3]) + ".tokens.i32", std::ios::binary);
        ids.write(reinterpret_cast<const char *>(tokens.data()), sizeof(llama_token) * n);
        ids.close();
        if (!ids) throw std::runtime_error("unable to save token IDs");

        Capture capture{argv[3], mode != "qkv"};
        auto params = llama_context_default_params();
        params.n_ctx = params.n_batch = params.n_ubatch = n;
        params.n_threads = params.n_threads_batch = 1;
        params.flash_attn = mode != "trace-f32";
        params.offload_kqv = false;
        if (mode == "trace-f32") params.type_k = params.type_v = GGML_TYPE_F32;
        params.cb_eval = store_tensor;
        params.cb_eval_user_data = &capture;
        context = llama_init_from_model(model, params);
        if (!context) throw std::runtime_error("unable to create context");
        auto batch = llama_batch_get_one(tokens.data(), n);
        const int status = llama_decode(context, batch);
        const int expected = queries | keys | values | (capture.save_output ? head_output : 0);
        // The observer asks the scheduler to stop once every requested tensor is saved.
        if (capture.write_failed || capture.saved != expected) {
            throw std::runtime_error("incomplete capture, decoder status " + std::to_string(status));
        }
        result = 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
    }
    if (context) llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return result;
}
