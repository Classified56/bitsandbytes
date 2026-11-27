#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

// stage, input length, repetition, warmup flag, elapsed ms, token, logits, vocab.
using request_callback = void (*)(int, int, int, int, double, int, const float *, int);

extern "C" int phi_benchmark_run(
    const char * model_path,
    const char * prompt_text,
    const int * lengths,
    int n_lengths,
    int warmups,
    int runs,
    int threads,
    request_callback callback) {
    if (!model_path || !prompt_text || !lengths || !callback || n_lengths < 1 ||
        warmups < 0 || runs < 1 || threads < 1) {
        return 10;
    }
    const int max_length = *std::max_element(lengths, lengths + n_lengths);
    if (max_length < 1) return 11;

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(model_path, model_params);
    if (!model) return 12;

    const auto * vocab = llama_model_get_vocab(model);
    const std::string prompt(prompt_text);
    std::vector<llama_token> ids(prompt.size() + 16);
    const int token_count = llama_tokenize(
        vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), false, false);
    if (token_count < max_length) {
        llama_model_free(model);
        llama_backend_free();
        return 13;
    }

    auto params = llama_context_default_params();
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.n_ctx = std::max(512, max_length + 1);
    params.n_batch = max_length;
    params.n_ubatch = max_length;
    auto * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return 14;
    }
    auto * batch = llama_batch_ext_init(ctx);
    int result = 0;
    for (int li = 0; li < n_lengths && result == 0; ++li) {
        const int length = lengths[li];
        if (length < 1) {
            result = 15;
            break;
        }
        llama_batch_ext_clear(batch);
        for (int pos = 0; pos < length; ++pos) {
            const auto index = llama_batch_ext_add_token(batch, 0, ids[pos]);
            llama_batch_ext_set_pos(batch, index, &pos);
        }
        llama_batch_ext_set_output_logits(batch, length - 1, true);
        for (int rep = 0; rep < warmups + runs; ++rep) {
            const int is_warmup = rep < warmups;
            const int index = is_warmup ? rep : rep - warmups;
            llama_memory_clear(llama_get_memory(ctx), true);
            callback(1, length, index, is_warmup, 0.0, -1, nullptr, 0);
            const auto start = std::chrono::steady_clock::now();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                result = 16;
                break;
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            const int vocab_size = llama_vocab_n_tokens(vocab);
            const int token = std::max_element(logits, logits + vocab_size) - logits;
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            callback(2, length, index, is_warmup, elapsed_ms, token, logits, vocab_size);
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return result;
}
