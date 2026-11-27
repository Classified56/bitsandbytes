#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <sys/resource.h>

using stage_fn = void (*)(int);
static stage_fn stage_callback = nullptr;
extern "C" void phi_set_stage_callback(stage_fn fn) { stage_callback = fn; }
extern "C" int phi_run(int threads, int repeats) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (std::getenv("PHI_PLAIN_WEIGHTS")) mp.use_extra_bufts = false;
    auto *model = llama_model_load_from_file("phi.gguf", mp);
    if (!model) return 1;
    auto *vocab = llama_model_get_vocab(model);
    std::string prompt;
    for (int i=0;i<20;i++) prompt += "Describe how water moves through a river valley and how the seasons affect the landscape. ";
    std::vector<llama_token> ids(1024);
    if (llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),false,false)<256) return 2;
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_ctx=512; cp.n_batch=256; cp.n_ubatch=256;
    auto *ctx=llama_init_from_model(model,cp);
    if (!ctx) return 3;
    auto *batch=llama_batch_ext_init(ctx);
    for (int len : {256}) {
        llama_batch_ext_clear(batch);
        for (int pos=0;pos<len;pos++) {
            auto i=llama_batch_ext_add_token(batch,0,ids[pos]);
            llama_batch_ext_set_pos(batch,i,&pos);
        }
        llama_batch_ext_set_output_logits(batch,len-1,true);
        for (int j=0;j<=repeats;j++) {
            llama_memory_clear(llama_get_memory(ctx),true);
            if (j==1 && stage_callback) stage_callback(1);
            const auto start=std::chrono::steady_clock::now();
            if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)) return 4;
            float *logits=llama_get_logits_ith(ctx,-1);
            const int tok=std::max_element(logits,logits+llama_vocab_n_tokens(vocab))-logits;
            const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if (j==1 && stage_callback) stage_callback(2);
            rusage ru{}; getrusage(RUSAGE_SELF,&ru);
            printf("RESULT %d %d %.3f %d %ld\n",len,j,ms,tok,ru.ru_maxrss); fflush(stdout);
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
