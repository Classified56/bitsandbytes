#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct state {
    std::array<std::array<int,16>,32> counts{};
    std::array<int,32> seen{};
};

bool record_router(ggml_tensor *tensor,bool ask,void *userdata) {
    int layer=-1;
    if(sscanf(tensor->name,"ffn_moe_topk-%d",&layer)!=1) return false;
    if(ask) return true;
    auto &s=*static_cast<state *>(userdata);
    assert(layer>=0 && layer<32);
    assert(tensor->type==GGML_TYPE_I32 && tensor->ne[0]==2);
    assert(++s.seen[layer]==1);
    std::vector<char> buffer(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor,buffer.data(),0,buffer.size());
    for(int64_t token=0;token<tensor->ne[1];++token) {
        for(int rank=0;rank<2;++rank) {
            int id;
            memcpy(&id,buffer.data()+token*tensor->nb[1]+rank*tensor->nb[0],sizeof(id));
            assert(id>=0 && id<16);
            ++s.counts[layer][id];
        }
    }
    return true;
}

int main(int argc,char **argv) {
    if(argc!=4) return 1;
    std::ifstream file(argv[2]);
    std::vector<std::string> prompts;
    std::string line;
    while(std::getline(file,line)) prompts.push_back(line);
    assert(prompts.size()==160);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    auto *model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 2;
    auto *vocab=llama_model_get_vocab(model);
    state s;
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=4;
    cp.n_ctx=512;cp.n_batch=cp.n_ubatch=256;
    cp.cb_eval=record_router;cp.cb_eval_user_data=&s;
    auto *ctx=llama_init_from_model(model,cp);
    if(!ctx) return 3;
    auto *batch=llama_batch_ext_init(ctx);
    FILE *out=fopen(argv[3],"wx");
    if(!out) return 4;
    for(int index=0;index<(int)prompts.size();++index) {
        const auto &prompt=prompts[index];
        std::vector<llama_token> ids(prompt.size()+10);
        int total=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),false,false);
        assert(total>=256);
        s={};
        llama_batch_ext_clear(batch);
        for(int pos=0;pos<256;++pos) {
            int i=llama_batch_ext_add_token(batch,0,ids[pos]);
            llama_batch_ext_set_pos(batch,i,&pos);
        }
        llama_batch_ext_set_output_logits(batch,255,true);
        llama_memory_clear(llama_get_memory(ctx),true);
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)) return 5;
        float *logits=llama_get_logits_ith(ctx,-1);
        int tok=std::max_element(logits,logits+llama_vocab_n_tokens(vocab))-logits;
        fprintf(out,"{\"sample_index\":%d,\"first_token\":%d,\"counts\":[",index,tok);
        for(int l=0;l<32;++l) {
            assert(s.seen[l]==1);
            int sum=0;
            fprintf(out,"%s[",l?",":"");
            for(int e=0;e<16;++e) {
                fprintf(out,"%s%d",e?",":"",s.counts[l][e]);sum+=s.counts[l][e];
            }
            assert(sum==(l==31?2:512));
            fprintf(out,"]");
        }
        fprintf(out,"],\"input_ids\":[");
        for(int i=0;i<256;++i) fprintf(out,"%s%d",i?",":"",ids[i]);
        fprintf(out,"]}\n");fflush(out);
        printf("SAMPLE %d / %zu\n",index+1,prompts.size());fflush(stdout);
    }
    fclose(out);llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();
}
