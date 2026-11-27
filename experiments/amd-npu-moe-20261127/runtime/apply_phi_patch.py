"""Apply the recorded Phi callback adapter to the pinned llama.cpp tree."""
import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--llama-dir", type=Path, default=os.environ.get("LLAMA_CPP_DIR"))
args = parser.parse_args()
if args.llama_dir is None:
    parser.error("pass --llama-dir or set LLAMA_CPP_DIR")
p = args.llama_dir / "src/llama-graph.cpp"
s = p.read_text()
anchor = "// dedup helpers"
header = r'''
// Local benchmark adapter for the Phi MoE model only.
using phi_fn = void (*)(int, int, int, float *, int *, float *, void *, void *, void *, float *);
static phi_fn phi_callback = nullptr;
extern "C" LLAMA_API void phi_set_callback(phi_fn fn) { phi_callback = fn; }
extern "C" LLAMA_API void phi_unpack(ggml_tensor *w, int expert, float *out) {
    const auto *traits = ggml_get_type_traits(w->type);
    GGML_ASSERT(traits->to_float && ggml_is_contiguous(w));
    traits->to_float((char *)w->data + expert*w->nb[2], out, w->ne[0]*w->ne[1]);
}
static void phi_compute(ggml_tensor *dst, int ith, int, void *) {
    if (ith) return;
    auto **s = dst->src;
    phi_callback(s[0]->ne[1], s[0]->ne[0], s[3]->ne[1], (float*)s[0]->data,
        (int*)s[1]->data, (float*)s[2]->data, s[3], s[4], s[5], (float*)dst->data);
}
'''
anchor2 = '    //call early so that topk-moe can be used'
block = '''
    if (arch == LLM_ARCH_PHIMOE && phi_callback) {
        GGML_ASSERT(n_expert_used == 2 && gate_exps && up_exps && down_exps);
        ggml_tensor *args[] = {ggml_cont(ctx0, cur), ggml_cont(ctx0, selected_experts),
                               ggml_cont(ctx0, weights), gate_exps, up_exps, down_exps};
        return ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1,
                              args, 6, phi_compute, 1, nullptr);
    }
'''
if 'phi_set_callback' not in s:
    assert s.count(anchor) == s.count(anchor2) == 1
    p.write_text(s.replace(anchor,header+'\n'+anchor).replace(anchor2,block+'\n'+anchor2))
