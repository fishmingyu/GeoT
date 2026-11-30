"""Single-worker KernelAgent baseline with a local model and fit-only test harness."""
import json
import os
import subprocess
import sys
from pathlib import Path

from triton_kernel_agent import TritonKernelAgent
from utils.providers.base import BaseProvider, LLMResponse
from utils.providers.available_models import AVAILABLE_MODELS
from utils.providers.model_config import ModelConfig

MODEL = os.environ.get("GEOT_MODEL", "Qwen2.5-Coder-7B-Instruct")
OUT = Path("/output")


class LocalProvider(BaseProvider):
    def _initialize_client(self):
        pass

    @property
    def name(self):
        return "offline_transformers"

    def is_available(self):
        return True

    def get_response(self, model_name, messages, **kwargs):
        # Single-worker experiment. Atomically reserve one of three numbered calls.
        for i in range(1,4):
            folder = OUT / f"call_{i}"
            try:
                folder.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("fixed three-call budget exhausted")
        # The upstream generation template exposes the test body to the model.
        # Verify the native rendered prompt carries the objective and seed.
        if i == 1:
            required = {"products_spmm":("weighted FP32 sparse","def _spmm("),
                        "chat_decode":("paged grouped-query attention","def _partial("),
                        "chat_moe":("two expert-grouped GEMMs","def _project(")}[os.environ["GEOT_TASK"]]
            rendered = "\n".join(m["content"] for m in messages)
            if any(marker not in rendered for marker in required):
                raise RuntimeError("native generation prompt omitted source task or shared seed")
        (folder/"messages.json").write_text(json.dumps(messages))
        device = os.environ.get("GEOT_INFERENCE_DEVICE","cpu")
        child_env = {**os.environ,"CUDA_VISIBLE_DEVICES":"0" if device=="cuda" else "","OMP_NUM_THREADS":"12"}
        subprocess.run([sys.executable,"/scripts/offline_completion.py","/snapshot",
                        str(folder/"messages.json"),str(folder/"reply.json"),"--limit","1536","--device",device],
                       env=child_env,check=True)
        obj=json.loads((folder/"reply.json").read_text())
        return LLMResponse(content=obj["content"],model=model_name,provider=self.name,
                           usage={k:obj[k] for k in ("prompt_tokens","completion_tokens")})

    def get_multiple_responses(self, model_name, messages, n=1, **kwargs):
        return [self.get_response(model_name,messages,**kwargs) for _ in range(n)]


def main():
    AVAILABLE_MODELS.append(ModelConfig(name=MODEL,provider_classes=[LocalProvider]))
    task = os.environ.get("GEOT_TASK", "products_spmm")
    agent = TritonKernelAgent(num_workers=1, max_rounds=2, log_dir=str(OUT/"session"),
                              model_name=MODEL,preferred_provider=LocalProvider,
                              high_reasoning_effort=False,test_timeout_s=180 if task=="products_spmm" else 1500)
    if task == "products_spmm":
        description = ("Optimize weighted FP32 sparse matrix multiplication on H100 PCIe. "
        "Implement kernel_function(ptr,row,col,val,x,out) in Triton, filling out in-place. "
        "The first three arrays are contiguous int64 CSR row pointers, sorted row IDs and column IDs. "
        "val[E], x[M,F], and out[N,F] are contiguous float32. Compute out[r,:] as "
        "the sum of val[e]*x[col[e],:] over row r. N=out.shape[0]. Fit-domain shapes:\n"+
        Path("/source/tasks/products_spmm/task.yaml").read_text()+"\nCommon correct seed:\n"+
        Path("/source/seed/seed_kernel.py").read_text())
        test = repr(description) + "\n" + Path("/scripts/native_spmm_check.py").read_text()
    elif task == "chat_decode":
        description = (Path("/scripts/decode_task.txt").read_text() +
                       "\nPut the entire implementation in one Python block, including the required top-level "
                       "kernel_function(q,k,v,lens,pages,out), which fills out in-place.\n" +
                       Path("/source/tasks/chat_decode/task.yaml").read_text() + "\nCommon seed:\n" +
                       Path("/source/seed/seed_kernel.py").read_text())
        test = repr(description) + "\n" + Path("/scripts/native_decode_check.py").read_text()
    elif task == "chat_moe":
        description = (Path("/scripts/moe_task.txt").read_text() +
            "\nPut the complete grouped GEMM and kernel_function(x,w1,w2,ids,weights,out,max_count) wrapper into ONE Python code block. "
            "Use from packing import run_moe. Fill the provided output in-place. "
            "For the common run_moe interface construct shape from T=x.shape[0] and C=max_count, "
            "the precomputed maximum over expert counts supplied to both arms.\n" +
            Path("/source/tasks/chat_moe/task.yaml").read_text() +
            "\nShared seed (ddot entry):\n" + Path("/source/commonseed/kernel.py").read_text() +
            "\nShared driver executes routing and projections:\n" +
            Path("/source/commonseed/packing.py").read_text())
        test = repr(description) + "\n" + Path("/scripts/native_decode_check.py").read_text()
    else:
        raise ValueError(task)
    try:
        result=agent.generate_kernel(description,test_code=test,
                                     generate_default_test=False)
        (OUT/"result.json").write_text(json.dumps(result,indent=2))
    finally:
        agent.cleanup()


if __name__=="__main__":
    main()
