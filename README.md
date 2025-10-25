# 🧠 GGUF Eval Hub

A reproducible pipeline to **evaluate GGUF models** (like `gemma-2-27b-it`)
using **llama.cpp server** (OpenAI-compatible API) and **lm-evaluation-harness** —
all locally, **no Docker required**.

---

## 🚀 Quick Start

### 1️⃣ Clone and prepare `llama.cpp`

```bash
mkdir -p ~/gguf_server
cd ~/gguf_server

git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
```

### 2️⃣ Build the server (with CUDA)

```bash
mkdir -p build-cuda && cd build-cuda
cmake .. -DLLAMA_BUILD_SERVER=ON -DLLAMA_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
💡 CPU only?
Use:
cmake .. -DLLAMA_BUILD_SERVER=ON -DLLAMA_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
```

### 3️⃣ Download the GGUF model

```bash
hf download bartowski/gemma-2-27b-it-GGUF 
  --include `<span>`"gemma-2-27b-it-Q6_K.gguf"`<span>` 
  --local-dir ~/gguf_server/models 
  --local-dir-use-symlinks False`</code></div>``</div></pre>`
```

### 3️⃣ Download the GGUF model

```bash
hf download bartowski/gemma-2-27b-it-GGUF 
  --include `<span>`"gemma-2-27b-it-Q6_K.gguf"`<span>` 
  --local-dir ~/gguf_server/models 
  --local-dir-use-symlinks False`</code></div>``</div></pre>`
```

ou may need to log in first:

`huggingface-cli login`

### 4️⃣ Start the llama.cpp server

```bash
cd ~/gguf_server/llama.cpp/build-cuda/bin

./llama-server \
  -m ~/gguf_server/models/gemma-2-27b-it-Q6_K.gguf \
  --host 0.0.0.0 --port 8080 \
  --ctx-size 8192 \
  --n-gpu-layers 999 \
  --parallel 2
```

Expected output:

```bash
main: server is listening on http://0.0.0.0:8080
```

### 5️⃣ Test the API (optional)

```bash
curl http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Hello","max_tokens":4,"temperature":0.0,"logprobs":10,"echo":true}'
```

You should see a JSON response containing:

```
"logprobs": { "tokens": [...], "token_logprobs": [...], ... }

```

### 6️⃣ Setup the Python environment

```bash
cd ~/gguf-eval-hub
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 6️⃣ prepare for evaluation

Clone and install the official `lm-evaluation-harness`:

```bash
   git clone https://github.com/EleutherAI/lm-evaluation-harness.git
   cd lm-evaluation-harness
   pip install -e .
   cd lm_eval/tasks
   cp ??/persian_squad .
   cd persian_squad

   
```

### 6️⃣ 🚀 Run Evaluation

```
lm_eval \
  --model gguf \
  --model_args base_url=http://localhost:8080,max_length=8192 \
  --tasks persian_squad \
  --num_fewshot 0 \
  --batch_size 1

```

### 🚀 Run Evaluation

```
| Tasks         | Version | Metric   | Value  |
|----------------|----------|----------|--------|
| persian_squad  | 1        | accuracy | 0.94   |

```
