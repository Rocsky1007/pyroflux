1. Download MiniConda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
condabin/conda init --all

2. Creatte ENV
conda create -n qwen2_5 python=3.11
conda activate qwen2_5

3. Install Pytorch
pip install byted-torch==2.5.1.post1 torch==2.5.1 torchvision==2.5.1 torchaudio==2.5.1

4. Install Transformer
pip install transformers -U

5. Others
pip install modelscope
pip install accelerate>=0.26.0

6. PYTHONPATH
/mnt/bn/model-low-quality-hw/pengchenglu.1007/repos/pyroflux
export PYTHONPATH="/mnt/bn/model-low-quality-hw/pengchenglu.1007/repos/pyroflux:$PYTHONPATH"

7. modelscope
modelscope download --model Qwen/Qwen2-VL-7B-Instruct --local_dir ./

8. ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama -v
