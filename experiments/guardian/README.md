# 在服务器跑 Guardian

在 VerifyBench 根目录用 Bash 执行。需要支持 BF16 的 NVIDIA GPU 和可用的 EGL。数据在服务器生成，不用上传本地文件或配置 API 密钥。

## 创建环境

把前两行改成新环境的安装路径和你要用的 pip 源。下面的路径和地址是示例。

```bash
ENV_DIR="/data/conda/verifybench"
PIP_SOURCE="https://pypi.org/simple"

conda create -y -p "$ENV_DIR" python=3.12 pip
conda activate "$ENV_DIR"

python -m pip install -i "$PIP_SOURCE" \
    mujoco==3.6.0 numpy==2.0.2 pillow==11.1.0 \
    'torch~=2.8.0' 'torchvision~=0.23.0' \
    'transformers~=4.41.2' 'huggingface-hub>=0.36,<1' \
    'accelerate>=0.30,<1' 'peft~=0.10.0' 'timm>=1,<2' einops sentencepiece
```

仿真、下载、推理和评分都用这一个环境。重新登录后，用 `conda activate` 加上实际安装路径即可。

## 生成数据

```bash
export MUJOCO_GL=egl
python -m experiments.mixed.generate --out data/mixed_v1
python -m experiments.guardian.jobs export
```

第一条 Python 命令用 MuJoCo 生成轨迹，第二条导出 60 个两帧请求到 `data/guardian/`。同一批数据只生成一次。

## 下载代码和权重

```bash
source experiments/guardian/revisions.sh
git clone https://github.com/paulpacaud/Guardian-FailCot.git third_party/Guardian-FailCot
git -C third_party/Guardian-FailCot checkout "$GUARDIAN_CODE"
hf download paulpacaud/guardian-vanilla --revision "$GUARDIAN_VANILLA"
```

[Vanilla 权重](https://huggingface.co/paulpacaud/guardian-vanilla/tree/main)约 16 GB。推理直接读取 `hf` 的默认缓存。

## 推理和评分

```bash
python -m experiments.guardian.run
python -m experiments.guardian.jobs score
```

中断后重跑推理命令会跳过已完成的请求。结果在 `results/guardian/metrics-vanilla.json`。释放服务器前保存 `results/guardian/`，如需逐图复现也保存 `data/mixed_v1/`。
