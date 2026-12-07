<h1 align="center">
  <strong>
  Megatron-Bridge-das is a patched training library based on 
  <a href="https://github.com/NVIDIA-NeMo/Megatron-Bridge" target="_blank"><strong>Megatron-Bridge</strong></a> .
  <strong>
  <br>
</h1>

## 简介
Megatron-Bridge-das：基于HCU生态的强化学习训练套件，旨在为HCU生态合作伙伴提供强化学习训练解决方案。

## 上游归属与许可证

本仓库是 [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) 的二次开发仓库，以上游固定版本为基线，通过 Git submodule 引入上游源码，并在适配层维护 HYGON 侧修改。

| 项目 | 内容 |
| --- | --- |
| 上游项目 | Megatron-Bridge |
| 上游仓库 | https://github.com/NVIDIA-NeMo/Megatron-Bridge |
| 上游分支 | v0.6.0 |
| 上游 Tag | v0.6.0 |
| 上游 Commit | 51885cf132b2814188b6855c25a8588254274c2a |
| 上游许可证 | Apache-2.0 |
| 上游子模块路径 | 3rdparty/Megatron-Bridge |

上游代码版权归 NVIDIA CORPORATION & AFFILIATES 所有，按 Apache License 2.0 授权；许可证全文见 [3rdparty/Megatron-Bridge/LICENSE](3rdparty/Megatron-Bridge/LICENSE)。

本仓库对上游代码的修改由 HYGON 完成：

Modified by Hygon Information Technology Co., Ltd.

## 第三方源码

本仓库除上游 Megatron-Bridge 外，适配层还包含源自 NVIDIA Megatron-LM 等第三方项目的源码文件，以及随上游一并引入的第三方组件。各组件的项目、仓库 URL、固定 Commit/版本、Copyright、许可证、本地路径和 HYGON 修改情况，统一登记在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

Third-Party components and their source attribution are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 支持模型
|Model                 | Model type            | `pretrain` | `sft` |`peft` |Quick Start|
|:-------------------: | :-------------------: | :--------: | :---: | :---: |:-------: |
|DeepSeek              | DeepSeek-V4-Flash-0731| ✓          | ✓     |✓     |[pretrain](docs/models/deepseek/deepseek-v4-flash.md)/[sft](docs/models/deepseek/deepseek-v4-flash.md)/[peft](docs/models/deepseek/deepseek-v4-flash.md)|
|Gemma3                | Gemma3                | ✓          |       |      |[pretrain](docs/models/gemma/gemma3.md)|
|Gemma4                | Gemma4                | ✓          |       |      |[pretrain](docs/models/gemma/gemma4.md)|
|GLM                   | GLM-5.2               | ✓          | ✓     |      |[pretrain](docs/models/glm/glm5-2.md)/[sft](docs/models/glm/glm5-2.md)|
|GLM                   | GLM-5.3               | ✓          |       |      |[pretrain](docs/models/glm/glm5-3.md)|
|MiniMax               | MiniMax-M3            | ✓          |       |      |[pretrain](docs/models/minimax/minimax-m3.md)|
|Qwen2.5-VL            | Qwen2.5-VL-3B/7B/32B/72B|          | ✓     |      |[sft](docs/models/qwen/qwen2.5-vl.md)|
|Qwen3-VL              | Qwen3-VL-8B/30B-A3B/32B| ✓          | ✓     |      |[pretrain](docs/models/qwen/qwen3-vl.md)/[sft](docs/models/qwen/qwen3-vl.md)|
|Qwen3.5-text          | Qwen3.5-2B/4B/9B/27B/35B|✓         |       |      |[pretrain](docs/models/qwen/qwen3.5-text_pretrain.md)|
|Qwen3.5-vl            | Qwen3.5-2B/4B/9B/27B/35B| ✓        |       |      |[pretrain](docs/models/qwen/qwen35-vl_pretrain.md)|
|Qwen3.8               | Qwen3.8-2.4T-A95B     | ✓          |       |      |[pretrain](docs/models/qwen/qwen3.8-2.4t-a95b.md)|


## UltraEP 专家负载均衡

在使用 BF16、无偏置门控 TE Grouped GEMM 和融合梯度累加的 MoE 训练中，给 `run_recipe.py` 增加以下参数即可启用 UltraEP。训练环境需安装与当前 Torch 和 DTK 匹配的 `ultra_ep` wheel。未开启时不加载 UltraEP 后端，也不安装其补丁。

```bash
--moe-enable-ultraep --moe-num-redundant-experts-per-rank 2 --moe-ultraep-autotune
```

每个 EP rank 在逻辑专家之外增加两个临时副本。路由器和 checkpoint 保持逻辑专家数，优化器只更新主专家。自动调优可选，默认从进程内第 3 个训练步开始。可以用 `--moe-ultraep-autotune-start-iteration` 调整起始步，用 `--moe-ultraep-autotune-grad-reduce-max-sms` 设置正偶数上限。恢复训练时需要再次传入这些启动参数。

使用 EP > 1、ETP = 1、BF16 权重和 FP32 梯度，关闭 CUDA Graph 和 MoE EP 通信重叠。Qwen3 的部分配置默认启用图捕获，可在命令末尾指定 `model.cuda_graph_impl=none model.cuda_graph_scope=[] mixed_precision.grad_reduce_in_fp32=true ddp.grad_reduce_in_fp32=true`。以下测试采用 `alltoall` 分发。

在仓库根目录执行单节点测试，先初始化仓库固定的两级子模块并配置 Bridge 运行环境。

```bash
B=$PWD/3rdparty/Megatron-Bridge
export PYTHONPATH=$PWD:$PWD/hcu_megatron_bridge/src:$B/src:$B/3rdparty/Megatron-LM:$PYTHONPATH
python3 -m pytest -q tests/unit_tests/hcu/test_ultraep.py

export HSA_USE_SVM=0 HSA_FORCE_FINE_GRAIN_PCIE=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export MAX_NUM_NVL_PEERS=4 ROCSHMEM_BACKEND=ipc ROCSHMEM_HEAP_SIZE=268435456
unset ROCSHMEM_GDA_PROVIDER
export ULTRA_EP_QUOTA_MIN_TOKENS_PER_REPLICA=1 ULTRA_EP_GRAD_REDUCE_DETERMINISTIC=1
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
python3 -m torch.distributed.run --standalone --nproc-per-node=4 tests/functional_tests/ultraep.py
```

功能测试使用两层 GPT、固定热点路由和真实 Bridge 训练步，对照前两步的 loss、有效梯度及分布式 Adam 更新。随后检查调优完成后的训练、分片 checkpoint 键和严格权重加载。运行八卡时将 `MAX_NUM_NVL_PEERS` 和 `--nproc-per-node` 同时改为 8。示例中的 IPC 堆大小仅用于这个小模型。

### Qwen3 训练入口验证

在上述单节点环境下，将 `LOCAL_HF_PATH` 指向本地 Qwen3-30B-A3B 配置和 tokenizer 目录。以下命令使用两层模型、mock 数据和随机初始化权重，运行三步以验证训练入口。完整调优流程由上面的功能测试覆盖。

```bash
export ROCSHMEM_HEAP_SIZE=1073741824 NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
python3 -u -m torch.distributed.run --standalone --nproc-per-node=4 run_recipe.py \
    --model qwen3_30b_a3b --mode pretrain --dataset mock \
    --moe-enable-ultraep --moe-num-redundant-experts-per-rank 2 --moe-ultraep-autotune \
    --max_steps 3 --global_batch_size 8 --micro_batch_size 1 --seq_length 128 \
    mixed_precision.grad_reduce_in_fp32=true ddp.grad_reduce_in_fp32=true model.cuda_graph_impl=none model.cuda_graph_scope=[] \
    model.num_layers=2 model.expert_model_parallel_size=4 model.pipeline_model_parallel_size=1 \
    model.tensor_model_parallel_size=1 model.expert_tensor_parallel_size=1 \
    model.moe_token_dispatcher_type=alltoall model.moe_flex_dispatcher_backend=null \
    model.moe_router_dtype=fp32 model.moe_permute_fusion=false model.moe_router_fusion=false model.gradient_accumulation_fusion=true \
    scheduler.lr_warmup_iters=1 "tokenizer.tokenizer_model=$LOCAL_HF_PATH" \
    logger.log_interval=1 logger.tensorboard_dir=null checkpoint.save=null checkpoint.load=null dataset.num_workers=0 \
    validation.eval_iters=0 validation.eval_interval=100
```
