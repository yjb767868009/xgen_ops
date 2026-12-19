# xgen_ops

PyTorch fusion operators for Huawei Ascend, extracted from xGen V0.7.3.

独立的 Ascend C 推理算子包。8 个默认动态库提供 34 个 PyTorch 算子，保留原有的 `torch.ops` 名称和 Meta 接口。安装和调用无需 xGen、Diffusers、MindIE-SD、VC-Attention 或模型权重。

## 安装

使用 Linux aarch64、CANN Toolkit 和对应的算子包，预先安装匹配的 PyTorch 与 torch_npu。编译需要 CMake 3.20 以上、Make、C++17 和 Ascend C 编译器。参考环境为 Python 3.12、CANN 9.1.0、PyTorch 2.10.0+cpu 和 torch_npu 2.10.0.post4。

在仓库根目录执行以下命令。构建环境需要 setuptools 77.0.3 或更新版本以及 wheel。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
pip install -e .
python -c 'import json; d=json.load(open("xgen_ops/build/native.json")); print(d["compiler_soc"], d["status"])'
```

- **无卡安装**适用于 A2 开发镜像。无需映射 NPU 或宿主驱动。构建脚本读取 CANN 的 910b 算子包标识，核对 Ascend910B2 与 DAV-2201 配置，成功后记录 `compiled_without_device_test`。
- **有卡安装**使用逻辑 0 号设备选择具体型号，编译后运行八库正确性检查。可通过 `ASCEND_RT_VISIBLE_DEVICES` 选择设备。驱动初始化或测试失败会使安装失败。
- **断网构建**可设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS` 使用本地构建依赖。依赖已经装好时，也可使用 `pip install --no-build-isolation --no-deps -e .`。
- **构建 wheel**使用 `pip wheel --no-deps . -w dist`。在匹配的 Python、CANN 和 PyTorch ABI 环境安装。可编辑安装需保留项目目录和构建产物。

## 调用

```python
import torch
import torch_npu
import xgen_ops as ops

torch.npu.set_device(0)
with torch.inference_mode():
    u = torch.randn(1, 97, 256, device="npu", dtype=torch.bfloat16)
    q, scales = ops.swiglu_quant(u)
    print(q.shape, scales.shape)  # [97, 128], [97]
```

| Python 接口 | 用途 |
|---|---|
| `swiglu_quant` | SwiGLU 和逐行动态量化，输入最后一维按 hidden、gate 排列 |
| `gate_residual` | 按索引取门控表并执行 BF16 残差加法 |
| `norm_affine_quant`、`residual_norm_affine_quant` | RMSNorm、仿射变换和逐 token 量化，宽度上限 6144 |
| `partial_rope` | 128 维头中旋转 96 维 |
| `pack_qkv`、`pack_back`、`merge_back` | PHAA7 的 SP4 布局转换，调用方提供输出缓冲 |
| `preprocess` | 双头 Q/K/V 转 FP16 并补齐序列长度 |
| `merge_quant` | PHAA7 回传布局合并并量化 |
| [`xgen_ops.quanta2a_ops`](xgen_ops/quanta2a_ops.py) | 24 个 H3 接口，包括 Q/K 量化、收发打包、VAE 和快速归一化 |

例如 `from xgen_ops import quanta2a_ops` 后可调用 `quanta2a_ops.v_pack_bhsd(v, valid_local)`。分片大小、布局、索引有效性和填充长度由调用方保证。通信组、All-to-All 调度、模型权重和 Attention 后端由框架管理。所有输入应在同一设备。只支持推理。

## 兼容范围

A2 运行时识别 B1、B2、B2C、B3、B4 和 B4-1。A3 要求独立编译且运行型号精确匹配。每个库首次调用或切换设备时校验型号、AIV 和 UB。每次调用根据任务数确定实际分核。`blocks` 和 `H3_NPU_VECTOR_BLOCKS` 只设置上限，取值 1 至 64。型号识别不代表每种设备已通过实测。

保留原有 `torch.ops.h3_*` 命名空间。一个进程只使用一份算子库。已经加载旧版同名库时，请在新进程中使用本包。默认延迟加载，也可用 `xgen_ops.load_all()` 在预热前注册所有默认库。

## 验证

```bash
# 无需设备或 Torch
python -m unittest discover -s tests -v

# 编译完成后，在有匹配运行环境的机器上执行
XGEN_NPU_META=1 python -m unittest discover -s tests -p test_meta.py -v
python -m xgen_ops.smoke
```

烟测先核对八个库的 SHA-256，再检查合成输入的输出值、类型、量化 scale 和浮点有限性。它不会改写无卡构建记录。

新旧版本对照使用 `python tests/compare_builds.py OLD_ROOT NEW_ROOT OUTPUT_DIR`。前两个参数为含编译产物的仓库根目录，也支持旧工程的 `x_base` 目录。输出目录应为新目录。脚本按旧、新、新、旧启动独立进程，在单卡上检查 34 个接口的有效输出字节并记录同步 API 时延。SP8 布局由测试构造，多卡通信和整网性能需要另行验证。

## 来源

参见 [NOTICE](NOTICE.md) 和 [CANN Open Software License Agreement 2.0](LICENSE-CANN.txt)。
