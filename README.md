# xgen_ops

PyTorch fusion operators for Huawei Ascend, extracted from xGen V0.7.3.

独立的 Ascend C 推理算子包。8 个默认动态库提供 34 个 PyTorch 算子，保留原有的 `torch.ops` 名称和 Meta 接口。安装和调用无需 xGen、Diffusers、MindIE-SD、VC-Attention 或模型权重。

## 选择与框架匹配的版本

| xGen | xgen_ops 标签 | 默认库 | 接口 | 主要区别 |
|---|---|---:|---:|---|
| [v0.7.1](https://github.com/lightnateriver/xGen/tree/9f49ece64c36c5b1e1fab527ce2df7e02826023d) | [v0.7.1](https://github.com/yjb767868009/xgen_ops/tree/v0.7.1) | 7 | 9 | 原版 A2 算子，分核上限 40 |
| [v0.7.2-temp](https://github.com/lightnateriver/xGen/tree/b8111a07ccc9f6c08b15d24b69c2e89141f5e652) | [v0.7.2](https://github.com/yjb767868009/xgen_ops/tree/v0.7.2) | 8 | 33 | 视频 SP8 分片泛化，支持等长与不等长分片和尾部填充 |
| [V0.7.3](https://github.com/lightnateriver/xGen/tree/f5ace1c6d0ed09b094fd74659e90c953637d4740) | [v0.7.3](https://github.com/yjb767868009/xgen_ops/tree/v0.7.3) | 8 | 34 | 支持 24 个 F5 接口，含 gate-first SwiGLU、图像 RoPE 和本地拆包 |

各版本使用相同的包名和部分相同的 Torch 命名空间。每个环境安装一个版本，切换后重启 Python 进程。建议使用不同源码目录和虚拟环境。切换标签后请重新构建，避免复用旧目录的动态库。

**使用 xGen V0.7.3**　请直接查看[双仓安装和八库接入](#xgen-v073)。只调用算子时按下节安装。

## 单独安装算子

使用 Linux aarch64、CANN Toolkit 和对应的算子包，预先安装匹配的 PyTorch 与 torch_npu。编译需要 CMake 3.20 以上、Make、C++17 和 Ascend C 编译器。参考环境为 Python 3.12、CANN 9.1.0、PyTorch 2.10.0+cpu 和 torch_npu 2.10.0.post4。

已有源码时从仓库根目录执行，跳过前两行。构建环境需要 setuptools 77.0.3 或更新版本以及 wheel。

```bash
git clone --branch v0.7.3 --single-branch https://github.com/yjb767868009/xgen_ops.git
cd xgen_ops
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m pip install -e .
python -c 'import json; d=json.load(open("xgen_ops/build/native.json")); print(d["compiler_soc"], d["status"])'
```

- **无卡安装**适用于 A2 开发镜像。无需映射 NPU 或宿主驱动。构建脚本读取 CANN 的 910b 算子包标识，核对 Ascend910B2 与 DAV-2201 配置，成功后记录 `compiled_without_device_test`。
- **有卡安装**使用逻辑 0 号设备选择具体型号，编译后运行八库正确性检查。可通过 `ASCEND_RT_VISIBLE_DEVICES` 选择设备。驱动初始化或测试失败会使安装失败。
- **断网构建**可设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS` 使用本地构建依赖。依赖已经装好时，也可使用 `pip install --no-build-isolation --no-deps -e .`。
- **构建 wheel**使用 `pip wheel --no-deps . -w dist`。在匹配的 Python、CANN 和 PyTorch ABI 环境安装。可编辑安装需保留项目目录和构建产物。

<a id="xgen-v073"></a>
## 在 xGen V0.7.3 中使用 xgen_ops

使用[独立包适配分支](https://github.com/lightnateriver/xGen/tree/codex/xgen-ops-v073)时，请先检查 xGen 根目录中是否有 `x_base/tests/check_xgen_ops.py`。本节适用于带这个适配层检测脚本的版本。旧版 V0.7.3 请使用下方折叠说明。模型仍调用 `x_base.operator.npu_fusion`。该层保留 H3 形状检查、快速路径选择和通信调度，按需调用 `xgen_ops`。无需指定八个动态库的路径。切换版本后请新开进程，避免同一进程加载两套同名算子。

### 1. 安装算子和框架

从 xGen 根目录执行。先准备 Linux aarch64、CANN Toolkit 与算子包、CMake 3.20 以上、C++17、匹配的 PyTorch、torch_npu 及框架依赖。源码构建需要 setuptools 77.0.3 或更新版本和 wheel。已有同级算子仓时跳过下载，保留所需版本。已安装匹配的算子 wheel 时跳过源码安装。

```bash
git clone --branch v0.7.3 --single-branch https://github.com/yjb767868009/xgen_ops.git ../xgen_ops
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m pip install -e ../xgen_ops
python -m pip install --no-build-isolation --no-deps -e ./x_base -e ./x_diffusers
python -c 'import xgen_ops; assert xgen_ops.__version__ == "0.7.3"; print(xgen_ops.__file__)'
```

算子仓负责原生编译，x_base 安装仅包含 Python 适配层。请移除旧终端中设置的 `XGEN_BUILD_NPU_FUSION=0`，它会跳过独立包的编译。无需加载旧的 `build/xgen-ops-env.sh` 或设置 `H3_*_LIBRARY`。可编辑安装后保留源码目录和构建结果。有卡安装会自动验卡，请预先指定已分配的空闲卡。无卡构建时不挂载设备和宿主驱动。

### 2. 验证

```bash
# Meta 检查需要已构建的库，不执行设备计算
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py

# 在运行机执行。将 0 换成已分配的空闲卡
ASCEND_RT_VISIBLE_DEVICES=0 python -m xgen_ops.smoke
ASCEND_RT_VISIBLE_DEVICES=0 python x_base/tests/check_xgen_ops.py
```

第一条设备命令检查八库哈希和基础数值。第二条通过 xGen 调用 34 个接口，检查库来源、有效输出、浮点有限性和 3 条快速路径。可用 `--reference` 传入同种输入下 `xgen_ops/tests/compare_builds.py` 的单轮 JSON，对比 76 项输出的类型、形状与有效字节哈希。单卡测试不覆盖 SP8 通信或整网推理。

整套安装工具如果支持第二个参数，可使用 `bash tools/install_h3_npu.sh ../vc-attention.tar ../xgen_ops`，也可把第二个参数换成匹配环境的 wheel。VC、OPP 和模型资产按框架的说明准备。Omni performance 模式需要在 Omni 的 Python 环境中独立安装相同源码、匹配其 ABI 的算子包。

<details>
<summary>旧版 V0.7.3 兼容安装（缺少 check_xgen_ops.py）</summary>

以下命令仅用于仍按动态库路径加载算子的旧框架。已迁移的版本请跳过本节。

### 1. 分别获取框架和算子

已有 xGen V0.7.3 的用户从 xGen 根目录开始，跳过前两行。若已安装指定版本的独立包，可在旧版 xGen 根目录直接进入折叠说明的第 2 步。以下命令将两个仓库放在同一级目录，并锁定经过 B3 验证的算子源码。

```bash
git clone --branch V0.7.3 --single-branch https://github.com/lightnateriver/xGen.git xGen
cd xGen
git clone --branch v0.7.3 --single-branch https://github.com/yjb767868009/xgen_ops.git ../xgen_ops
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m pip install --no-deps -e ../xgen_ops
```

断网部署时，在联网机器完成下载和版本选择，将两个源码目录带到目标机器。若已安装构建依赖，在目标机使用 `python -m pip install --no-build-isolation --no-deps -e ../xgen_ops`。也可将同环境构建的 wheel 带到目标机安装。无卡构建时不要挂载设备或宿主驱动。

### 2. 安装框架并指定库路径

从 xGen 根目录执行，确保已激活安装独立包的同一 Python 环境，并已准备好 xGen 的框架依赖。已有框架可跳过第一个安装命令。`XGEN_BUILD_NPU_FUSION=0` 仅作用于该命令，防止带自动编译钩子的 x_base 再编译一套库。

```bash
XGEN_BUILD_NPU_FUSION=0 python -m pip install --use-pep517 --no-build-isolation --no-deps -e ./x_base -e ./x_diffusers
mkdir -p build
python -m xgen_ops.env > build/xgen-ops-env.sh && source build/xgen-ops-env.sh
```

### 3. 在运行机验证

在映射了设备和驱动的机器上选择一张已分配的空闲卡。下面的 0 号卡仅作为示例，临时设置不会改变之后的多卡可见范围。两个测试分别在独立进程运行。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m xgen_ops.smoke
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py
```

烟测会校验八库哈希和计算结果，成功时输出 `8/8 exact`。无卡构建后在 B3 运行时可见 `compiled Ascend910B2 device Ascend910B3`。第二条命令通过 xGen 的加载器检查 Meta 接口。新终端加载 CANN、激活同一 Python 环境后，在 xGen 根目录重新执行 `source build/xgen-ops-env.sh`。

独立仓只提供融合算子。运行视频或图像模型时，还需按所选方案准备 VC-Attention、VcLaser OPP 和模型资产。使用外部库时跳过 `tools/build_h3_optimizations.sh`。若 xGen 版本包含 `tools/install_h3_npu.sh` 和 `tools/check_h3_npu.py`，那套离线流程会构建并校验框架内置库，请另建环境运行这套流程。

</details>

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
