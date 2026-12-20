# xgen_ops v0.7.2

本版对应上游 [xGen v0.7.2-temp 的 b8111a0](https://github.com/lightnateriver/xGen/tree/b8111a07ccc9f6c08b15d24b69c2e89141f5e652)，包含 [f13ea2f 的 SP8 分片泛化](https://github.com/lightnateriver/xGen/commit/f13ea2f65ee216ca69bda00bd09c40376b093084)。八个动态库共 33 个 PyTorch 接口。沿用独立包的无卡构建、设备检查、分核逻辑和大宽度 NQ2 缓冲区适配。

## 选择与框架匹配的版本

| xGen | xgen_ops 标签 | 默认库 | 接口 | 主要区别 |
|---|---|---:|---:|---|
| [v0.7.1](https://github.com/lightnateriver/xGen/tree/9f49ece64c36c5b1e1fab527ce2df7e02826023d) | [v0.7.1](https://github.com/yjb767868009/xgen_ops/tree/v0.7.1) | 7 | 9 | 原版 A2 算子，分核上限 40 |
| [v0.7.2-temp](https://github.com/lightnateriver/xGen/tree/b8111a07ccc9f6c08b15d24b69c2e89141f5e652) | [v0.7.2](https://github.com/yjb767868009/xgen_ops/tree/v0.7.2) | 8 | 33 | 视频 SP8 分片泛化，支持等长与不等长分片和尾部填充 |
| [V0.7.3](https://github.com/lightnateriver/xGen/tree/f5ace1c6d0ed09b094fd74659e90c953637d4740) | [v0.7.3](https://github.com/yjb767868009/xgen_ops/tree/v0.7.3) | 8 | 34 | 支持 24 个 F5 接口，含 gate-first SwiGLU、图像 RoPE 和本地拆包 |

各版本使用相同的包名和部分相同的 Torch 命名空间。每个环境安装一个版本，切换后重启 Python 进程。建议使用不同源码目录和虚拟环境。切换标签后请重新构建，避免复用旧目录的动态库。

## 尺寸和分片规则

视频分辨率、帧数和参考素材先由模型转换为 token。下表约束的是 F5 中调用 `pack_sp8_splits` 的接口。调用方负责对齐、分片、传入实际有效长度以及在不满足条件时选择其他路径。

| 参数 | v0.7.2 支持范围 |
|---|---|
| `sq_splits` | 必须有 8 片，允许等长或不等长 |
| 单片 token 数 | 128 至 32,768，按 128 对齐 |
| 8 片合计 | 按 1,024 对齐，最多 262,144 |
| V5 有效长度 | `0 < s_real <= sum(sq_splits)`，按分段大小向上补齐 |
| K 分组输出 | `out_sq` 默认取总长，显式值需要按 1,024 对齐，最多 262,144 |
| 视频 VAE | Q/K/V 头维 64，频率表宽度 48 |

框架对 INT8-PV 还有额外条件，例如 `4096 <= S_kv_pad <= 262144`。超过快路径范围时由框架处理回退。直接调用 F5 必须满足算子约束。此包不包含 VC-Attention、VcLaser OPP 或 SP8 集合通信。单卡布局验证无法推导整网显存上限。

## 单独安装算子

使用 Linux aarch64、CANN Toolkit 和对应的算子包，预先安装匹配的 PyTorch 与 torch_npu。编译需要 CMake 3.20 以上、Make、C++17 和 Ascend C 编译器。参考环境为 Python 3.12、CANN 9.1.0、PyTorch 2.10.0+cpu 和 torch_npu 2.10.0.post4。

已有源码时从仓库根目录执行，跳过前两行。构建环境需要 setuptools 77.0.3 或更新版本以及 wheel。

```bash
git clone --branch v0.7.2 --single-branch https://github.com/yjb767868009/xgen_ops.git
cd xgen_ops
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m pip install -e .
python -c 'import json; d=json.load(open("xgen_ops/build/native.json")); print(d["compiler_soc"], d["status"])'
```

- **无卡安装**适用于 A2 开发镜像。无需映射 NPU 或宿主驱动。构建脚本读取 CANN 的 910b 算子包标识，核对 Ascend910B2 与 DAV-2201 配置，成功后记录 `compiled_without_device_test`。
- **有卡安装**使用逻辑 0 号设备选择具体型号，编译后运行八库正确性检查。可通过 `ASCEND_RT_VISIBLE_DEVICES` 选择设备。驱动初始化或测试失败会使安装失败。
- **断网构建**可设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS` 使用本地构建依赖。依赖已经装好时，也可使用 `pip install --no-build-isolation --no-deps -e .`。
- **构建 wheel**使用 `pip wheel --no-deps . -w dist`。在匹配的 Python、CANN 和 PyTorch ABI 环境安装。可编辑安装需保留项目目录和构建产物。

<a id="xgen-v072"></a>
## 接入 xGen v0.7.2-temp

在激活相同 Python 环境并加载 CANN 后，从原版框架根目录执行。缺少框架源码时可先执行 `git clone --branch v0.7.2-temp --single-branch https://github.com/lightnateriver/xGen.git xGen`。

```bash
python -c 'import xgen_ops; assert xgen_ops.__version__ == "0.7.2"; print(xgen_ops.__file__)'
mkdir -p build
python -m xgen_ops.env > build/xgen-ops-env.sh && source build/xgen-ops-env.sh
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py
```

原框架通过环境变量获取八个动态库。生成脚本时校验版本、库清单与 SHA-256。每个新终端先激活同一环境，再加载生成的环境文件。移动或重装算子后请重新生成。不要同时加载其他版本的同名库。V0.7.3 的专用框架适配分支要求 0.7.3。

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
| [`xgen_ops.quanta2a_ops`](xgen_ops/quanta2a_ops.py) | 23 个 H3 接口，包括 Q/K 量化、收发打包、VAE 和快速归一化 |

例如 `from xgen_ops import quanta2a_ops` 后可调用 `quanta2a_ops.v_pack_bhsd(v, valid_local)`。分片大小、布局、索引有效性和填充长度由调用方保证。通信组、All-to-All 调度、模型权重和 Attention 后端由框架管理。所有输入应在同一设备。只支持推理。

## 验证

在算子仓根目录执行。设备命令中的 0 需替换为实际分配的空闲卡。

```bash
python -m unittest discover -s tests -v
XGEN_NPU_META=1 python -m unittest discover -s tests -p test_meta.py -v
ASCEND_RT_VISIBLE_DEVICES=0 python -m xgen_ops.smoke
ASCEND_RT_VISIBLE_DEVICES=0 python tests/check_sp8_shapes.py
```

[分片测试](tests/check_sp8_shapes.py)在单卡构造 SP8 收包，覆盖等长、不等长、4,095 个尾部填充、向上取整和 262,144 边界。它会验证 Q 数据、scale 和输出形状。若需要对照原框架的 K 和 V5 有效载荷，先在独立进程使用同一个测试脚本，传入 `--library` 指向原版的 `libh3_quanta2a_ops.so` 并加 `--output reference.json`，再运行 `python tests/check_sp8_shapes.py --reference reference.json`。

使用 `python tests/compare_builds.py OLD_X_BASE NEW_OPS_ROOT OUTPUT_DIR` 对照全部 33 个接口。前两个参数分别指向原框架已编译的 x_base 和独立算子项目根目录，输出目录应为新目录。每轮使用独立进程，检查输出类型、形状和有效字节。请用同版本的基线。

## 来源

参见 [NOTICE](NOTICE.md)、[内核来源](xgen_ops/TEMPLATE_PROVENANCE.md) 和 [CANN Open Software License Agreement 2.0](LICENSE-CANN.txt)。
