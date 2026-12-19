# xgen_ops v0.7.1

适用于 xGen v0.7.1 的 PyTorch 昇腾推理算子。来自 xGen 提交 `9f49ece` 的默认构建目标，沿用原始 Ascend C 内核与扩展接口。支持独立调用和原版 xGen 按库路径加载。

## 选择与框架匹配的版本

| xGen | xgen_ops 标签 | 默认库 | 接口 | 主要区别 |
|---|---|---:|---:|---|
| [v0.7.1](https://github.com/lightnateriver/xGen/tree/9f49ece64c36c5b1e1fab527ce2df7e02826023d) | [v0.7.1](https://github.com/yjb767868009/xgen_ops/tree/v0.7.1) | 7 | 9 | 原版 A2 算子，分核上限 40 |
| [V0.7.3](https://github.com/lightnateriver/xGen/tree/f5ace1c6d0ed09b094fd74659e90c953637d4740) | [v0.7.3](https://github.com/yjb767868009/xgen_ops/tree/v0.7.3) | 8 | 34 | 新增残差归一化量化和 24 个 F5 接口，保留独立包的 A2 适配 |

两个版本使用相同的包名和部分相同的 Torch 命名空间。每个环境安装一个版本，切换后重启 Python 进程。建议使用不同源码目录和虚拟环境。切换标签后请重新构建，避免复用旧目录的动态库。

## 安装

使用 Linux aarch64、CANN 9.1 和 910B 算子包、匹配的 PyTorch 与 torch_npu，准备 Ascend C、CMake 3.20 以上、C++17、Make、setuptools 77.0.3 以上及 wheel。以下命令在 xGen 源码目录的父目录执行。

```bash
git clone --branch v0.7.1 --single-branch https://github.com/yjb767868009/xgen_ops.git xgen_ops-071
cd xgen_ops-071
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m pip install -e .
python -c 'import xgen_ops; assert xgen_ops.__version__ == "0.7.1"; print(xgen_ops.__file__)'
```

无卡环境仅使用 A2 开发镜像，不挂载 NPU 设备或宿主驱动。构建脚本检查 CANN 平台资料，完成后在 `xgen_ops/build/native.json` 标记 `compiled_without_device_test`。有卡安装会自动运行数值检查，请预先选择已分配的空闲卡。

离线环境已装好构建依赖时可用 `python -m pip install --no-build-isolation --no-deps -e .`。分发时用 `python -m pip wheel --no-build-isolation --no-deps . -w dist` 生成 wheel，在匹配的 Python、CANN、PyTorch 和 torch_npu 环境安装。

<a id="xgen-v071"></a>
## 接入原版 xGen v0.7.1

原版框架通过 7 个环境变量查找已编译的动态库。先激活同一个 Python 环境，加载 CANN，在已准备好框架依赖的 xGen v0.7.1 根目录执行以下命令。若尚未下载框架，可先执行 `git clone --branch v0.7.1 --single-branch https://github.com/lightnateriver/xGen.git xGen`。

```bash
python -c 'import xgen_ops; assert xgen_ops.__version__ == "0.7.1"'
mkdir -p build
python -m xgen_ops.env > build/xgen-ops-env.sh && source build/xgen-ops-env.sh
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py
```

生成环境文件时会校验七库的路径和 SHA-256。成功后在同一终端启动推理，新终端重新加载环境文件。移动或重新安装算子后需重新生成。无需再运行框架的 `tools/build_h3_optimizations.sh`。本版不提供 `quanta2a_ops`、`residual_norm_affine_quant` 或 Omni 的 F5 加速路径。

## 张量接口

| 接口 | 用途 |
|---|---|
| `swiglu_quant` | SwiGLU 与逐行动态量化 |
| `gate_residual` | 索引门控和 BF16 残差加法 |
| `norm_affine_quant` | 缓存版 RMSNorm、仿射与量化 |
| `partial_rope` | 128 维头中旋转 96 维 |
| `pack_qkv`、`pack_back`、`merge_back` | PHAA7 的 SP4 布局转换 |
| `preprocess` | 双头 Q/K/V 转 FP16 与补齐 |
| `merge_quant` | PHAA7 布局合并与量化 |

分核参数 `blocks` 取值 1 至 40，默认 40。可通过 `H3_NPU_VECTOR_BLOCKS` 为独立包接口指定默认值。形状、布局、索引和输出缓冲区沿用 v0.7.1 约束。

## 验证

从算子仓根目录执行。最后一条需要运行机有可用设备，示例中的 0 请按实际分配修改。

```bash
python -m unittest discover -s tests -v
XGEN_NPU_META=1 python -m unittest discover -s tests -p test_meta.py -v
ASCEND_RT_VISIBLE_DEVICES=0 python -m xgen_ops.smoke
```

设备检查成功时输出 `7/7 exact`。需要与原版构建逐字节对照时，执行 `python tests/compare_builds.py OLD_X_BASE NEW_OPS_ROOT OUTPUT_DIR`，输入为原版编译过的 x_base 和本仓根目录，输出目录需为新路径。此测试覆盖单卡合成输入。

参见 [NOTICE](NOTICE.md)、[来源说明](xgen_ops/TEMPLATE_PROVENANCE.md) 和 [CANN Open Software License Agreement 2.0](LICENSE-CANN.txt)。
