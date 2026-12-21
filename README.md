# xgen_ops v0.7.1 · 910B / 910C

这个分支打包 xGen v0.7.1 的 910BC 适配版，包含 7 个动态库和 9 个张量接口。保留该版的 Ascend C 实现、PHAA v2 接口和最多 40 个向量核的分工。包版本为 `0.7.1+910bc`。

| 使用场景 | 选择 |
|---|---|
| 独立调用，或框架已接入 PHAA v2 | 本分支 `release/0.7.1-910bc` |
| 未修改的 [xGen v0.7.1](https://github.com/lightnateriver/xGen/tree/9f49ece64c36c5b1e1fab527ce2df7e02826023d) | 使用 [xgen_ops v0.7.1](https://github.com/yjb767868009/xgen_ops/tree/v0.7.1)，原框架只识别 910B 和旧版 PHAA |
| 其他框架版本 | 见 [xgen_ops 版本表](https://github.com/yjb767868009/xgen_ops) |

## 安装

在 Linux aarch64 上准备 CANN Toolkit、对应型号的算子包、匹配的 PyTorch 和 torch_npu，以及 Ascend C、CMake 3.20 以上、C++17、Make、setuptools 77.0.3 以上和 wheel。每个版本和目标环境使用独立的源码目录和虚拟环境。

```bash
git clone --branch release/0.7.1-910bc --single-branch https://github.com/yjb767868009/xgen_ops.git xgen_ops-071-910bc
cd xgen_ops-071-910bc
# 按本机安装路径选择 CANN 环境
source /usr/local/Ascend/cann-9.2.1/set_env.sh
python -m pip install -e .
python -c 'import xgen_ops; assert xgen_ops.__version__ == "0.7.1+910bc"; print(xgen_ops.__file__)'
```

- 有卡安装前先选好空闲设备。构建程序读取可见逻辑卡 0 的型号，校验 CANN 的平台配置并自动进行七库数值检查。910B 沿用原版具体型号白名单，910C 仅接受 `Ascend910_9392`。架构为 `dav-2201`。在各自目标环境重建，避免跨系列复用 wheel 或动态库。
- 无卡构建不挂载设备或宿主驱动。脚本要求唯一的算子包标识和匹配的 CANN 平台配置。识别到 `Ascend-cann-910b-ops` 时使用 `Ascend910B2`，识别到 `Ascend-cann-910_93-ops` 时使用 `Ascend910_9392`。缺少或混装时停止。无卡产物在 `xgen_ops/build/native.json` 中标记为 `compiled_without_device_test`，上机后再做数值检查。
- 已离线准备好构建依赖时可用 `python -m pip install --no-build-isolation --no-deps -e .`。用 `python -m pip wheel --no-build-isolation --no-deps . -w dist` 构建本机 wheel。切换版本后重启 Python 进程。

## 接入 910BC 版 xGen

框架必须已适配 `h3_phaa_layout_v2`、`h3_phaa_preprocess_v2`、`h3_phaa_merge_quant_v2`，在 910C 上还需允许 `Ascend910_9392`。可先在目标框架根目录检查，再加载动态库路径。

```bash
(
  set -e
  fusion=x_base/x_base/operator/npu_fusion
  grep -q h3_phaa_layout_v2 "$fusion/phaa_layout.py"
  grep -q h3_phaa_preprocess_v2 "$fusion/phaa_preprocess.py"
  grep -q h3_phaa_merge_quant_v2 "$fusion/merge_quant.py"
  grep -q Ascend910_9392 "$fusion/runtime.py"
  mkdir -p build
  python -m xgen_ops.env > build/xgen-ops-env.sh
) && source build/xgen-ops-env.sh && XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py
```

`xgen_ops.env` 校验版本、七个库名和 SHA-256 后生成环境变量。只在上述命令成功后启动推理。推理时检查框架日志中的实际命中和回退。仅设置库路径无法改变旧版框架的设备判断或调用签名。直接使用 Python 张量接口时无需生成环境文件。

## 张量接口

| 接口 | 用途 |
|---|---|
| `swiglu_quant` | SwiGLU 与逐行动态量化 |
| `gate_residual` | 索引门控和 BF16 残差加法 |
| `norm_affine_quant` | 缓存版 RMSNorm、仿射与量化 |
| `partial_rope` | 128 维头中旋转 96 维 |
| `pack_qkv`、`pack_back`、`merge_back` | 可变 SP 和不等宽 PHAA 分片的布局转换 |
| `preprocess` | BF16 Q/K/V 转 FP16，序列补齐到 256 的倍数 |
| `merge_quant` | 按分片布局合并并逐行量化 |

默认 `W=4`、`P=7`、`H=56`、`D=128`。W 是序列并行度，P 是每个 rank 的分片数。H 必须能被 W 整除，P 在 1 到 H/W 之间。不能均分时，前面的分片各多一个头。发送缓冲区按分片顺序连续存放，每段为 `[W,S,B,C,128]`，C 为这段的头数。调用方负责通信和流同步。

`pack_back` 要求 `0 <= W*S-L < W`，其中 L 是全局有效长度。对一维接收缓冲区调用 `merge_quant` 时显式传入 B、S、H、W、P。合并宽度 H×128 为 3072 至 14336，还需满足 DMA 步长限制。分核参数 `blocks` 取值 1 至 40，默认 40，可通过 `H3_NPU_VECTOR_BLOCKS` 设置独立接口的默认值。

## 验证

从算子仓根目录执行。最后两条需要已安装的包和空闲设备，按分配修改可见卡。

```bash
python -m unittest discover -s tests -v
XGEN_NPU_META=1 python -m unittest discover -s tests -p test_meta.py -v
ASCEND_RT_VISIBLE_DEVICES=0 python -m xgen_ops.smoke
ASCEND_RT_VISIBLE_DEVICES=0 python tests/check_phaa_v2.py
```

七库检查成功时输出 `7/7 exact`。PHAA 单卡测试覆盖 SP4、SP8 共 21 种分片和 12 种补齐量。与历史 910BC 构建按字节比对可执行 `python tests/compare_builds.py OLD_910BC_X_BASE NEW_OPS_ROOT OUTPUT_DIR`，最后一个参数为新目录。

历史 910BC 框架版在 Ascend910_9392、CANN 9.2.1、torch 2.10.0 和 torch_npu 2.10.0.post7 上做过七库设备验证。独立包的 910C 构建与设备测试仍需单独验证。单卡布局测试不覆盖多卡通信和整网推理。

参见 [NOTICE](NOTICE.md)、[来源说明](xgen_ops/TEMPLATE_PROVENANCE.md) 和 [CANN Open Software License Agreement 2.0](LICENSE-CANN.txt)。
