"""CANN target detection. No framework imports during packaging or offline detection."""
import os
from pathlib import Path
import re


def family(soc):
    if re.fullmatch(r"Ascend910B(?:[1-4]|2C|4-1)", soc):
        return "ascend910b"
    if soc == "Ascend910_9392":
        return "ascend910_93"
    raise ValueError(f"Unsupported Ascend SoC {soc!r}, expected a 910B SKU or Ascend910_9392")


def has_device_nodes(dev=Path("/dev")):
    return any(re.fullmatch(r"davinci[0-9]+", path.name) for path in dev.glob("davinci*"))


def fields(path):
    for line in path.read_text(errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            yield key.strip(), value.strip()


def install_info(cann, name):
    paths = [cann / name, *cann.glob(f"*-linux/{name}")]
    return sorted({path.resolve() for path in paths if path.is_file()})


def check_profile(cann, soc):
    short = "Ascend910B" if family(soc) == "ascend910b" else "Ascend910_93"
    roots = [cann / "data/platform_config", cann / "compiler/data/platform_config",
             *cann.glob("*/data/platform_config")]
    matches = []
    for path in sorted({p.resolve() for root in roots for p in root.glob("*.ini")}):
        config = dict(fields(path))
        if config.get("SoC_version") != soc:
            continue
        if config.get("Short_SoC_version") != short or config.get("NpuArch") not in ("2201", "DAV_2201"):
            raise ValueError(f"{path} must describe {soc}, {short}, DAV-2201")
        matches.append(path)
    if not matches:
        raise ValueError(f"No exact platform_config for {soc} under {cann}")
    return matches


def select_target(cann, online):
    if online:
        import torch
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        soc = torch.npu.get_device_name(0)
    else:
        packages = {value.casefold() for path in install_info(cann, "ascend_ops_install.info")
                    for key, value in fields(path) if key == "package_name"}
        if packages == {"ascend-cann-910b-ops"}:
            soc = "Ascend910B2"
        elif packages == {"ascend-cann-910_93-ops"}:
            soc = "Ascend910_9392"
        else:
            raise ValueError(f"Expected one 910b or 910_93 ops package in {cann}, got {sorted(packages)}")
    return soc, check_profile(cann, soc)


if __name__ == "__main__":
    # Standalone CMake builds share the exact same validation as editable installs.
    import sys

    root = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    if len(sys.argv) > 1:
        profile = sys.argv[1]
        check_profile(root, profile)
    else:
        profile, _ = select_target(root, has_device_nodes())
    print(f"H3_SOC={profile}")
