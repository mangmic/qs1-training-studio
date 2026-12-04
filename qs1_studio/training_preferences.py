"""Recommendations and runtime hardware facts for the existing YOLO job options."""
import json
import platform

PRESETS = {"quick": ("빠른 학습", "yolo26n", 30), "standard": ("표준 학습", "yolo26n", 100),
           "precise": ("정밀 학습", "yolo26s", 200)}


def preset_settings(preset, purpose, region_edge=None):
    _, arch, epochs = PRESETS[preset]
    size = 640
    if preset == "standard" and purpose == "appearance":
        size = 1024
    elif preset == "precise":
        size = 1280 if purpose == "appearance" else max(320, min(960, ((region_edge or 640) + 31)//32*32))
    return arch, epochs, size


def recommended_batch(arch, size, free_mib=None):
    if not free_mib:
        return 2 if size >= 1024 else 4
    model_factor = 1.65 if arch.endswith("s") else 1.0 if arch.endswith("n") else 2.8
    estimate = (free_mib * .65 - 650) / (240 * (size / 640)**2 * model_factor)
    return next((batch for batch in (32, 16, 8, 4, 2) if batch <= estimate), 1)


def hardware_probe():
    import psutil
    import torch

    cuda = torch.cuda.is_available()
    devices = []
    if cuda:
        for index in range(torch.cuda.device_count()):
            try:
                with torch.cuda.device(index):
                    free, total = torch.cuda.mem_get_info()
            except RuntimeError:
                free, total = None, torch.cuda.get_device_properties(index).total_memory
            devices.append({"index": index, "name": torch.cuda.get_device_name(index),
                            "free": free // 2**20 if free is not None else None, "total": total // 2**20})
    return {"cuda": cuda, "devices": devices, "cpu": platform.processor() or platform.machine(),
            "ram": psutil.virtual_memory().total // 2**20}


if __name__ == "__main__":
    print(json.dumps(hardware_probe(), ensure_ascii=True))
