#!/usr/bin/env python3
import sys, time, importlib, yaml
sys.path.insert(0, '.')
import SimpleITK as sitk
import numpy as np
from scripts.run_benchmark import preprocess_image
from data.loaders import load_image

fixed = preprocess_image(load_image('data/ixi_t2_nifti/IXI020-Guys-0700-T2.nii.gz'))
moving = preprocess_image(load_image('data/ixi_t2_nifti/IXI099-Guys-0748-T2.nii.gz'))

for name, cls_path, cfg_path in [
    ('ffd', 'models.ffd_method.FFDMethod', 'configs/ffd.yaml'),
    ('svf', 'models.svf_method.SVFMethod', 'configs/svf.yaml'),
]:
    mod, cls = cls_path.rsplit('.', 1)
    method = getattr(importlib.import_module(mod), cls)(yaml.safe_load(open(cfg_path)))
    t0 = time.perf_counter()
    r = method.register(fixed, moving)
    dt = time.perf_counter() - t0
    d = sitk.GetArrayFromImage(r.displacement_field)
    mag = np.sqrt((d**2).sum(-1))
    last_loss = list(r.metrics.values())[-1]
    print(f'{name}: mean={mag.mean():.2f} max={mag.max():.2f} vox  time={dt:.0f}s  final_loss={last_loss:.4f}')
