# GenHolo: Live Telepresence of Humanoid Avatars

The sender/receiver prototype, commands, wire protocol, and validation checklist are documented in
[20261225_SMPLX_Telepresence_Prototype.md](20261225_SMPLX_Telepresence_Prototype.md).

## Default environment: `3davatar`

Use the **`3davatar` Conda environment for all work in this repository**, including inference, evaluation, training experiments, notebooks, and package installation. It was installed and GPU-validated on this machine on **2026-12-19**.

```bash
source /home/guangyu/anaconda3/etc/profile.d/conda.sh
conda activate 3davatar
```

The environment is located at `/home/guangyu/anaconda3/envs/3davatar`. Activation selects its Python and CUDA 12.1 compiler, configures GCC/G++ 11 for extension builds, and sets `PYTHONNOUSERSITE=1` to prevent packages from other environments from leaking in. The system CUDA installation is unchanged.

For noninteractive commands, use `conda run -n 3davatar --no-capture-output python ...`. In Jupyter, select the registered **Python (3davatar)** kernel.

| Component | Installed version |
| --- | --- |
| Python | 3.10.22 (CPython) |
| PyTorch / torchvision / torchaudio | 2.3.0+cu121 / 0.18.0+cu121 / 2.3.0+cu121 |
| CUDA compiler | 12.1.105 |
| xformers | 0.0.26.post1 |
| FlashAttention | 2.8.3+pt2.3.0cu121 |
| gsplat | 1.4.0+pt23cu121 |
| PyTorch3D | 0.7.6 |
| spconv / torch_scatter | 2.3.8 (cu121) / 2.1.2+pt23cu121 |
| pointops / Gaussian rasterizer | Local builds of this repo's pointops and the required ashawkey rasterizer |
| Decord / FFmpeg | 0.6.0 / 4.4.2; Decord built locally to fix the upstream wheel's CUDA import-order crash |
| SAM2 | SAM-2 1.0; required hitsz-zuoqi fork at `8d52c01`, built locally with its CUDA extension |
| fused-ssim / MMCV | 0.0.1+30fb258pt2.3.0cu121 / 2.2.0+pt2.3.0cu121 |
| MultiScaleDeformableAttention | 1.0+9b0651cpt2.3.0cu121 |
| nvdiffrast / tiny-cuda-nn | 0.4.0+253ac4fpt2.3.0cu121 / 2.0+pt2.3.0cu121 |

Verification passed:

- All 53 checked runtime dependencies import successfully, and `python -m pip check` reports no broken requirements.
- CUDA computation works on all four RTX A5000 GPUs. Representative forward/backward operations passed for PyTorch3D, torch_scatter, xformers, FlashAttention, spconv, gsplat, pointops, and the ashawkey rasterizer; simple-knn and torchvision CUDA operations also passed.
- Video encode/decode, pretrained LPIPS on CUDA, Kornia CUDA filtering, project/app imports, and the notebook kernel passed. Decord video decoding and rembg/ONNX Runtime use CPU backends in this installation.
- The downloaded **LHMPP-700M** checkpoint reconstructed 160,000 point features from one reference image and rendered a finite RGB image and mask at 280 x 168 on CUDA. This is a functional smoke test, not reproduction of the paper's quality or speed results.
- The added packages passed CUDA forward/backward checks for fused SSIM, MMCV NMS/ROI Align, multiscale deformable attention, nvdiffrast rasterization, and tiny-cuda-nn HashGrid/FullyFusedMLP. SAM2 passed CUDA connected-components processing, pretrained image segmentation, and two-frame video mask propagation. All 239 previously installed distributions retained their versions.

The LHMPP-700M checkpoint, prior assets, and DINOv2 weights are available locally. Use `python app.py --model_name LHMPP-700M` for the standard model; motion examples download on first launch if absent. SAM2.1 tiny weights are available at `pretrained_models/sam2/sam2.1_hiera_tiny.pt`, paired with SAM2 config `configs/sam2.1/sam2.1_hiera_t.yaml`.

All compatible packages from the [torch_packages_builder catalog](https://miropsota.github.io/torch_packages_builder/) are installed. The five added catalog wheels match Python 3.10, PyTorch 2.3.0, and CUDA 12.1 exactly. SAM2 uses the [modified fork specified by INSTALL.md](https://github.com/hitsz-zuoqi/sam2), built with `--no-build-isolation` and `SAM2_BUILD_ALLOW_ERRORS=0` against this environment. Detectron2 is excluded because every matching wheel requires `iopath<0.1.10`, while SAM2 requires `iopath>=0.1.10`. Fairseq is excluded because every matching wheel requires `hydra-core<1.1` and `omegaconf<2.1`, conflicting with SAM2 and this environment. These dependency constraints were not bypassed.

SAM2's own image and video APIs work. The repository's `scripts/mvs_render/sam2_distributed.py` still imports an absent `engine/SegmentAPI/SAM.py`; that script needs its missing project wrapper before it can run. MMCV 2.2 supplies the validated CUDA operators; older vendored DINO evaluation code that imports MMCV 1.x APIs may need separate adaptation.

Exact package locks, retained wheels, hashes, source revisions, and validation results are saved in `/home/guangyu/anaconda3/envs/3davatar/share/3davatar/`. The catalog additions, SAM2 checkpoint provenance, exclusions, and GPU checks are recorded in `catalog-additions.json` there. Preserve these version constraints when adding packages.

**GPU monitoring:** `3davatar` selects matching NVML and `nvidia-smi` version **610.57.04**, extracted from NVIDIA's official package without installing it. Memory, utilization, temperature, and power queries passed on all four GPUs, and PyTorch CUDA runs without the NVML initialization warning. Reactivate `3davatar` or restart its notebook kernel to pick up this selection. Provenance and hashes are recorded in `share/3davatar/nvml-override.json` inside the environment. The system-wide 620.70 library remains unchanged, so commands outside this environment can still report the original mismatch. No driver reload or reboot was performed. Update or remove this override if the loaded kernel driver changes.

This repo is a clone of the [LHM-plusplus](https://github.com/aigc3d/LHM-plusplus) repository, and is meant to be a testbed for the project "GenHolo". The original README.md of the repo has been renamed to README-Original.md for distinction. As a testbed, this repo should:

1. Accurately replicate the results reported by the original paper. [ ]
2. Present an interactive solution through Jupyter Notebook / Gradio / Web application [ ]
3. Measure important metrics important to telepresence such as throughput and latency [ ]
4. Able to make edits and changes and measure the changes [] 

Add checkmarks to the end of each goals above if finished.

## Inference Regression Validation

- For changes to this project's inference pipeline, flatten the designated notebook
  into a temporary Python script and execute the actual selected model and inputs.
- Do not modify the source notebook unless explicitly requested.
- When reference renders are supplied, compare the corresponding output frames
  quantitatively and inspect their visual differences before claiming correctness.
- Align source video frame IDs, preprocessing, identity inputs, camera settings,
  and model choice before comparing. Declare the tolerance before running and report
  MAE and PSNR. An exceeded tolerance is a failed regression even if execution succeeds.
- Check an unchanged baseline separately when replacing a motion estimator or
  another algorithm that changes the inputs; report candidate differences honestly.
- CPU stand-ins, imports, and shape checks do not replace GPU inference validation.
  If the actual run is blocked or the comparison fails, mark validation incomplete
  or failed and explain the concrete cause; never claim equivalent output.
- Delete the temporary script and verification artifacts after reporting results.
  Preserve user-provided reference images and existing experimental outputs.

# What is GenHolo?

GenHolo is part of, and is funded by, the NSF [VINES](https://www.nsf.gov/funding/opportunities/vines-verticals-enabling-intelligent-network-systems/506396/nsf25-539) project. 

* Task : Achieving live 3D telepresence by sending/receiving a 3D avatar via a network connection.
* Problem : Capturing a 3D human requires a lot of cameras, and transmitting the 3D avatar through a network requires high bandwidth.
* Factor 1 : Build a 3D, animatable avatar out of Gaussian Splats.
    * The initial avatar must be reconstructed from a single image or a small number of images to ensure usability.
    * The avatar must be animatable using a human rig (e.g., SMPL-X) to support both diverse animations and real-time telepresence, with motion detected from the sender's camera feed.
    * The primary form of representation is Gaussian Splats.
    * Continuously improve the geometry and appearance of the reconstructed avatar using additional observations from the sender's camera feed, both before and during live communication.
* Factor 2 : Build an efficient network system for sending/receiving 3D avatars.
    * Direction 1 : Use an encoder/decoder structure to encode the 3D model into compact latent codes, transmit only the latent codes through the network, and use the decoder to recover the 3D avatar. The model might also need to estimate information lost during transmission.
    * Direction 2 : Decompose the latent representation into persistent information (identity, geometry, texture), motion information (body pose, facial expressions expressed through an SMPL-X rig), and residual information (clothing deformation, hair movement, etc.).
    * Direction 3 : Predict information on the receiver's device using previously received latent codes and motion history, and selectively transmit unpredictable residuals.
    * Direction 4 : Adaptively schedule latent code transmission based on perceptual importance, transmission cost, and expected duration of usefulness.
* Goal 1 : Network bandwidth below 1 Mbps, with potential targets of 48–200 kbps.
* Goal 2 : Efficient sparse computation on everyday devices such as smartphones, PCs, and AR headsets.
* Goal 3 : Adaptive holographic communication by controlling the transmission frequency of individual latent components based on bandwidth limitations.
* Evaluation : Visual Quality (PSNR, SSIM, LPIPS), Responsiveness (latency, delay), Reliability (packet loss recovery, frame-rate stability), Computational Cost (memory usage, FLOPs, encoder/decoder runtime), Reconstruction Improvement (visual quality over time and relative to cumulative transmitted bytes).