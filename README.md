# GenHolo: Live Telepresence of Humanoid Avatars

This repo is a clone of the [LHM-plusplus](https://github.com/aigc3d/LHM-plusplus) repository, and is meant to be a testbed for the project "GenHolo". The original README.md of the repo has been renamed to README-Original.md for distinction. 

## Installation

Use the **`3davatar` Conda environment for all work in this repository**, including inference, evaluation, training experiments, notebooks, and package installation. 

```bash
source /home/guangyu/anaconda3/etc/profile.d/conda.sh
conda activate 3davatar
```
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


For sender (multi-hmr) only:

```
conda create -n multihmr python=3.10 pip -y
conda activate multihmr

python -m pip install setuptools wheel
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-build-isolation -r requirements-multihmr.txt

python scripts/download_pretrained_models.py --prior

python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

# What is GenHolo?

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