# Seated Webcam Telepresence Plan — 2026-12-26

## Goal and scope

Run Multi-HMR on a remote laptop's webcam and send motion to a receiver that
animates a separately stored identity. The expected input contains a seated
person's face and shoulders, with much of the torso and lower body outside the
frame. Maintain a complete internal SMPL-X pose while rendering the avatar in
the sender's camera framing.

Identity reconstruction uses an existing identity from our reference-image
collection. Live identity capture, clothing inference, and hidden-body appearance
outpainting are outside today's scope.

## Existing functionality

- Live packets already transmit pose, facial expression, translation, camera
  parameters, and a bounding box without transmitting reference images or avatar
  geometry.
- The receiver loads reference images for the selected identity locally and
  reconstructs the avatar once per session.
- Startup still requires a selected-identity reference image on the sender. The
  sender estimates its shape coefficients and transmits them during the handshake.
  Both endpoints currently require the same identity selection.
- The receiver already uses transmitted camera parameters and restores rendering
  to source-frame coordinates. Alignment with a partial-body input and a different
  avatar shape still needs validation.
- The current `is_full_body` flag indicates successful person detection; it does
  not establish that the whole body is visible.

## Today's checklist

### 1. Establish the target laptop and acceptance criteria

- [ ] Record the laptop OS, GPU/backend, webcam resolution, and network setup.
- [ ] Define acceptable motion update rate, rendering rate, latency, alignment
      error, and tracking continuity before running validation.

### 2. Prepare an independent sender installation

- [ ] Audit dependencies needed for Multi-HMR inference and motion transmission.
- [ ] Create pinned sender installation requirements and setup instructions.
- [x] Verify standalone Multi-HMR startup and sample inference without loading an
      LHM++ checkpoint or running a receiver.
      Independent installation on the target laptop remains pending.
- [ ] Identify any shared utilities that unnecessarily import receiver/model code.

### 3. Make identity initialization receiver-owned

- [ ] Store or precompute shape coefficients with the selected receiver identity.
- [ ] Remove the sender's requirement to load a reference image of that identity.
- [ ] Update startup negotiation as needed for identity selection and shape use.
- [ ] Confirm that a person can drive a different stored avatar using only webcam
      motion and the required session metadata.

### 4. Define and implement the partial-body pose policy

- [ ] Add an explicit seated mode; automatic sitting detection is deferred.
- [ ] Use a stable seated prior for unseen hips and legs, with approximately
      90-degree hip flexion and knee bend.
- [ ] Keep unseen arms and hands stable; update visible joints when reliable.
- [ ] Preserve reliable head, neck, and shoulder motion without turning every
      head rotation into a whole-body rotation.
- [ ] Define smoothing, tracking-loss behavior, and recovery transitions.

### 5. Preserve pose and camera correspondence

- [x] Verify that standalone overlay videos preserve source dimensions, aspect
      ratio, frame rate, and frame count for the three recorded test clips.
- [ ] Check webcam intrinsics and all resize, padding, cropping, and mirroring
      conventions across sender and receiver.
- [ ] Check head position and apparent scale when the stored avatar has different
      proportions from the person providing motion.
- [ ] Adjust translation consistently after pose completion or shape retargeting.
- [ ] Preserve webcam framing so the hidden lower body remains outside the view.

### 6. Validate the motion protocol and recorded partial-body input

- [x] Obtain three 10-second webcam-style partial-body clips for repeatable tests.
- [x] Review raw Multi-HMR predictions using saved SMPL-X/FLAME overlays; the user
      assessed the predictions as reasonable, though imperfect.
- [ ] Determine whether seated mode and tracking confidence must be transmitted.
      Keep the existing packet layout if sender-side pose completion is sufficient.
- [ ] Verify compatible pose, expression, translation, and camera conventions.
- [ ] Record a short seated webcam clip for repeatable validation.
- [ ] Include head turns, leaning, shoulder motion, hands entering/leaving the
      frame, and briefly leaving/re-entering the camera view.
- [ ] Inspect detection continuity, visible-body alignment, pose jitter,
      hidden-body stability, and tracking recovery.

### 7. Apply the policy to the sender and test live viability

- [ ] Integrate the validated seated-pose policy into the live sender.
- [ ] Run sender and receiver on the actual laptop/receiver pair.
- [ ] Measure inference time, transmitted and received update rates, rendering
      rate, bandwidth, and capture-to-display latency with stated measurement limits.
- [ ] Verify tracking recovery, stale-update handling, and stable buffering.
- [ ] Confirm connectivity on the intended network. If endpoints are on different
      networks, establish a reachable connection such as a VPN; the current
      prototype targets LAN communication.

## Completion evidence

Record the hardware, environment, selected identity, model, input clip, camera
settings, network configuration, acceptance thresholds, measurements, and visual
observations. Distinguish recorded-clip checks from actual live webcam results.

Packet delivery alone does not establish visual correctness. Today's result must
also demonstrate stable pose completion and camera-aligned avatar rendering.
Mark any unavailable hardware checks or unmet criteria as incomplete or failed.

### Recorded-video results, 2026-12-26

The standalone CLI in `scripts/pose_estimator/infer_smplx_pose.py` processes all
three clips and saves `motion.jsonl` and `overlay.mp4` under
`debug/multihmr_webcam/<clip_stem>/`. It uses the existing Multi-HMR estimator and
SMPL-X/FLAME renderer. The earlier CUDA smoke test ran on an RTX A5000 in the
`3davatar` environment; the complete saved outputs were checked separately.

| Input clip in `assets/example_videos/` | Frames | Frames with estimates | Dimensions | FPS |
| --- | ---: | ---: | --- | ---: |
| `webcam_face_shoulders_10s.mp4` | 250 | 250 | 1280 x 720 | 25 |
| `webcam_video_call_man_10s.mp4` | 240 | 240 | 1280 x 720 | 24 |
| `webcam_talking_woman_10s.mp4` | 240 | 240 | 720 x 1280 | 24 |

All 730 frames have motion records and non-null estimates. Each saved overlay
matches its source dimensions, frame rate, and frame count. The user reviewed the
predictions and judged their visual quality reasonable but imperfect. This is a
qualitative acceptance of the raw estimates, not a measurement of pose accuracy.

The inputs are downloaded stock clips, not recordings from the target laptop's
physical webcam. These runs do not establish tracking-loss recovery, a stable
seated completion policy, retargeting to a different stored identity, or live
sender/receiver protocol and network viability. Those checks remain pending.

## Relevant files

- [Sender](../scripts/telepresence_sender.py)
- [Receiver](../scripts/telepresence_receiver.py)
- [Motion protocol](../engine/telepresence.py)
- [Multi-HMR pose estimator](../engine/pose_estimation/pose_estimator.py)
- [Standalone image/video inference CLI](../scripts/pose_estimator/infer_smplx_pose.py)
- [Motion camera preparation](../core/runners/infer/utils.py)
- [Existing prototype record](20261225_SMPLX_Telepresence_Prototype.md)
