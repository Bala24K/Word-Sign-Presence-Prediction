# Research landscape for WPP improvement

_Date: 2026-11-12. Research only; nothing in this file has been implemented. Labels used below: **[V]** = verified from the cited paper, repository or our own saved results; **[H]** = my hypothesis or inference, not yet tested; **[U]** = could not be verified (for example, a weights link or licence not found)._

## 0. The single most important finding

**[V] The WSLP 2026 proceedings (published 29 October 2026) contain a Task 3 system paper that answers our main open question.** Apurbo, Ali and Hasan, *Multiple-Instance Contrastive Alignment for Pose-Based Sign Spotting* ([ACL Anthology 2026.wslp-1.8](https://aclanthology.org/2026.wslp-1.8/)):

- data: the same release as ours (25,432 training pairs, 7,857 sentences, 1,410 queries, 1,413 val and test pairs);
- model: a 2.86M-parameter **Siamese pose encoder** (MediaPipe after a YOLOv8-pose signer crop; 4-layer Transformer, d = 256), an explicit frame-to-frame **cosine similarity map**, multi-scale **multiple-instance (MIL) pooling**, trained with **BCE + 0.3 × MIL-NCE** (a contrastive loss);
- results: **72.69% accuracy / 71.95 macro-F1 on the official blind test**; 72.37% out-of-fold on pair-level cross-validation; 69.96% on a sentence-grouped split;
- **ablation: without MIL-NCE the model is at chance (accuracy 50.9%, AUC 0.51; with it, AUC 0.83).** Every other component (face, velocity, cross-attention, multi-scale pooling) is within noise;
- about 30 min per training run on one NVIDIA T4. No code link is given in the paper **[U]**.

**[V] Official Task 3 leaderboard** (findings paper, [2026.wslp-1.2](https://aclanthology.org/2026.wslp-1.2/), Table 4, macro-F1): 1. slp_sign 0.980; 2. apurbo57 0.720; 3. 0.669; 4. 0.605; 5. 0.546. The organisers note that the 0.98 system's paper itself "flags evaluation identities that can inflate that number". The 0.720 entry is the MIL-NCE paper. **[V]** A third paper (active-frame filtering + recurrent/Transformer ensemble, 60.51% macro-F1) independently reports that query videos miss a hand in 49.3% of cases vs 2.8% for sentences.

**[V] Our position.** The final system has macro-F1 0.588 and accuracy 0.589 on exemplar-eligible pair-dev pairs (accuracy 0.586 on all 5,034). This is an internal estimate, not a leaderboard score, but it would sit around rank 4. Our learned models (BCE only) reproduced exactly the "chance without MIL-NCE" failure. This means **our earlier conclusion, that learned models fail because the data are too weak, is very likely wrong**: the missing ingredient was the training objective. This needs correcting in our report and study guide (see `RECOMMENDED_NEXT_STEPS.md`).

**[V]** Both the organisers and the MIL-NCE paper also document the label-balance artefact we found (they show 76.3% of test rows are fixed when val and test rows are pooled; we never used it).

**[V] Timing.** The MIL-NCE paper says the evaluation portal closed before it was written. Our earlier handoff told you to submit to Codabench. Please check whether a post-competition phase is still open before relying on that.

---

## 1. Landmark extraction and augmentation

| Approach | Evidence | Bottleneck addressed | Feasibility (RTX 4060, 8 GB) | Licence |
|---|---|---|---|---|
| Zoom / shear / side crop (augmentation) | **[V] our experiment (2026-11-10):** zoom cancels exactly in our features; on raw frames all three *lower* query hand detection (zoom −3.8, crop −3.3/−3.7, all three −13.3 points; 80 videos); no gain on sel for learned or training-free models | — | done | — |
| **Signer crop + upscale before MediaPipe** (person detector → shoulder-centred box → MediaPipe on the enlarged crop) | **[V]** used by the 0.72 system (YOLOv8-pose crop); **[V]** our earlier 20-video test of an upper-body crop: query hand detection 56% → 61% of frames | missed query hands | cheap: 1,410 query videos ≈ 10 min with 8 workers | YOLOv8 is AGPL-3.0 **[V, Ultralytics]**; can instead crop from our existing pose landmarks (no new dependency) **[H]** |
| **RTMW / RTMPose whole-body (133 keypoints)** via `rtmlib` (ONNX, no mmcv) | **[V]** RTMW-l 70.2 mAP COCO-WholeBody ([arXiv 2407.08634](https://arxiv.org/abs/2407.08634)); `rtmlib` needs only numpy, OpenCV and onnxruntime ([github.com/Tau-J/rtmlib](https://github.com/Tau-J/rtmlib)); separate 21-point hand model with RTMDet hand detector | missed query hands (a different detector family, top-down, may handle small hands better **[H]**) | moderate: install onnxruntime-gpu; inference fast on 8 GB **[H]** | MMPose Apache-2.0 **[V]**; rtmlib licence **[U]** |
| Hand-specific detector + crop (e.g. WiLoR's YOLO hand detector) | **[V]** WiLoR (CVPR 2025) has a real-time hand detector ([github.com/rolpotamias/WiLoR](https://github.com/rolpotamias/WiLoR)) | missed hands | moderate | **CC BY-NC-ND 4.0 + MANO licence [V]**: academic only; heavy for our need |
| Landmark-space augmentation (rotation, scale, translation, jitter, speed, articulator dropout) inside a *contrastive* model | **[V]** part of the 0.72 recipe, but their ablations do not isolate augmentation | robustness during training | trivial (we have `src/wpp/augment.py`) | — |

**Assessment.** The augmentation question is closed for our current models. Better hand detection on queries is still a real bottleneck (§2 of `PERFORMANCE_BOTTLENECK_ANALYSIS.md`), and the low-cost route is cropping and upscaling before MediaPipe, measured by detection rate first.

## 2. Pretrained sign-language representations

| Model | Paper | Input | Weights | Licence | Fit for us |
|---|---|---|---|---|---|
| **OpenHands** (LSTM, BERT, ST-GCN, SL-GCN ISLR classifiers) | Selvaraj et al., ACL 2022 ([arXiv 2110.05877](https://arxiv.org/abs/2110.05877)) | **MediaPipe Holistic, 27 selected 2D keypoints [V]** | **[V]** checkpoints for 7 datasets incl. **INCLUDE (Indian SL, 263 signs)**: `github.com/AI4Bharat/OpenHands/releases/download/checkpoints_v1/include_{stgcn,slgcn,bert,lstm}.zip` | Apache-2.0 **[V]**; repo "no longer actively maintained" **[V]** | Indian signs, same pose tool. Gives clip-level embeddings; for spotting, apply on sliding windows **[H]**. Old dependencies (PyTorch Lightning era) are a setup risk **[H]**. |
| OpenHands Indian-SL self-supervised (DPC) pretraining | same paper | MediaPipe | paper says pretrained model released **[V]**; download link not found **[U]** | Apache-2.0 | **[V]** corpus = 1,129 h of Indian SL, 87% news, **including 145 h of ISH-News, the same broadcaster as our sentence videos**. Ideal domain match, but DPC gave +3.5 on INCLUDE while masked and contrastive pretraining gave ≈ 0 **[V]**. Unlabelled overlap with val/test videos is possible: not label leakage, but must be disclosed **[H]**. |
| **SignCLIP** | Jiang et al., EMNLP 2024 ([arXiv 2407.01264](https://arxiv.org/abs/2407.01264)) | MediaPipe Holistic, 543 keypoints **[V]** | **[V]** `baseline_temporal` (multilingual) and FingerCLIP on Google Drive; ASL/BSL/Swiss on request ([github.com/J22Melody/fairseq, examples/MMPT](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT)) | not stated **[U]** | Pretrained on Spreadthesign (41 sign languages, 456,913 video–text pairs) **[V]**; whether Indian SL is among them is **[U]**. Clip-level sign embeddings; untested for continuous spotting **[H]**. |
| **Uni-Sign** | Li et al., ICLR 2025 ([arXiv 2501.15187](https://arxiv.org/abs/2501.15187)) | pose (via bundled `rtmlib`) + optional RGB **[V]** | Hugging Face `ZechengLi19/Uni-Sign` **[V]**; pose-only checkpoints for How2Sign and OpenASL **[V]** | **CC BY-NC 4.0 [V]** | Chinese/ASL translation model with a large decoder; its encoder could give frame features **[H]**, but the language gap, size and integration effort are high. |
| BSL-1K / BSLDict I3D (RGB) | Albanie et al., ECCV 2020; Momeni et al., ACCV 2020 | RGB 224 px, 16-frame clips | **[V]** I3D weights in `gulvarol/bsldict` (`i3d.pth.tar`, about 52 MB) and `gulvarol/sign-segmentation` | check repo **[U]** | British SL; RGB means re-processing all videos; the domain gap is not addressed **[H]**. Low priority. |
| SignBERT+ (TPAMI 2023), MASA (TIP 2024) | Hu et al.; Zhao et al. | hand pose | **[U]** no released weights found | — | not usable now |
| MotionBERT, PoseC3D (generic action) | ICCV 2023; CVPR 2022 | body skeleton (17 joints) | public | Apache-2.0 | no hand detail; poorly suited to signs **[H]** |
| ISL cross-corpus encoder + **PCA whitening** | Poornima & Mathias, WSLP 2026 ([2026.wslp-1.4](https://aclanthology.org/2026.wslp-1.4/)) | MediaPipe keypoints | **[U]** | — | **[V]** For one-shot ISL recognition, PCA whitening of a frozen cross-corpus encoder gave +18.85 points, about as much as full fine-tuning. Whitening is label-free and costs seconds. |

**Assessment.** The best-evidenced use of "pretraining" for this task is **not** a downloaded encoder but **contrastive training on our own 25k labelled pairs** (§0). OpenHands INCLUDE checkpoints are the most compatible pretrained option (Indian signs, MediaPipe, Apache-2.0), worth one cheap probe. Uni-Sign and the RGB models are poor value for us.

## 3. Cross-domain matching (studio queries vs news sentences)

| Method | Idea | Labels needed? | Evidence |
|---|---|---|---|
| **Shared encoder + learned domain embedding** | one encoder for both domains; a learned additive token tells it which domain a clip comes from | uses training pair labels (allowed) | **[V]** in the 0.72 system; its ablation shows removing the domain token is within noise |
| **Contrastive metric learning (MIL-NCE, InfoNCE)** | pull matching query/sentence windows together, push others apart; the "max over time" handles the unknown position | pair labels | **[V]** the decisive component of the 0.72 system; dictionary-to-continuous spotting with MIL-NCE in Momeni et al. 2020 ([arXiv 2010.04002](https://arxiv.org/abs/2010.04002)) and Varol et al., IJCV 2022 |
| **Per-domain standardisation / CORAL / whitening** | z-score (or whiten) query frames with query statistics and sentence frames with sentence statistics, or align covariances (CORAL, Sun et al., AAAI 2016) | **none** | **[V]** whitening +18.85 in ISL one-shot recognition (above); for WPP **[H]** |
| Exemplar spotting (ours, B3) | compare news with news | training labels of other sentences | **[V]** our best single method (pair AUC 0.598) |
| Signer-invariant features | normalisation by body size (we already do it), hand-shape-only channels | none | **[V]** our normalisation +0.024 AUC; further invariance **[H]** |
| Adversarial domain adaptation (gradient reversal) | make embeddings domain-indistinguishable | none beyond pair labels | **[H]** for WPP; adds training instability; not needed before contrastive training is tried |

## 4. Improved temporal spotting

| Method | Idea | Cost and data | Evidence for WPP |
|---|---|---|---|
| **Cosine map + multi-scale MIL window pooling** (learned embeddings) | score each sentence frame against its best query frame, average over windows of 1–33 frames, take the max | 2–3M parameters, trained on pair labels | **[V]** part of the 0.72 system, but its ablation shows multi-scale pooling itself is within noise; the learned *space* matters |
| Subsequence DTW on learned embeddings | keep our SDTW and s-norm, replace the 100-d features with encoder embeddings | no extra training beyond the encoder | **[H]** cheap once an encoder exists; combines our tested infrastructure with a better space |
| Soft-DTW (Cuturi & Blondel, ICML 2017) | differentiable DTW, usable as a training loss | O(Tq·Ts) per pair | **[H]** our training-free hard SDTW is already optimal for scoring; only useful as a loss |
| Drop-DTW (Dvornik et al., NeurIPS 2021; [github.com/SamsungLabs/Drop-DTW](https://github.com/SamsungLabs/Drop-DTW)) | DTW that may skip outlier frames at a cost | same as DTW | **[H]** could skip unreliable (hand-missing) query frames; small expected gain |
| Coarse-to-fine localisation | rank windows cheaply, refine the best ones | — | **[H]** a speed technique; WPP is not localisation-scored |
| Transformer query-to-sentence spotting (Jiang et al., BMVC 2021, "Looking for the signs") | attention to reconcile isolated and co-articulated scale | needs training | **[V]** cited prior work; a heavier relative of the 0.72 design |

## 5. Sources

- Apurbo, Ali, Hasan. Multiple-Instance Contrastive Alignment for Pose-Based Sign Spotting. WSLP 2026. https://aclanthology.org/2026.wslp-1.8/
- Findings of the Shared Tasks at WSLP 2026. https://aclanthology.org/2026.wslp-1.2/
- Poornima, Mathias. Whitening and Fine-Tuning Are Substitutes: One-Shot ISL Recognition. WSLP 2026. https://aclanthology.org/2026.wslp-1.4/
- Johnny et al. Pose-Based Sign Language Spotting via an End-to-End Encoder Architecture. WSLP 2025. https://arxiv.org/abs/2512.08738 (same data statistics; 61.66% test)
- WSLP shared task page. https://exploration-lab.github.io/WSLP/task
- Selvaraj et al. OpenHands. ACL 2022. https://arxiv.org/abs/2110.05877 ; https://github.com/AI4Bharat/OpenHands ; https://openhands.ai4bharat.org
- Jiang et al. SignCLIP. EMNLP 2024. https://arxiv.org/abs/2407.01264 ; https://github.com/J22Melody/fairseq/tree/main/examples/MMPT
- Li et al. Uni-Sign. ICLR 2025. https://arxiv.org/abs/2501.15187 ; https://github.com/ZechengLi19/Uni-Sign ; https://huggingface.co/ZechengLi19/Uni-Sign
- RTMW. https://arxiv.org/abs/2407.08634 ; rtmlib https://github.com/Tau-J/rtmlib
- WiLoR. https://github.com/rolpotamias/WiLoR
- Momeni et al. Watch, read and lookup. ACCV 2020. https://arxiv.org/abs/2010.04002 ; BSLDict https://github.com/gulvarol/bsldict ; BSL-1K https://github.com/gulvarol/bsl1k
- Joshi et al. CISLR. EMNLP 2022. https://aclanthology.org/2022.emnlp-main.707
- Dvornik et al. Drop-DTW. NeurIPS 2021. https://github.com/SamsungLabs/Drop-DTW
- Miech et al. MIL-NCE, CVPR 2020; Cuturi & Blondel, Soft-DTW, ICML 2017; Sun et al., CORAL, AAAI 2016 (standard references; cited from the papers above, not re-checked online).
