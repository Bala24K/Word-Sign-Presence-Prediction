# Learning resources: short videos, ranked

**How these were checked (22 November 2026):**
- **Existence, title and channel:** confirmed for every video through YouTube's oEmbed endpoint.
- **Durations:** from YouTube's own search results. For 3Blue1Brown's attention video, also from the watch page (1,569 s).
- **Not watched by us.** The "what it teaches" notes come from each video's title and topic, and from where it fits our code. **No timestamps are given**, because we could not verify them.

**If you have about 1 hour,** watch 1–6 in order. Everything else is optional.

| # | Title | Channel | Length | URL | Concept | Our code it explains | After watching, you can explain… |
|---|---|---|---|---|---|---|---|
| 1 | [ACCV'20] Watch, read and lookup: learning to spot signs from multiple supervisors [full] | Liliane Momeni | 9:59 | https://www.youtube.com/watch?v=SeN6T-yhJSI | sign spotting with a dictionary video | the whole task; report §1 | why WPP is spotting (search) rather than classification |
| 2 | End-to-End Learning of Visual Representations From Uncurated Instructional Videos | ComputerVisionFoundation Videos | 5:00 | https://www.youtube.com/watch?v=e6t-95DauuM | MIL-NCE (the original authors' CVPR 2020 talk) | `wpp.contrastive.mil_nce`; report §6 | why the best frame of a "bag" is used as the positive |
| 3 | Contrastive Learning - 5 Minutes with Cyrill | Cyrill Stachniss | 5:24 | https://www.youtube.com/watch?v=sftIkJ8MYL4 | positive and negative pairs, embedding space | `mil_nce`, σ | what "pull together, push apart" means |
| 4 | Attention for Neural Networks, Clearly Explained!!! | StatQuest with Josh Starmer | 15:51 | https://www.youtube.com/watch?v=PSs6nxngL6k | attention as weighted averaging | `nn.TransformerEncoder`, `xattn`, attention pooling | queries, keys, values, softmax weights |
| 5 | Cosine Similarity, Clearly Explained!!! | StatQuest with Josh Starmer | 10:14 | https://www.youtube.com/watch?v=e9U0QAFbfLI | cosine similarity | `F.normalize`, `A = zs @ zq.T`, σ | why unit vectors make a dot product a cosine |
| 6 | ROC and AUC, Clearly Explained! | StatQuest with Josh Starmer | 16:17 | https://www.youtube.com/watch?v=4jRBRDbJemM | ROC curve, AUC | `wpp.metrics.roc_auc`; report §8 | what AUC 0.80 means and why it ignores the threshold |
| 7 | Positional embeddings in transformers EXPLAINED \| Demystifying positional encodings. | AI Coffee Break with Letitia | 9:40 | https://www.youtube.com/watch?v=1biZfFLPRSY | positional encodings | `SpotEncoder.pos` (learned, up to 512 frames) | why attention needs order information |
| 8 | Contrastive Learning with SimCLR \| Deep Learning Animated | Deepia | 14:57 | https://www.youtube.com/watch?v=UqJauYELn6c | InfoNCE loss, temperature | `logits = sig / tau`, symmetric cross-entropy | how the softmax over a batch acts as the loss |
| 9 | Hand landmark detection - ML on Web with MediaPipe: Episode 4 | Google for Developers | 8:01 | https://www.youtube.com/watch?v=hV5S4iQhNkI | MediaPipe hand landmarks | `wpp.extract`, the 21-point hand | what the 21 hand points and their x, y, z are |
| 10 | Transformer models: Encoders | Hugging Face | 4:46 | https://www.youtube.com/watch?v=MUqNwgPjJvQ | encoder-only Transformers | `SpotEncoder` | what an encoder outputs per position |
| 11 | Machine Learning Fundamentals: Cross Validation | StatQuest with Josh Starmer | 6:05 | https://www.youtube.com/watch?v=fSytzGwwBVw | cross-validation | `pair_cv0–4`, 5-fold OOF | why each pair is predicted by a model that never saw it |
| 12 | Machine Learning Fundamentals: The Confusion Matrix | StatQuest with Josh Starmer | 7:13 | https://www.youtube.com/watch?v=Kdsp6soqA7o | TP, FP, TN, FN | `binary_metrics` | precision, recall, macro-F1 |
| 13 | Softmax - What is the Temperature of an AI?? | MarbleScience | 8:34 | https://www.youtube.com/watch?v=YjVuJjmgclU | softmax temperature | τ = 0.07 in MIL-NCE; `sm_t` in the alignment | why a small τ sharpens the distribution |
| 14 | Cross-Attention in Transformers: Encoder-Decoder Explained | Super Data Science | 8:56 | https://www.youtube.com/watch?v=b40PL-sWmSM | cross-attention | `self.xattn(vq, zs, zs)` | the query vector attending over sentence frames |
| 15 | Human Pose Estimation in Machine Learning Explained (2D & 3D) | What's AI by Louis-François Bouchard | 2:46 | https://www.youtube.com/watch?v=_sobpAW16c0 | 2-D vs 3-D pose | why z is an estimate (report §4) | what a single camera can and cannot measure |
| 16 | ST-GCN: Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition | Soroush Mehraban | 8:25 | https://www.youtube.com/watch?v=HZZ4ZRsVP9w | skeleton-based recognition | landmark sequences as model input | how others model skeleton sequences (we use a Transformer instead) |
| 17 | Data Augmentation explained | deeplizard | 3:20 | https://www.youtube.com/watch?v=rfM4DaLTkMs | augmentation | `PairSet`: mirror, resample, noise, hand dropout | why augmentation is applied only in training |
| 18 | [CVPR'21] Read and Attend: Temporal Localisation in Sign Language Videos [full] | Gül Varol | 5:26 | https://www.youtube.com/watch?v=mIobIPtf3ss | sign localisation in continuous video | the σ maximum as "where the sign is" | why localisation needs timing evidence |
| 19 | Multiple Instance Learning on Pathology Slides | USFDataInstitute | 8:04 | https://www.youtube.com/watch?v=wk4JiB8Ba40 | multiple-instance learning (bags of instances) | max over sentence frames | MIL in another field (slides = bags of patches) |
| 20 | But what is a convolution? (optional, 23 min) | 3Blue1Brown | 23:01 | https://www.youtube.com/watch?v=KuXjwB4LzSA | convolution | `Conv1d(k=5, groups=8)` | what a kernel sliding over time computes |
| 21 | Attention in transformers, step-by-step \| Deep Learning Chapter 6 (optional, 26 min) | 3Blue1Brown | 26:09 | https://www.youtube.com/watch?v=eMlx5fFNoYc | self-attention in detail | the 8-head attention in each of our 4 layers | multi-head attention and masking |

**Not covered by any short video we could verify:** our specific combination (multi-scale MIL window pooling over the alignment trace, and the handedness mirror views). These are explained in report §5.2 with the code.
