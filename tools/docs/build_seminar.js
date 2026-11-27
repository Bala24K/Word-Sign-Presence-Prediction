// Seminar deck (10 minutes incl. Q&A), following the department's suggested format:
// title, introduction & motivation, problem, methodology, implementation, results & discussion,
// applications / advantages / limitations, conclusion, references (IEEE).
// Figures: reports/report_figures_v2 (real dataset frames, MediaPipe output, model inference, diagrams).
// Numbers: read from reports/cv/cv_summary.json, reports/contrastive/*.json, reports/preprocessing_comparison/summary.csv.
// Run: node tools/docs/build_seminar.js   ->  reports/WPP_ISL_Seminar_2026-11-26.pptx
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "reports", "report_figures_v2");
const OUT = path.join(ROOT, "reports", "WPP_ISL_Seminar_2026-11-26.pptx");
const J = (...p) => JSON.parse(fs.readFileSync(path.join(ROOT, ...p)));
const CV = J("reports", "cv", "cv_summary.json");
const F4 = J("reports", "contrastive", "fusion_CANDIDATE_P1_4seed.json");
const NO = J("reports", "contrastive", "P1a_pair_noNCE_full_s0_eval.json").by_score;
const YES = J("reports", "contrastive", "P1a_pair_s0_eval.json").by_score;
const f3 = (x) => (Math.round(x * 1000) / 1000).toFixed(3);
const pool = CV.pooled, cand = pool.candidate, fin = pool.final;
const dacc = CV.delta_acc_candidate_minus_final.by_query;
const F4dev = F4.dev_all;

const C = { ink: "1B2333", indigo: "1E2A44", teal: "00897B", saffron: "C7682A", slate: "5B6B82", light: "F1F4F7",
  white: "FFFFFF", red: "B03A48", green: "3D6B4A", tint: "E3F2F0" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "Word/Sign Presence Prediction for Indian Sign Language";

pres.defineSlideMaster({ title: "TITLE", background: { color: C.indigo } });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.white },
  objects: [
    { rect: { x: 0, y: 0, w: 10, h: 0.08, fill: { color: C.teal } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.45, y: 0.22, w: 9.1, h: 0.6, fontFace: "Cambria",
      fontSize: 24, bold: true, color: C.indigo, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Word/Sign Presence Prediction for ISL  ·  internal results, not official scores",
      options: { x: 0.45, y: 5.3, w: 7, h: 0.22, fontSize: 9, color: C.slate, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.3, w: 0.5, h: 0.22, fontSize: 9, color: C.slate, align: "right" },
});

const T = (s, text, o) => s.addText(text, Object.assign({ fontFace: "Calibri", color: C.ink, margin: 0, valign: "top" }, o));
function bullets(s, items, o) {
  T(s, items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1,
    paraSpaceAfter: 6 } })), Object.assign({ fontSize: 15 }, o));
}
function png(name) {                         // fit an image into a box, keeping its aspect ratio
  const b = fs.readFileSync(path.join(FIG, name)); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), p: path.join(FIG, name) };
}
function img(s, name, x, y, w, h, align = "center") {
  const i = png(name); const r = Math.min(w / i.w, h / i.h); const iw = i.w * r, ih = i.h * r;
  const ox = align === "left" ? x : x + (w - iw) / 2;
  s.addImage({ path: i.p, x: ox, y: y + (h - ih) / 2, w: iw, h: ih });
}
function caption(s, text, x, y, w) { T(s, text, { x, y, w, h: 0.3, fontSize: 10, italic: true, color: C.slate, align: "center" }); }
function card(s, x, y, w, h, head, body, color, bodySize) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: C.light }, line: { color: color, width: 1.2 } });
  T(s, head, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: 0.35, fontSize: 15, bold: true, color });
  T(s, body, { x: x + 0.15, y: y + 0.5, w: w - 0.3, h: h - 0.6, fontSize: bodySize || 13 });
}

// 1. Title -----------------------------------------------------------------------------------------------
let s = pres.addSlide({ masterName: "TITLE" });
T(s, "Seminar", { x: 0.6, y: 0.7, w: 8.8, h: 0.4, fontSize: 16, color: "9FD3CC", bold: true });
T(s, "Word/Sign Presence Prediction\nfor Indian Sign Language", { x: 0.6, y: 1.15, w: 8.8, h: 1.4, fontSize: 34, bold: true,
  color: C.white, fontFace: "Cambria" });
T(s, "Spotting an isolated sign inside continuous signing with pose landmarks and contrastive learning",
  { x: 0.6, y: 2.6, w: 8.8, h: 0.5, fontSize: 16, color: "CADCFC" });
T(s, [{ text: "Balaaditya Kamal", options: { bold: true, breakLine: true } },
      { text: "Roll no. 002310501072  ·  Section A3", options: { breakLine: true } },
      { text: "BCSE UG IV, Semester I  ·  Session 2023–27" }],
  { x: 0.6, y: 3.6, w: 8.8, h: 1.1, fontSize: 16, color: C.white });
s.addNotes("Good morning. My seminar is on Word/Sign Presence Prediction for Indian Sign Language: given a video of one sign, decide whether it appears in a longer signed sentence. This is Task 3 of the WSLP 2026 shared task.");

// 2. Introduction and motivation --------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Introduction and Motivation", { placeholder: "title" });
bullets(s, [
  "Indian Sign Language (ISL) is a full natural language used by India's Deaf community",
  "Signed video has no written words inside it: to find a word, a system must recognise the movement itself",
  "Sign spotting = searching for one sign inside continuous signing",
  "Use case: search an archive of ISL news broadcasts for every clip in which a given dictionary sign is used, e.g. for learners, interpreters and accessible video search",
], { x: 0.45, y: 1.0, w: 4.5, h: 4.1 });
img(s, "R3_dataset_samples.png", 5.1, 0.95, 4.5, 4.05);
caption(s, "Real dataset frames: isolated query signs (top), news sentences (bottom)", 5.1, 5.0, 4.5);
s.addNotes("Sign languages are languages in their own right. The problem is that a video contains no text, so searching it for a word means recognising the movement. That task is called sign spotting. A practical use is searching news archives in ISL for a dictionary sign. These are real frames from the dataset: studio dictionary signs on top, news broadcasts below.");

// 3. Problem statement ------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Problem Statement", { placeholder: "title" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.45, y: 0.95, w: 9.1, h: 0.85, rectRadius: 0.06, fill: { color: C.tint }, line: { color: C.teal, width: 1 } });
T(s, "Given a query video of one isolated ISL sign and a sentence video of continuous signing, predict is_present = 1 if the sign occurs anywhere in the sentence, otherwise 0.",
  { x: 0.65, y: 1.05, w: 8.7, h: 0.7, fontSize: 15, bold: true, color: C.indigo, valign: "middle" });
img(s, "R1_query_frames.png", 0.45, 1.95, 4.45, 3.05);
img(s, "R2_sentence_frames.png", 5.1, 1.95, 4.45, 3.05);
caption(s, "Query BCg3zE796A: rest - sign - rest", 0.45, 5.0, 4.45);
caption(s, "Sentence nXA9Qpj2z7E_clip_11 (contains the sign)", 5.1, 5.0, 4.45);
s.addNotes("Formally: input is a pair of videos, output one binary label. It is hard because the sign is short, its position in the sentence is unknown, it blends into neighbouring signs, and it is performed by a different person, at a different speed, in a different setting. 25,392 labelled training pairs; validation and test labels are hidden.");

// 4. Methodology: pipeline ---------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Methodology: System Architecture", { placeholder: "title" });
img(s, "D1_pipeline.png", 0.45, 0.9, 5.9, 4.3, "left");
bullets(s, [
  "MediaPipe Holistic: body + hand landmarks, ~15 frames/s",
  "100 normalised numbers per frame",
  "Shared Transformer encoder, 4 trained models",
  "Score = best match of any sentence frame with the query",
  "Fused with an exemplar score; threshold chosen on held-out data",
], { x: 6.5, y: 1.1, w: 3.1, h: 4.0, fontSize: 14 });
s.addNotes("The pipeline has five stages: extract landmarks, build features, encode both videos with the same network, compute a matching score, and fuse it into a decision. We work on landmarks, not pixels, so the model is not distracted by backgrounds and news graphics.");

// 5. Feature extraction ----------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Landmarks and Features", { placeholder: "title" });
img(s, "R4_mediapipe_query.png", 0.45, 0.95, 9.1, 2.55);
caption(s, "Actual MediaPipe output on a dataset frame: (a) frame, (b) full detector output, (c) points we keep", 0.45, 3.45, 9.1);
const fr = [["Body", "7 points × (x, y)", "14"], ["Left hand", "21 points × (x, y)", "42"], ["Right hand", "21 points × (x, y)", "42"],
            ["Detection flags", "hand found? 1 / 0", "2"], ["Total per frame", "", "100"]];
s.addTable(fr.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 4, fill: { color: i === 4 ? C.tint : C.white } } }))),
  { x: 0.45, y: 3.85, w: 4.6, colW: [1.5, 2.2, 0.9], fontSize: 12, border: { type: "solid", color: "D5DCE4", pt: 0.5 }, rowH: 0.24 });
bullets(s, [
  "Idle frames of the query trimmed (57 -> 34 frames)",
  "Body: shoulder-centred, / shoulder width",
  "Hands: wrist-relative, / hand size; depth z dropped",
], { x: 5.3, y: 3.85, w: 4.3, h: 1.4, fontSize: 13 });
s.addNotes("This is MediaPipe's real output on a dataset frame, drawn with MediaPipe's own drawing functions. We keep 7 body points and both hands, as x and y: 100 numbers per frame. Normalisation removes position and size, so only movement and hand shape remain. The depth value z was dropped because we measured it as two to five times noisier than x and y.");

// 6. Model ---------------------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Model: Transformer Encoder and Matching", { placeholder: "title" });
{ // encoder drawn as native, editable PowerPoint shapes (same content as diagrams/D2_encoder.drawio)
  const steps = [["Input: T frames × 100 numbers", C.indigo], ["Stem: Linear 100 → 256, GELU", C.teal],
    ["Temporal Conv1d (kernel 5) + residual", C.teal], ["+ position + domain (query / sentence)", C.teal],
    ["4 × Transformer layer\n8-head self-attention + FFN 1024", C.saffron], ["Frame vectors z   ·   pooled query vector v", C.green]];
  const bx = 0.45, bw = 3.95, bh = 0.47, gap = 0.15; let y = 0.95;
  steps.forEach(([t, col], i) => {
    const h = i === 4 ? 0.7 : bh;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y, w: bw, h, rectRadius: 0.06, fill: { color: col }, line: { color: col } });
    T(s, t, { x: bx + 0.1, y, w: bw - 0.2, h, fontSize: 13, color: C.white, align: "center", valign: "middle", bold: i === 4 });
    if (i < steps.length - 1) s.addShape(pres.shapes.LINE, { x: bx + bw / 2, y: y + h, w: 0, h: gap, line: { color: C.slate, width: 1.5, endArrowType: "triangle" } });
    y += h + gap;
  });
  T(s, "Same weights for query and sentence; 3.95 M parameters", { x: bx, y: y - 0.05, w: bw, h: 0.3, fontSize: 11, italic: true, color: C.slate, align: "center" });
}
img(s, "R9_similarity.png", 4.65, 0.9, 4.9, 3.75);
caption(s, "Real model output: present pair sigma = 0.88, absent pair sigma = 0.31", 4.65, 4.65, 4.9);
T(s, "sigma = max over sentence frames t of cos(z_s[t], v_q)", { x: 4.65, y: 4.95, w: 4.9, h: 0.3, fontSize: 13, bold: true, color: C.teal, align: "center" });
s.addNotes("One encoder with shared weights reads both videos: a small stem, a temporal convolution, positional and domain embeddings, and four Transformer layers with 8-head self-attention. Each frame becomes a unit vector, so dot products are cosine similarities. The decision score sigma is the best match between any sentence frame and the pooled query vector. On the right, real model output: a bright band for the pair that contains the sign, a dark matrix for one that does not.");

// 7. Training ------------------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Training: Contrastive Multiple-Instance Loss", { placeholder: "title" });
img(s, "D4_milnce.png", 0.45, 0.9, 5.6, 4.0);
const ab = [["Training loss", "Dev AUC"], ["BCE only", f3(NO.head.dev.roc_auc)], ["BCE + 0.3 · MIL-NCE", f3(YES.sigma_handmax.dev.roc_auc)]];
s.addTable(ab.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0, color: i === 0 ? C.white : C.ink,
  fill: { color: i === 0 ? C.indigo : (i === 2 ? C.tint : C.white) } } }))),
  { x: 6.3, y: 1.1, w: 3.25, colW: [2.15, 1.1], fontSize: 13, border: { type: "solid", color: "D5DCE4", pt: 0.5 }, rowH: 0.34 });
bullets(s, [
  "BCE alone stays at chance: one yes/no label never says which frames hold the sign",
  "MIL-NCE: the best frame of a true pair must beat other pairs in the batch",
  "Known positives are masked so true matches are not pushed apart",
], { x: 6.3, y: 2.35, w: 3.25, h: 2.8, fontSize: 13 });
s.addNotes("This is the key finding. With only the yes/no loss the same network stays at chance, AUC 0.50. Adding the contrastive multiple-instance loss raises it to 0.76. The loss takes the best-matching frame of each sentence, the multiple-instance step, and asks that a true pair score higher than every other pairing in the batch. Pairs that are already known to match are masked out.");

// 8. Implementation ---------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Implementation", { placeholder: "title" });
const stack = [["Component", "Used"],
  ["Language / DL framework", "Python 3.13, PyTorch 2.11 (CUDA 12.8)"],
  ["Landmarks", "MediaPipe Holistic Landmarker (Tasks API, VIDEO mode)"],
  ["Video / data", "OpenCV, NumPy, pandas"],
  ["Hardware", "1 × NVIDIA RTX 4060 laptop GPU (8 GB)"],
  ["Training cost", "≈ 37 min per model; 4 models (seeds)"],
  ["Model size", "3.95 M parameters per model"]];
s.addTable(stack.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0, color: i === 0 ? C.white : C.ink,
  fill: { color: i === 0 ? C.indigo : (i % 2 ? C.white : C.light) } } }))),
  { x: 0.45, y: 1.0, w: 5.3, colW: [1.9, 3.4], fontSize: 12.5, border: { type: "solid", color: "D5DCE4", pt: 0.5 }, rowH: 0.42 });
card(s, 6.0, 1.0, 3.55, 1.9, "Dataset (WSLP 2026, Task 3)",
  "25,392 labelled train pairs\n1,410 query + 7,857 sentence videos\nval / test: 1,413 pairs, labels hidden", C.teal);
card(s, 6.0, 3.05, 3.55, 2.05, "Validation",
  "5-fold out-of-fold: every labelled pair predicted once by models that never saw it\nchoices made on a separate selection fold", C.saffron);
s.addNotes("Python and PyTorch, MediaPipe for landmarks, OpenCV for video, all on one laptop GPU. Each model trains in about 37 minutes. Since the official labels are hidden, we validate with five-fold out-of-fold evaluation on the labelled training data: every pair is predicted by models that never saw it, and every choice is made on a separate selection fold.");

// 9. Results ------------------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Results", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Earlier training-free system", labels: ["Accuracy", "Macro-F1"], values: [fin.accuracy, fin.macro_f1] },
  { name: "Contrastive system (ours)", labels: ["Accuracy", "Macro-F1"], values: [cand.accuracy, cand.macro_f1] },
], { x: 0.45, y: 0.95, w: 4.7, h: 3.6, barDir: "col", chartColors: ["A9B7C6", C.teal], valAxisMinVal: 0.4, valAxisMaxVal: 0.8,
  valAxisLabelFormatCode: "0.00", showValue: true, dataLabelFormatCode: "0.000", dataLabelFontSize: 11, showLegend: true,
  legendPos: "b", legendFontSize: 11, catAxisLabelFontSize: 12, valAxisLabelFontSize: 10, valGridLine: { color: "E3E8EE" } });
caption(s, "5-fold out-of-fold, all 25,392 labelled pairs", 0.45, 4.6, 4.7);
const res = [["System / protocol", "Acc.", "AUC"],
  ["Training-free (5-fold)", f3(fin.accuracy), "—"],
  ["Ours, 2 seeds (5-fold)", f3(cand.accuracy), f3(cand.roc_auc)],
  ["Ours, 4 seeds (fold 0)", f3(F4dev.accuracy), f3(F4dev.roc_auc)],
  ["Unseen signs (1 model)", "0.611", "0.665"],
  ["Unseen broadcasts (1 model)", "0.669", "0.734"]];
s.addTable(res.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0 || i === 2, color: i === 0 ? C.white : C.ink,
  fill: { color: i === 0 ? C.indigo : (i === 2 ? C.tint : C.white) } } }))),
  { x: 5.35, y: 0.95, w: 4.2, colW: [2.5, 0.85, 0.85], fontSize: 12, border: { type: "solid", color: "D5DCE4", pt: 0.5 }, rowH: 0.36 });
T(s, `+${(dacc.point * 100).toFixed(1)} accuracy points, 95% CI [${(dacc.ci95[0] * 100).toFixed(1)}, ${(dacc.ci95[1] * 100).toFixed(1)}]`,
  { x: 5.35, y: 3.3, w: 4.2, h: 0.35, fontSize: 14, bold: true, color: C.teal });
T(s, "Internal validation on the labelled training data; official test labels are not available, so no official score exists.",
  { x: 5.35, y: 3.75, w: 4.2, h: 0.8, fontSize: 12, italic: true, color: C.slate });
s.addNotes("Across five folds our system reaches 0.715 accuracy and macro-F1 and 0.803 AUC, against 0.591 for our earlier training-free system: plus 12.3 points, with a confidence interval of 9.3 to 15.5. Four seeds reach 0.719 on fold 0. Unseen signs and unseen broadcasts are harder, 0.61 and 0.67. These are internal results; no official test score exists.");

// 10. Discussion -------------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Discussion: What Mattered", { placeholder: "title" });
img(s, "S3_auc.png", 0.45, 1.0, 5.3, 2.6);
caption(s, "Preprocessing study: 60 queries, 622 held-out pairs, fixed system", 0.45, 3.6, 5.3);
bullets(s, [
  "The training loss, not the input, was decisive (0.50 -> 0.76 AUC)",
  "Trimming idle query frames helps; crops, mirroring, speed changes do not",
  "Rejected: larger network, score normalisation, stacking (learned a video shortcut)",
], { x: 6.0, y: 1.05, w: 3.55, h: 3.0, fontSize: 13.5 });
card(s, 0.45, 4.0, 9.1, 1.15, "Main remaining weakness",
  "Hands missing in 19% of signing frames (motion blur, hands seen edge-on); signs never seen in training are much harder (0.61)", C.red);
s.addNotes("Three lessons. First, the loss function made the difference, not the features. Second, a controlled study of query preprocessing showed that trimming idle frames helps, while cropping, mirroring and speed changes do not beyond the noise. Third, several attractive ideas failed; stacking even learned to recognise recurring videos instead of signs. The main weakness is missed hands in fast or edge-on movements.");

// 11. Applications, advantages, limitations ---------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Applications, Advantages and Limitations", { placeholder: "title" });
card(s, 0.45, 1.0, 2.95, 3.4, "Applications",
  "• Search ISL news and education archives by sign\n• Dictionary lookup inside real signing\n• Pre-annotation tool for building ISL datasets\n• Accessibility features for video platforms", C.teal, 15);
card(s, 3.55, 1.0, 2.95, 3.4, "Advantages",
  "• Landmarks: background- and signer-appearance independent\n• Small model (3.95 M), trains in ~37 min on a laptop GPU\n• Works for any query sign, no fixed vocabulary\n• Fully reproducible pipeline", C.green, 15);
card(s, 6.65, 1.0, 2.9, 3.4, "Limitations / trade-offs",
  "• Depends on MediaPipe hand detection\n• Unseen signs much harder (0.61)\n• No timing labels: no verified localisation\n• Internal evaluation only", C.red, 15);
s.addNotes("Applications include searching archives by sign, dictionary lookup in real signing, and pre-annotating new datasets. Advantages: landmarks remove the background, the model is small and quick to train, and it works for any query. Trade-offs: it depends on the hand detector, unseen signs remain hard, and we cannot verify where the sign is without timing labels.");

// 12. Conclusion ---------------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("Conclusion", { placeholder: "title" });
bullets(s, [
  "WPP is sign spotting: find one isolated sign inside continuous signing",
  "Pose landmarks (100 numbers per frame) + a shared Transformer encoder",
  "A contrastive multiple-instance loss turned a model at chance into a working spotter",
  `0.715 accuracy, 0.803 AUC in 5-fold validation (+12.3 points over our earlier system)`,
  "Next: better hand detection, a 5-fold check of the 4-seed system, tuning the loss",
], { x: 0.45, y: 1.05, w: 9.1, h: 4.0, fontSize: 17 });
s.addNotes("To summarise: we treat the task as sign spotting, represent each frame with 100 landmark numbers, and train a shared Transformer with a contrastive multiple-instance loss. That loss was the key. We reach 0.715 accuracy in five-fold validation. Next steps are better hand detection and tuning the loss.");

// 13. References ---------------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENT" }); s.addText("References", { placeholder: "title" });
const refs = [
  "[1] WSLP 2026 Shared Task 3: Word/Sign Presence Prediction. [Online]. Available: https://exploration-lab.github.io/WSLP-2026/task/",
  "[2] C. Lugaresi et al., \"MediaPipe: A framework for building perception pipelines,\" arXiv:1906.08172, 2019.",
  "[3] V. Bazarevsky et al., \"BlazePose: On-device real-time body pose tracking,\" arXiv:2006.10204, 2020.",
  "[4] F. Zhang et al., \"MediaPipe Hands: On-device real-time hand tracking,\" arXiv:2006.10214, 2020.",
  "[5] A. Vaswani et al., \"Attention is all you need,\" in Proc. NeurIPS, 2017.",
  "[6] A. Miech et al., \"End-to-end learning of visual representations from uncurated instructional videos,\" in Proc. CVPR, 2020.",
  "[7] A. van den Oord, Y. Li, and O. Vinyals, \"Representation learning with contrastive predictive coding,\" arXiv:1807.03748, 2018.",
  "[8] Apurbo, Ali, and Hasan, \"Multiple-instance contrastive alignment for pose-based sign spotting,\" in Proc. WSLP, 2026.",
  "[9] L. Momeni, G. Varol, S. Albanie, T. Afouras, and A. Zisserman, \"Watch, read and lookup: Learning to spot signs from multiple supervisors,\" in Proc. ACCV, 2020.",
  "[10] A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning library,\" in Proc. NeurIPS, 2019.",
];
T(s, refs.map((r, i) => ({ text: r, options: { breakLine: i < refs.length - 1, paraSpaceAfter: 4 } })),
  { x: 0.45, y: 0.95, w: 9.1, h: 4.25, fontSize: 13 });
s.addNotes("These are the main sources: the shared task, MediaPipe and its pose and hand models, the Transformer, the MIL-NCE and InfoNCE losses, the sign-spotting work this builds on, and PyTorch.");

// 14. Thank you / Q&A --------------------------------------------------------------------------------------
s = pres.addSlide({ masterName: "TITLE" });
T(s, "Thank you", { x: 0.6, y: 1.6, w: 8.8, h: 0.9, fontSize: 40, bold: true, color: C.white, fontFace: "Cambria" });
T(s, "Questions?", { x: 0.6, y: 2.55, w: 8.8, h: 0.6, fontSize: 24, color: "9FD3CC" });
T(s, "Balaaditya Kamal  ·  Roll no. 002310501072", { x: 0.6, y: 4.3, w: 8.8, h: 0.4, fontSize: 14, color: "CADCFC" });

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
