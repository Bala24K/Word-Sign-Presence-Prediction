// Builds reports/WSLP_Weekly_Progress_Presentation.pptx
// Every number below was read from reports/experiments/*/metrics.json (see scripts/make_report_figures.py
// and the audit in reports/WEEKLY_PROGRESS_REPORT.md). Run: node tools/docs/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "reports", "figures", "presentation");
const OUT = path.join(ROOT, "reports", "WSLP_Weekly_Progress_Presentation.pptx");
const SKILL = process.env.PPTX_SKILL_DIR;

const M = (n) => JSON.parse(fs.readFileSync(path.join(ROOT, "reports", "experiments", n, "metrics.json"))).dev;
const ENS = JSON.parse(fs.readFileSync(path.join(ROOT, "reports", "ensemble_probe.json")));
const HAND = JSON.parse(fs.readFileSync(path.join(FIG, "hand_detection.json")));
const F = JSON.parse(fs.readFileSync(path.join(ROOT, "reports", "experiments", "F1_final_system", "metrics.json")));
const FE = F.dev_eligible_comparison, FS = F.dev_eligible_selected, FD = F.dev, FA = F.inference_audit;
const f3 = (x) => (Math.round(x * 1000) / 1000).toFixed(3);
const r3 = (x) => Math.round(x * 1000) / 1000;

const THEME = {
  name: "WSLP Indigo",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "1E2A44", lt2: "F1F4F7",
    accent1: "00897B", accent2: "C7782A", accent3: "5B6B82", accent4: "A9B7C6",
    accent5: "B23A48", accent6: "3D6A4A", hlink: "00897B", folHlink: "5B6B82",
  },
};
const HEX = { ink: "1B2333", indigo: "1E2A44", teal: "00897B", saffron: "C7782A", slate: "5B6B82",
  mist: "A9B7C6", light: "F1F4F7", grid: "E3E8EE", red: "B23A48", white: "FFFFFF",
  tealTint: "E3F2F0", saffronTint: "F8EEE2", redTint: "F7E6E8" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Word/Sign Presence Prediction in Indian Sign Language — WSLP 2026";
pres.subject = "Weekly research and implementation progress report";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.indigo },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.3, fontFace: "Cambria",
      fontSize: 32, bold: true, color: HEX.white, valign: "top", margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.7, w: 8.8, h: 0.45, fontFace: "Calibri",
      fontSize: 17, color: "CADCFC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.white },
  margin: [0.4, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.62, fontFace: "Cambria",
      fontSize: 26, bold: true, color: HEX.indigo, valign: "middle", margin: 0, align: "left" }, text: "" } },
    { text: { text: "WSLP 2026 · Task 3 WPP · Research progress", options: { x: 0.5, y: 5.27, w: 5, h: 0.25,
      fontFace: "Calibri", fontSize: 9, color: HEX.slate, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.27, w: 0.5, h: 0.25, fontFace: "Calibri", fontSize: 9, color: HEX.slate, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.indigo },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.62, fontFace: "Cambria",
      fontSize: 26, bold: true, color: HEX.white, valign: "middle", margin: 0, align: "left" }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.27, w: 0.5, h: 0.25, fontFace: "Calibri", fontSize: 9, color: "CADCFC", align: "right" },
});

// ---------- helpers ----------
const T = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: "Calibri", color: HEX.ink,
  margin: 0, valign: "top" }, o));
function tiles(slide, x, y, n, w, gap, colorFn, name) {
  for (let i = 0; i < n; i++) {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + i * (w + gap), y, w, h: w * 0.78, rectRadius: 0.05,
      fill: { color: colorFn(i) }, line: { color: colorFn(i), width: 0.5 }, objectName: `${name}-${i}` });
  }
}
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: { color: fill, width: 0.5 }, objectName: name });
}
// Lines must have non-negative extents (negative w/h makes PowerPoint reject the file): flip instead.
function seg(slide, x1, y1, x2, y2, line) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1, line });
}
function arrow(slide, x1, y1, x2, y2, color, dash) {
  seg(slide, x1, y1, x2, y2, { color: color || HEX.slate, width: 1.5, endArrowType: "triangle", dashType: dash || "solid" });
}
const chartBase = (title, axisTitle = "score (0–1)") => ({
  showValAxisTitle: true, valAxisTitle: axisTitle, valAxisTitleFontSize: 9, valAxisTitleColor: HEX.slate, valAxisTitleFontFace: "+mn-lt",
  showTitle: true, title, titleFontSize: 11, titleColor: HEX.ink, titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.slate, catAxisLabelFontSize: 9, valAxisLabelFontSize: 9,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  showValue: true, dataLabelFontSize: 8, dataLabelColor: HEX.ink, dataLabelFontFace: "+mn-lt",
  dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00",
  showLegend: true, legendPos: "t", legendFontSize: 9, legendFontFace: "+mn-lt", legendColor: HEX.ink,
});

// ===== Slide 1 — Title =====
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
tiles(s, 0.6, 0.55, 16, 0.34, 0.08, (i) => (i >= 6 && i <= 9 ? HEX.saffron : "34425F"), "motif");
T(s, "query sign found inside a continuous sentence", { x: 0.6, y: 0.9, w: 6, h: 0.3, fontSize: 10, color: HEX.mist, italic: true });
s.addText("Word/Sign Presence Prediction in Indian Sign Language — WSLP 2026", { placeholder: "title" });
s.addText("Research Progress Report: Final System, Results and Evaluation", { placeholder: "body" });
const meta = [["Student", "[Student name]"], ["Reg. / roll no.", "[Registration number]"], ["Department", "[Department]"],
  ["Supervisor", "[Project supervisor]"], ["Institution", "[Institution]"], ["Reporting week", "[Week / dates]"]];
meta.forEach(([k, v], i) => {
  const cx = 0.6 + (i % 2) * 4.4, cy = 3.45 + Math.floor(i / 2) * 0.42;
  T(s, [{ text: k + "   ", options: { color: HEX.mist, fontSize: 12 } }, { text: v, options: { color: HEX.white, fontSize: 12, bold: true } }],
    { x: cx, y: cy, w: 4.2, h: 0.35 });
});
T(s, "WSLP 2026 Shared Task 3 (co-located with EMNLP 2026) · Dataset: Exploration-Lab/WSLP (Hugging Face)",
  { x: 0.6, y: 4.95, w: 8.8, h: 0.3, fontSize: 10, color: HEX.mist });
s.addNotes("Good morning. This week I am reporting on our work for WSLP 2026 Task 3, Word/Sign Presence Prediction for Indian Sign Language. In one sentence: given a short video of a single sign and a longer video of someone signing a full sentence, we must decide whether that sign appears in the sentence. I will cover the problem, the data, the pipeline, the algorithms we tested, how we evaluated them honestly, the final system we selected, and its limitations. Everything I show is measured on held-out training data, because the official validation and test labels are not released.");

// ===== Slide 2 — Problem =====
pres.addSection({ title: "Problem and data" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and data" });
s.addText("Is this sign somewhere inside this sentence?", { placeholder: "title" });
T(s, "Query: short isolated sign video", { x: 0.5, y: 1.15, w: 4, h: 0.3, fontSize: 13, bold: true, color: HEX.teal });
tiles(s, 0.5, 1.5, 4, 0.42, 0.08, () => HEX.teal, "query");
T(s, "Sentence: longer continuous signing video", { x: 0.5, y: 2.2, w: 5, h: 0.3, fontSize: 13, bold: true, color: HEX.slate });
tiles(s, 0.5, 2.55, 11, 0.42, 0.08, (i) => (i >= 4 && i <= 7 ? HEX.saffron : HEX.mist), "sentence");
T(s, "position, speed and coarticulation unknown", { x: 2.5, y: 3.0, w: 3.0, h: 0.3, fontSize: 11, italic: true, color: HEX.saffron, align: "center" });
arrow(s, 3.35, 3.4, 3.35, 3.85, HEX.slate);
card(s, 2.15, 3.9, 2.4, 0.75, HEX.indigo, "output");
T(s, [{ text: "is_present", options: { fontSize: 12, color: HEX.mist, breakLine: true } }, { text: "1 = present · 0 = absent", options: { fontSize: 14, bold: true, color: HEX.white } }],
  { x: 2.25, y: 3.98, w: 2.2, h: 0.6, align: "center" });
const cmp = [["Isolated sign recognition", "one clip → one word label", HEX.light, HEX.ink],
  ["Sign language translation", "sentence video → English text", HEX.light, HEX.ink],
  ["Presence prediction (ours)", "(query, sentence) → 1 / 0\nneeds a temporal search, not a label", HEX.tealTint, HEX.teal]];
cmp.forEach(([h, d, f, hc], i) => {
  const y = 1.15 + i * 1.22;
  card(s, 6.1, y, 3.4, 1.05, f, "cmp-" + i);
  T(s, [{ text: h, options: { bold: true, fontSize: 13, color: hc, breakLine: true } }, { text: d, options: { fontSize: 12, color: HEX.ink } }],
    { x: 6.25, y: y + 0.12, w: 3.1, h: 0.85 });
});
s.addNotes("This slide defines the task. The input is a pair: a short query video showing one sign in isolation, and a longer sentence video where someone signs continuously. The output is a single bit, is_present. What makes this hard is that we do not know where in the sentence the sign might be, how fast it is signed, or how it blends with neighbouring signs, which is called coarticulation. That is why this is different from isolated sign recognition, where one clip maps to one word, and from translation, where a whole sentence maps to English text. Here we need a temporal search: find the best-matching part of the sentence and decide whether it is close enough to the query.");

// ===== Slide 3 — Dataset =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and data" });
s.addText("Dataset: many annotated pairs built from few videos", { placeholder: "title" });
const stats = [["25,432", "training annotation rows", "12,716 positive · 12,716 negative\n40 duplicate rows → 25,392 unique"],
  ["1,410", "training query videos", "each reused in ~18 pairs on average"],
  ["7,857", "training sentence videos", "each reused in ~3.2 pairs on average"],
  ["1,413 + 1,413", "validation + test pairs", "no ground-truth labels released\n1 duplicate test row handled"]];
stats.forEach(([n, l, d], i) => {
  const x = 0.5 + (i % 2) * 2.75, y = 1.12 + Math.floor(i / 2) * 1.62;
  card(s, x, y, 2.6, 1.48, HEX.light, "stat-" + i);
  T(s, n, { x: x + 0.15, y: y + 0.1, w: 2.35, h: 0.5, fontSize: 24, bold: true, color: HEX.indigo, fontFace: "Cambria" });
  T(s, l, { x: x + 0.15, y: y + 0.6, w: 2.35, h: 0.28, fontSize: 12, bold: true, color: HEX.teal });
  T(s, d, { x: x + 0.15, y: y + 0.88, w: 2.35, h: 0.55, fontSize: 10.5, color: HEX.slate });
});
// videos vs pairs diagram
T(s, "query videos", { x: 6.25, y: 1.12, w: 1.3, h: 0.25, fontSize: 11, bold: true, color: HEX.teal });
T(s, "sentence videos", { x: 8.15, y: 1.12, w: 1.4, h: 0.25, fontSize: 11, bold: true, color: HEX.slate });
const qy = [1.55, 2.25, 2.95], sy = [1.45, 2.0, 2.55, 3.1];
const links = [[0, 0], [0, 1], [0, 3], [1, 1], [1, 2], [2, 0], [2, 2], [2, 3]];
links.forEach(([a, b], k) => seg(s, 6.85, qy[a] + 0.18, 8.25, sy[b] + 0.15, { color: k % 3 === 0 ? HEX.saffron : HEX.mist, width: 1.2 }));
qy.forEach((y, i) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.35, y, w: 0.5, h: 0.36, rectRadius: 0.05, fill: { color: HEX.teal }, line: { color: HEX.teal }, objectName: "qv-" + i }));
sy.forEach((y, i) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.25, y, w: 0.9, h: 0.3, rectRadius: 0.05, fill: { color: HEX.mist }, line: { color: HEX.mist }, objectName: "sv-" + i }));
T(s, "Each line is one annotation: a (sentence, query) pair with label 1/0. Labels belong to pairs, not to videos.",
  { x: 6.2, y: 3.55, w: 3.3, h: 0.6, fontSize: 10.5, color: HEX.ink });
card(s, 0.5, 4.45, 9.0, 0.65, HEX.tealTint, "overlap");
T(s, [{ text: "Key observation  ", options: { bold: true, color: HEX.teal } },
  { text: "99.6% of validation queries and 96.4% of validation sentences also appear in training (test: 99.7% / 96.0%), yet 0 validation pairs repeat a training pair: the official sets are new pairings of mostly seen videos." }],
  { x: 0.65, y: 4.52, w: 8.7, h: 0.55, fontSize: 11, valign: "middle" });
s.addNotes("These numbers come from our own audit scripts. The training CSV has 25,432 rows, perfectly balanced, and 40 exact duplicate rows, which leaves 25,392 unique pairs. But there are only 1,410 query videos and 7,857 sentence videos: each video is reused in many pairs. That matters, because a label belongs to a pair, not a video. The validation and test CSVs have 1,413 rows each and only two columns, so there are no labels; one test row is an exact duplicate, and we keep it so the submission preserves row order. A key observation: almost all validation and test videos also appear in training, but none of the pairings do. So the official evaluation is about new combinations of mostly familiar videos.");

// ===== Slide 4 — Architecture =====
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("System architecture", { placeholder: "title" });
const row1 = ["Raw videos\n(query, sentence)", "Decode + sample\n~15 fps", "MediaPipe Holistic\nlandmarks", "Normalize +\nfeaturize (100-d)"];
const row2 = ["Temporal sequence\nT × 100", "A9 SDTW score\n+ exemplar score", "Calibrated fusion\n(w = 0.75)", "Policy → 1 / 0\n(A9 fallback)"];
const bw = 1.9, bh = 0.78, gx = 0.47;
row1.forEach((t, i) => { const x = 0.5 + i * (bw + gx); card(s, x, 1.2, bw, bh, i === 2 ? HEX.indigo : HEX.teal, "p1-" + i);
  T(s, t, { x: x + 0.05, y: 1.2, w: bw - 0.1, h: bh, fontSize: 12, bold: true, color: HEX.white, align: "center", valign: "middle" });
  if (i < 3) arrow(s, x + bw + 0.04, 1.59, x + bw + gx - 0.04, 1.59, HEX.slate); });
arrow(s, 0.5 + 3 * (bw + gx) + bw / 2, 1.2 + bh + 0.04, 0.5 + 3 * (bw + gx) + bw / 2, 2.3 - 0.04, HEX.slate);
// second row flows right-to-left: Temporal sequence sits under "Normalize" (column 3)
row2.forEach((t, i) => { const col = 3 - i; const x = 0.5 + col * (bw + gx); card(s, x, 2.3, bw, bh, i === 1 ? HEX.saffron : HEX.teal, "p2-" + i);
  T(s, t, { x: x + 0.05, y: 2.3, w: bw - 0.1, h: bh, fontSize: 12, bold: true, color: HEX.white, align: "center", valign: "middle" });
  if (i < 3) arrow(s, x - 0.04, 2.69, x - gx + 0.04, 2.69, HEX.slate); });
T(s, "Matching variants: global pooling · sliding window · subsequence DTW (Euclidean / cosine) · s-norm · exemplar spotting",
  { x: 0.5, y: 3.17, w: 9, h: 0.3, fontSize: 11, italic: true, color: HEX.saffron });
const fut = [["Learned models", "simCNN matcher, MIL spotter — implemented, below the baselines", "solid"],
  ["Final policy (implemented)", "fusion if the query has training exemplars, otherwise A9 alone", "solid"],
  ["Better query hand landmarks", "future work: crop / detector study (probe: 0.56 → 0.61)", "dash"]];
fut.forEach(([h, d, st], i) => { const x = 0.5 + i * 3.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.6, w: 2.9, h: 1.0, rectRadius: 0.08, fill: { color: HEX.white },
    line: { color: st === "dash" ? HEX.slate : HEX.mist, width: 1.25, dashType: st === "dash" ? "dash" : "solid" }, objectName: "fut-" + i });
  T(s, [{ text: h, options: { bold: true, fontSize: 12, color: HEX.indigo, breakLine: true } }, { text: d, options: { fontSize: 10.5, color: HEX.slate } }],
    { x: x + 0.12, y: 3.68, w: 2.66, h: 0.85 }); });
T(s, [{ text: "Filled or solid outline = implemented and verified    ", options: { color: HEX.teal, bold: true } }, { text: "Dashed outline = future work", options: { color: HEX.slate, bold: true } }],
  { x: 0.5, y: 4.75, w: 9, h: 0.3, fontSize: 10.5 });
s.addNotes("This is the pipeline as it exists in the repository. We decode each video and keep about 15 frames per second. MediaPipe Holistic gives us body and hand landmarks per frame. We normalize them into a 100-number vector per frame, so a video becomes a sequence of length T by 100. Two scorers then look at each pair: A9, which aligns the query with the sentence, and exemplar spotting, which compares the sentence with other training sentences for the same query. A calibrated fusion combines them, and a policy falls back to A9 alone when the query has no training exemplars. Everything filled is implemented and verified end to end; the command-line tool reproduces our final submission files exactly. The learned models are implemented but weaker; the dashed box is future work.");

// ===== Slide 5 — Features =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Feature extraction and preprocessing", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_landmarks.png"), x: 0.45, y: 1.0, w: 3.2, h: 3.92, altText: "MediaPipe landmarks of a real sentence frame: 7 body points and two 21-point hands" });
const steps = [["1", "Sample frames at ~15 fps", "query 25 fps and sentence 30 fps videos become comparable"],
  ["2", "MediaPipe Holistic per frame", "33 pose + 21 left-hand + 21 right-hand landmarks"],
  ["3", "Trim idle frames (queries)", "keep frames where a hand is raised"],
  ["4", "Interpolate missing landmarks", "linear in time; never-seen hand → zeros + flag"],
  ["5", "Body frame normalization", "origin = shoulder midpoint, unit = shoulder width"],
  ["6", "Wrist-relative hand shape", "scaled by wrist-to-middle-knuckle length"]];
steps.forEach(([n, h, d], i) => { const y = 1.0 + i * 0.5;
  s.addShape(pres.shapes.OVAL, { x: 3.85, y: y + 0.04, w: 0.32, h: 0.32, fill: { color: HEX.teal }, line: { color: HEX.teal }, objectName: "step-" + n });
  T(s, n, { x: 3.85, y: y + 0.04, w: 0.32, h: 0.32, fontSize: 11, bold: true, color: HEX.white, align: "center", valign: "middle" });
  T(s, [{ text: h + "  ", options: { bold: true, fontSize: 12, color: HEX.ink } }, { text: d, options: { fontSize: 10.5, color: HEX.slate } }],
    { x: 4.3, y: y + 0.02, w: 5.2, h: 0.42, valign: "middle" }); });
// 100-d segmented bar
const segs = [["body 14", 14, HEX.indigo], ["left-hand shape 42", 42, HEX.teal], ["right-hand shape 42", 42, HEX.saffron], ["", 2, HEX.slate]];
let sx = 3.85; const unit = 5.0 / 100;
segs.forEach(([l, n, col], i) => { s.addShape(pres.shapes.RECTANGLE, { x: sx, y: 4.15, w: n * unit - 0.02, h: 0.36, fill: { color: col }, line: { color: col }, objectName: "seg-" + i });
  if (l) T(s, l, { x: sx, y: 4.15, w: n * unit, h: 0.36, fontSize: 10, bold: true, color: HEX.white, align: "center", valign: "middle" }); sx += n * unit; });
T(s, "one frame = 100 numbers (+2 hand-visible flags at the end); velocity option doubles it to 200", { x: 3.85, y: 4.55, w: 5.65, h: 0.25, fontSize: 10, color: HEX.slate });
T(s, [{ text: "9,329 / 9,329", options: { bold: true, color: HEX.teal } }, { text: " unique videos extracted · 0 failures · 0 corrupt files" }],
  { x: 3.85, y: 4.85, w: 5.65, h: 0.3, fontSize: 12 });
s.addNotes("Raw pixels change with lighting, clothing and background, so we convert each frame into numbers that describe the signer's body and hands. MediaPipe Holistic gives 33 body landmarks and 21 landmarks per hand. In our code the order is: sample frames at about 15 fps; for queries, trim the idle frames before and after the sign; fill short gaps where a hand was not detected by linear interpolation; express the body in a frame centred between the shoulders and scaled by shoulder width, so position and camera distance do not matter; and describe each hand's shape relative to its own wrist. That gives 14 body numbers, 42 per hand, plus two flags that say whether each hand was seen: 100 numbers per frame. We extracted all 9,329 unique videos with zero failures.");

// ===== Slide 6 — Matching =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Temporal matching algorithms", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_sdtw.png"), x: 0.45, y: 1.0, w: 5.55, h: 2.27, altText: "Subsequence DTW cost matrix with the best warping path and matched interval (synthetic example)" });
card(s, 0.45, 3.42, 5.55, 1.68, HEX.light, "eq");
T(s, [{ text: "Subsequence DTW as implemented (steps (1,1), (1,2), (2,1))", options: { bold: true, fontSize: 11, color: HEX.indigo, breakLine: true } },
  { text: "C(0, j) = d(q₀, sⱼ)    ← free start anywhere in the sentence", options: { fontSize: 11, breakLine: true } },
  { text: "C(i, j) = min{ C(i−1, j−1) + d(i,j),   C(i−1, j−2) + ½[d(i,j−1) + d(i,j)],", options: { fontSize: 11, breakLine: true } },
  { text: "                    C(i−2, j−1) + d(i−1,j) + d(i,j) }", options: { fontSize: 11, breakLine: true } },
  { text: "score = min over j of C(Tq−1, j) / Tq    ← free end, normalized by query length", options: { fontSize: 11, breakLine: true } },
  { text: "cosine distance d(q,s) = 1 − q·s / (‖q‖ ‖s‖)", options: { fontSize: 11 } }],
  { x: 0.6, y: 3.5, w: 5.3, h: 1.55, fontFace: "Calibri" });
const meth = [["Global pooling", "average each video into one vector; no timing"],
  ["Sliding window", "stretch query ×0.75/1/1.33, slide, keep best"],
  ["Subsequence DTW", "elastic alignment to the best sentence segment"],
  ["Cosine distance", "compares the direction of the pose vectors"],
  ["s-norm", "z-score against 50 cohort videos per query and per sentence"],
  ["Exemplar spotting", "match the sentence to other training sentences labelled for this query"]];
meth.forEach(([h, d], i) => { const y = 1.0 + i * 0.68;
  s.addShape(pres.shapes.OVAL, { x: 6.25, y: y + 0.08, w: 0.22, h: 0.22, fill: { color: i === 5 ? HEX.saffron : HEX.teal }, line: { color: HEX.white }, objectName: "m-" + i });
  T(s, [{ text: h, options: { bold: true, fontSize: 12, color: HEX.ink, breakLine: true } }, { text: d, options: { fontSize: 10.5, color: HEX.slate } }],
    { x: 6.6, y, w: 2.9, h: 0.62 }); });
s.addNotes("The core question is how to find a short sequence inside a longer one. Global pooling averages each video into one vector, which throws away timing. A sliding window stretches the query to three lengths and slides it along the sentence. Subsequence dynamic time warping is more flexible: it aligns every query frame to sentence frames, allowing local speed changes, but the start and end on the sentence axis are free, so the query can match any segment. Our implementation uses slope-constrained steps so one frame cannot absorb the whole sequence, and divides the cost by the query length. Cosine distance compares the direction of the pose vectors rather than their magnitude. S-norm rescales each score using how that query and that sentence score against 50 random videos. Exemplar spotting compares the sentence with other training sentences that are known to contain or not contain this query.");

// ===== Slide 7 — Exemplar spotting =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Exemplar spotting: compare news with news", { placeholder: "title" });
T(s, "Why", { x: 0.5, y: 1.05, w: 4.2, h: 0.3, fontSize: 14, bold: true, color: HEX.teal });
T(s, [{ text: "Query videos are studio dictionary signs; sentences are news broadcasts. Instead of crossing that gap, compare the target sentence with " },
  { text: "other training sentences", options: { bold: true } }, { text: " whose labels say they do (or do not) contain the query." }],
  { x: 0.5, y: 1.38, w: 4.3, h: 1.05, fontSize: 12 });
const exSteps = ["Pick ≤ 8 positive + ≤ 8 negative exemplar sentences (never the target, never the same broadcast)",
  "Cut exemplars into 12-frame windows (stride 4)", "SDTW each window inside the target; z-score against 64 cohort sentences",
  "score = mean best-window similarity to positives − to negatives"];
exSteps.forEach((t, i) => { const y = 2.55 + i * 0.6;
  s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.08, w: 0.3, h: 0.3, fill: { color: HEX.saffron }, line: { color: HEX.saffron }, objectName: "exs-" + i });
  T(s, String(i + 1), { x: 0.5, y: y + 0.08, w: 0.3, h: 0.3, fontSize: 11, bold: true, color: HEX.white, align: "center", valign: "middle" });
  T(s, t, { x: 0.92, y, w: 3.9, h: 0.55, fontSize: 11, valign: "middle" }); });
T(s, "target sentence", { x: 5.2, y: 1.05, w: 2.5, h: 0.25, fontSize: 11, bold: true, color: HEX.slate });
tiles(s, 5.2, 1.35, 10, 0.36, 0.06, (i) => (i >= 3 && i <= 5 ? HEX.saffron : HEX.mist), "tgt");
T(s, "positive exemplars (contain the query)", { x: 5.2, y: 1.95, w: 4.3, h: 0.25, fontSize: 11, bold: true, color: HEX.teal });
[0, 1].forEach((r) => tiles(s, 5.2, 2.25 + r * 0.38, 10, 0.36, 0.06, (i) => (i >= 5 - 3 * r && i <= 7 - 3 * r ? HEX.teal : HEX.mist), "pos" + r));
T(s, "negative exemplars", { x: 5.2, y: 3.1, w: 4.3, h: 0.25, fontSize: 11, bold: true, color: HEX.slate });
tiles(s, 5.2, 3.4, 10, 0.36, 0.06, () => HEX.grid, "neg0");
card(s, 5.2, 3.95, 4.3, 1.15, HEX.light, "ex-res");
T(s, [{ text: "Pair-dev evidence (n = 5,034)", options: { bold: true, color: HEX.indigo, breakLine: true } },
  { text: "B2 exemplar (same-source excluded): acc 0.570, AUC 0.598", options: { breakLine: true } },
  { text: "B3 = B2 with order-independent sampling: acc 0.572, AUC 0.598", options: { breakLine: true } },
  { text: "Needs labelled training sentences: not usable for unseen queries", options: { color: HEX.red } }],
  { x: 5.35, y: 4.02, w: 4.05, h: 1.05, fontSize: 10.5 });
s.addNotes("Why exemplars? Our biggest problem is the domain gap: the query is a studio recording, the sentence a news broadcast. But the training data contains many news sentences that are labelled for the same query. So instead of comparing the target sentence with the studio query, we compare it with other news sentences that are known to contain the query, and with sentences known not to contain it. Each exemplar is cut into short windows, each window is aligned inside the target with subsequence DTW, and its score is normalised against random sentences so that generic movements do not count. The final score is how much more the target resembles the positive exemplars than the negative ones. We never use the target sentence itself, and never clips from the same broadcast, which guards against matching the signer or the topic instead of the sign. On the pair protocol this gives 57 percent accuracy and AUC 0.598. Its limitation: it needs labelled training sentences, so it cannot be used for a query never seen in training.");

// ===== Slide 8 — Methodology & leakage =====
pres.addSection({ title: "Evaluation and results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation and results" });
s.addText("Evaluation protocol and data leakage", { placeholder: "title" });
const prot = [["qgroup", "split by query_id", "Every dev query is unseen in fit. Tests generalization to new signs.", HEX.teal, HEX.tealTint],
  ["pair", "split by (sentence, query) pair", "Videos recur, pairings are new: mirrors the official val/test design.", HEX.saffron, HEX.saffronTint]];
prot.forEach(([h, sub, d, col, tint], i) => { const y = 1.05 + i * 1.6;
  card(s, 0.5, y, 5.3, 1.45, tint, "prot-" + i);
  T(s, [{ text: h + "  ", options: { bold: true, fontSize: 15, color: col, fontFace: "Cambria" } }, { text: sub, options: { fontSize: 11, color: HEX.slate } }],
    { x: 0.65, y: y + 0.1, w: 5.0, h: 0.35 });
  const fx = 0.65, fw = 5.0;
  [["fit 70%", 0.7, HEX.slate], ["sel 10%", 0.1, HEX.indigo], ["dev 20%", 0.2, col]].reduce((xx, [l, f, c2], k) => {
    s.addShape(pres.shapes.RECTANGLE, { x: xx, y: y + 0.5, w: fw * f - 0.03, h: 0.32, fill: { color: c2 }, line: { color: c2 }, objectName: `fold-${i}-${k}` });
    T(s, l, { x: xx, y: y + 0.5, w: fw * f, h: 0.32, fontSize: 10, bold: true, color: HEX.white, align: "center", valign: "middle" });
    return xx + fw * f; }, fx);
  T(s, d, { x: 0.65, y: y + 0.9, w: 5.0, h: 0.45, fontSize: 11 }); });
T(s, "fit: tune / fit thresholds · sel: model selection · dev: reported once. Folds are stable hashes, never row order.",
  { x: 0.5, y: 4.3, w: 5.3, h: 0.45, fontSize: 10, color: HEX.slate });
card(s, 6.1, 1.05, 3.4, 3.15, HEX.redTint, "artifact");
T(s, [{ text: "Dataset artifact — NOT a model", options: { bold: true, fontSize: 13, color: HEX.red, breakLine: true } },
  { text: "Using only the labels of a sentence's other training pairs (no video at all):", options: { fontSize: 11, breakLine: true } }],
  { x: 6.25, y: 1.15, w: 3.1, h: 0.9 });
T(s, "0.780 acc · 0.861 AUC", { x: 6.25, y: 2.08, w: 3.1, h: 0.45, fontSize: 18, bold: true, color: HEX.red, fontFace: "Cambria" });
T(s, [{ text: "pair dev, n = 5,034. This comes from how the annotations were constructed, not from sign recognition. ", options: { breakLine: true } },
  { text: "It is excluded from every method and must never be presented as our model performance.", options: { bold: true } }],
  { x: 6.25, y: 2.6, w: 3.1, h: 1.5, fontSize: 11 });
s.addNotes("Because the official labels are hidden, we evaluate on held-out training pairs, split into fit, selection and development folds by a stable hash. We use two protocols. In qgroup, all pairs of a query go to the same fold, so the dev queries are signs the method has never seen. In pair, we split individual pairs, so videos recur but pairings are new, which is exactly how the official sets are built. Numbers under the two protocols are not directly comparable. On the right is an important honesty point. If you ignore the video completely and only count how many positive and negative labels a sentence has elsewhere in training, you get 78% accuracy. That is an artifact of how the dataset was constructed. We do not use it, and it is not our model's performance. One more honesty point: only the final fusion was calibrated strictly on the selection fold. Earlier design choices, like picking cosine plus s-norm or adding same-source exclusion, were made after looking at dev results, so our dev numbers may be slightly optimistic.");

// ===== Slide 8 — Results =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation and results" });
s.addText("Experimental results (held-out dev folds)", { placeholder: "title" });
const qn = [["A1 global", "A1_global"], ["A2 sliding", "A2_sliding"], ["A3 SDTW", "A3_sdtw"], ["A7 SDTW-cos", "A7_sdtw_cos"], ["A9 +s-norm", "A9_sdtw_cos_snorm"]];
const pd3 = [["A9p alone", FE.A9p_alone], ["Exemplar B3", FE.exemplar_alone], ["Ensemble w=0.75", FS]];
const mk = (arr) => [{ name: "Accuracy", labels: arr.map((a) => a[0]), values: arr.map((a) => r3(M(a[1]).accuracy)) },
  { name: "ROC-AUC", labels: arr.map((a) => a[0]), values: arr.map((a) => r3(M(a[1]).roc_auc)) }];
s.addChart(pres.charts.BAR, mk(qn), Object.assign(chartBase(`qgroup · unseen queries · n = ${M("A9_sdtw_cos_snorm").n.toLocaleString("en-US")}`),
  { x: 0.4, y: 1.0, w: 5.4, h: 3.35, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [HEX.teal, HEX.saffron],
    valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd" }));
s.addChart(pres.charts.BAR, [{ name: "Accuracy", labels: pd3.map((a) => a[0]), values: pd3.map((a) => r3(a[1].accuracy)) },
  { name: "ROC-AUC", labels: pd3.map((a) => a[0]), values: pd3.map((a) => r3(a[1].roc_auc)) }], Object.assign(chartBase(`pair · same eligible subset · n = ${F.dev_eligible_n.toLocaleString("en-US")}`),
  { x: 5.95, y: 1.0, w: 3.65, h: 3.35, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [HEX.teal, HEX.saffron],
    valAxisMinVal: 0.45, valAxisMaxVal: 0.65, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd" }));
T(s, "Value axes start at 0.45; chance = 0.50. Compare methods within a chart, not across the two protocols.",
  { x: 0.5, y: 4.38, w: 9, h: 0.25, fontSize: 10, color: HEX.slate });
T(s, [{ text: "Best: ", options: { bold: true } }, { text: "A9 for unseen queries (qgroup acc 0.550, AUC 0.582) · calibrated ensemble under pair (eligible acc " + f3(FS.accuracy) + ", AUC " + f3(FS.roc_auc) + "; full pair-dev with fallback acc " + f3(FD.accuracy) + ", n = 5,034)." }],
  { x: 0.5, y: 4.65, w: 9, h: 0.5, fontSize: 11 });
s.addNotes("Here are the measured results. Left, the qgroup protocol on 4,239 dev pairs with unseen queries: global pooling is near chance; temporal methods are better; switching from Euclidean to cosine distance gives the largest jump; and s-norm adds a little more. A9, cosine SDTW with s-norm, is best at 55.0% accuracy and AUC 0.582. Right, the pair protocol, compared fairly on the same 4,879 dev pairs for which exemplars exist: A9 alone, exemplar spotting alone, and the calibrated ensemble. The ensemble is best: 58.9 percent accuracy and AUC 0.623. On all 5,034 pair-dev pairs, including the 155 that fall back to A9, the final policy reaches 58.6 percent accuracy. Note the axes start at 0.45: these are modest gains above chance.");

// ===== Slide 9 — Ablations & learned =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation and results" });
s.addText("Ablation study and learned models", { placeholder: "title" });
const abl = [["Normalization", "A4_sdtw_raw", "A3_sdtw"], ["Idle trim", "A5_sdtw_notrim", "A3_sdtw"], ["Cosine", "A3_sdtw", "A7_sdtw_cos"],
  ["s-norm (Eucl.)", "A3_sdtw", "A8_sdtw_snorm"], ["s-norm (cos)", "A7_sdtw_cos", "A9_sdtw_cos_snorm"]];
s.addChart(pres.charts.BAR, [{ name: "without", labels: abl.map((a) => a[0]), values: abl.map((a) => r3(M(a[1]).roc_auc)) },
  { name: "with", labels: abl.map((a) => a[0]), values: abl.map((a) => r3(M(a[2]).roc_auc)) }],
  Object.assign(chartBase("Ablations · ROC-AUC · qgroup dev (n = 4,239)", "ROC-AUC"), { x: 0.4, y: 1.0, w: 5.3, h: 3.4, barDir: "col", barGrouping: "clustered",
    barGapWidthPct: 60, chartColors: [HEX.mist, HEX.teal], valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd" }));
const lv = [["L1 learned matcher (qgroup)", "L1_match_q"], ["L3 MIL spotter (qgroup)", "L3_mil_q"], ["A9 baseline (qgroup)", "A9_sdtw_cos_snorm"],
  ["L2 MIL spotter (pair)", "L2_mil_pair"], ["B2 exemplar (pair)", "B2_exemplar_pair_exclsrc"]];
s.addChart(pres.charts.BAR, [{ name: "ROC-AUC", labels: lv.map((a) => a[0]), values: lv.map((a) => r3(M(a[1]).roc_auc)) }],
  Object.assign(chartBase("Learned vs training-free · ROC-AUC", "ROC-AUC"), { x: 5.85, y: 1.0, w: 3.75, h: 3.4, barDir: "bar", chartColors: [HEX.slate],
    valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd", showLegend: false, catAxisOrientation: "maxMin" }));
T(s, [{ text: "Every component helps; cosine helps most. ", options: { bold: true } },
  { text: "Negative results: learned models underfit (loss 0.693 → 0.680); cosine exemplar windows (sel AUC 0.605 vs 0.613) and hand down-weighting (dev AUC 0.567–0.570 vs 0.570) were not adopted." }],
  { x: 0.5, y: 4.48, w: 9, h: 0.65, fontSize: 11 });
s.addNotes("An ablation removes one component at a time to see whether it really helps. All of these are SDTW on the qgroup dev set. Raw coordinates are worse than normalized ones, 0.517 versus 0.541 AUC. Trimming idle query frames helps, 0.541 versus 0.531. Cosine distance gives the largest gain, to 0.570. S-norm helps both the Euclidean and the cosine version, reaching 0.582. On the right are our learned models: a query-video matcher and a multiple-instance keyword spotter. Both can memorise 64 pairs, so the code works, but on the full data the training loss barely moves, and they stay below the training-free baselines. That is a negative result, and we report it as such. We also tried two cheap improvements this week. Cosine distance inside exemplar windows was worse on the selection fold, so we kept Euclidean. Down-weighting the unreliable hand features looked better on the calibration folds but did not improve held-out dev, so we did not adopt it either.");

// ===== Slide 11 — Final method =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation and results" });
s.addText("Final selected method and prediction workflow", { placeholder: "title" });
card(s, 0.5, 1.05, 2.0, 0.7, HEX.indigo, "fm-in");
T(s, "query + sentence\n(cached landmarks)", { x: 0.55, y: 1.05, w: 1.9, h: 0.7, fontSize: 11, bold: true, color: HEX.white, align: "center", valign: "middle" });
arrow(s, 2.54, 1.4, 2.86, 1.4);
s.addShape(pres.shapes.DIAMOND, { x: 2.9, y: 0.98, w: 1.9, h: 0.85, fill: { color: HEX.saffronTint }, line: { color: HEX.saffron, width: 1.25 }, objectName: "fm-dec" });
T(s, "query has positive\ntraining exemplars?", { x: 2.95, y: 1.08, w: 1.8, h: 0.65, fontSize: 10, bold: true, align: "center", valign: "middle" });
arrow(s, 4.84, 1.4, 5.25, 1.4, HEX.teal);
T(s, "yes", { x: 4.88, y: 1.1, w: 0.4, h: 0.25, fontSize: 10, color: HEX.teal, bold: true });
card(s, 5.3, 1.05, 4.2, 0.7, HEX.teal, "fm-ens");
T(s, "Ensemble: 0.25·ECDF(A9) + 0.75·ECDF(exemplar) ≥ threshold", { x: 5.4, y: 1.05, w: 4.0, h: 0.7, fontSize: 11, bold: true, color: HEX.white, valign: "middle" });
arrow(s, 3.85, 1.87, 3.85, 2.2, HEX.slate);
T(s, "no", { x: 3.95, y: 1.88, w: 0.4, h: 0.25, fontSize: 10, color: HEX.slate, bold: true });
card(s, 2.9, 2.22, 1.9, 0.55, HEX.slate, "fm-fb");
T(s, "A9 fallback", { x: 2.9, y: 2.22, w: 1.9, h: 0.55, fontSize: 11, bold: true, color: HEX.white, align: "center", valign: "middle" });
s.addImage({ path: path.join(FIG, "fig_weight_selection.png"), x: 0.45, y: 2.95, w: 3.9, h: 2.2, altText: "Selection-fold and dev-fold ROC-AUC for each fusion weight; weight 0.75 selected on sel" });
const bs = F.bootstrap_selected_vs_exemplar;
const kpi = [[f3(FD.accuracy), "full pair-dev accuracy (n = 5,034, fallback included)"],
  [f3(FS.roc_auc), "ROC-AUC on eligible pairs (n = " + F.dev_eligible_n.toLocaleString("en-US") + ")"],
  ["+" + f3(bs.delta_auc_point), "AUC vs exemplar alone, 95% CI [" + f3(bs.delta_auc_ci95[0]) + ", " + f3(bs.delta_auc_ci95[1]) + "]"],
  ["+" + f3(bs.delta_acc_point), "accuracy vs exemplar alone, CI [" + f3(bs.delta_acc_ci95[0]) + ", " + f3(bs.delta_acc_ci95[1]) + "]: not significant"]];
kpi.forEach(([v, l], i) => { const y = 2.95 + i * 0.5;
  T(s, v, { x: 4.6, y, w: 1.05, h: 0.45, fontSize: 18, bold: true, color: i === 3 ? HEX.slate : HEX.teal, fontFace: "Cambria", valign: "middle" });
  T(s, l, { x: 5.7, y, w: 3.8, h: 0.45, fontSize: 10.5, valign: "middle" }); });
T(s, `Submissions: val ${FA.val.output_rows} rows (${FA.val.fallback_rows} fallback, ${FA.val.unseen_query_rows} unseen-query) · test ${FA.test.output_rows} rows (${FA.test.fallback_rows} fallback, ${FA.test.unseen_query_rows} unseen-query, duplicate row kept) · CLI re-run reproduces both files exactly.`,
  { x: 4.6, y: 4.95, w: 4.9, h: 0.3, fontSize: 9, color: HEX.slate });
s.addNotes("This is the final system. For every pair we ask one question: does this query have positive training exemplars? If yes, which is 97 percent of pairs, we combine the two scores. Because they live on different scales, each is converted to a percentile using the selection fold, and we take 25 percent A9 plus 75 percent exemplar. That weight and the threshold were chosen on the selection fold only; the chart shows the selection curve in teal, and the dev curve, which we only looked at afterwards, in grey. If no exemplars exist, for example the five validation and four test queries never seen in training, we fall back to A9 alone. On all 5,034 pair-dev pairs the policy reaches 58.6 percent accuracy. Compared with exemplar spotting alone, the ranking gain is statistically reliable, AUC plus 0.013 with a confidence interval above zero, but the accuracy gain of 0.8 points is not significant. Our submission files have exactly 1,413 rows each, keep the duplicate test row, and a fresh command-line run reproduces them exactly.");

// ===== Slide 12 — Challenges =====
pres.addSection({ title: "Outlook" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Outlook" });
s.addText("Challenges and current limitations", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_domain_gap.png"), x: 0.4, y: 0.98, w: 5.5, h: 2.15, altText: "Frames of a query video (studio, isolated) and a positive sentence video (news broadcast)" });
const hq = [r3(HAND.query_lh), r3(HAND.sent_lh)], hr = [r3(HAND.query_rh), r3(HAND.sent_rh)];
s.addChart(pres.charts.BAR, [{ name: "left hand", labels: ["query videos", "sentence videos"], values: hq },
  { name: "right hand", labels: ["query videos", "sentence videos"], values: hr }],
  Object.assign(chartBase("Frames with hand detected", "share of frames"), { x: 6.05, y: 0.98, w: 3.55, h: 2.3, barDir: "col", barGrouping: "clustered",
    barGapWidthPct: 60, chartColors: [HEX.teal, HEX.saffron], valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25,
    valAxisLabelFormatCode: "0%", dataLabelFormatCode: "0%", dataLabelPosition: "outEnd" }));
const lim = [["Cross-domain gap", "studio dictionary signs vs fast news signing; different signers, framing, backgrounds"],
  ["Weak hand landmarks on queries", "wide shots → small hands; crop probe only 0.56 → 0.61 any-hand rate"],
  ["Modest absolute performance", "0.550 (qgroup) / 0.586 (pair, final) accuracy; labels likely text-derived"],
  ["Fallback and evaluation limits", "weak fallback on rare queries (0.490, n = 155); internal dev only, partly reused for design choices"]];
lim.forEach(([h, d], i) => { const x = 0.5 + (i % 2) * 4.55, y = 3.45 + Math.floor(i / 2) * 0.85;
  card(s, x, y, 4.4, 0.75, HEX.light, "lim-" + i);
  T(s, [{ text: h, options: { bold: true, fontSize: 12, color: HEX.indigo, breakLine: true } }, { text: d, options: { fontSize: 10.5, color: HEX.slate } }],
    { x: x + 0.12, y: y + 0.07, w: 4.16, h: 0.65 }); });
s.addNotes("Why are the numbers modest? First, a domain gap: query videos are studio recordings of isolated dictionary signs, while sentences are fast news broadcasts by different signers. Second, landmark quality: on query videos MediaPipe finds the left hand in only about a third of frames and the right hand in under half, compared with over 90% on sentences, because the queries are wide full-body shots. We tested an upper-body crop, which only improved the any-hand rate from 0.56 to 0.61. Third, absolute performance is modest, 55 percent for unseen queries and about 59 percent in the official-like setting, and the labels probably come from the English text, so a word may not be signed at all. Fourth, the fallback path is weak: on the 155 pair-dev pairs without exemplars A9 is at chance level, so predictions for unseen queries are the least reliable. And the official labels are hidden, so all our numbers are internal estimates.");

// ===== Slide 11 — Next steps =====
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Outlook" });
s.addText("Conclusion and contributions", { placeholder: "title" });
T(s, "Contributions (verified)", { x: 0.5, y: 1.05, w: 4.3, h: 0.35, fontSize: 15, bold: true, color: HEX.mist, fontFace: "Cambria" });
const done = ["Leakage-aware audit; annotation artifact found", "Landmarks for 9,329 / 9,329 videos", "GPU subsequence-DTW suite + ablations",
  "Exemplar spotting + calibrated fusion", "Reproducible final submissions + CLI"];
T(s, done.map((d, i) => ({ text: d, options: { bullet: { code: "2713" }, breakLine: i < done.length - 1 } })),
  { x: 0.5, y: 1.45, w: 4.3, h: 2.2, fontSize: 13, color: HEX.white, paraSpaceAfter: 6 });
T(s, "Future work", { x: 5.2, y: 1.05, w: 4.3, h: 0.35, fontSize: 15, bold: true, color: HEX.saffron, fontFace: "Cambria" });
const nxt = ["Better query hand landmarks (crops, detectors)", "Pretrained sign representations", "Stronger fallback for unseen queries",
  "Evaluate localisation once timing labels exist", "Official leaderboard evaluation"];
T(s, nxt.map((d, i) => ({ text: d, options: { bullet: { type: "number" }, breakLine: i < nxt.length - 1 } })),
  { x: 5.2, y: 1.45, w: 4.3, h: 2.2, fontSize: 13, color: HEX.white, paraSpaceAfter: 6 });
T(s, "Conclusion: WPP is not solved, but we deliver a reproducible, honestly evaluated system. Alignment with cosine distance and s-norm gives a consistent signal for unseen signs (AUC 0.582); in-domain exemplars fused with it give the best official-like result (acc 0.586).",
  { x: 0.5, y: 3.8, w: 9, h: 0.65, fontSize: 12, italic: true, color: "CADCFC" });
T(s, "Sources: WSLP 2026 task page (exploration-lab.github.io/WSLP-2026) · Exploration-Lab/WSLP dataset (Hugging Face, CC BY-NC-ND 4.0) · official baseline zeleznyt/T5_for_SLT@WSLP2026 · MediaPipe Holistic Landmarker (Google).",
  { x: 0.5, y: 4.7, w: 8.3, h: 0.45, fontSize: 9, color: HEX.mist });
s.addNotes("Our contributions: a leakage-aware audit of the data, which also uncovered an annotation artifact that we refuse to exploit; landmark features for every video; a GPU subsequence-DTW matching suite with ablations; exemplar spotting and its calibrated fusion with A9; and reproducible final submissions with a command-line tool. Future work is mainly about the bottleneck we found, query hand landmarks and the domain gap, plus a stronger fallback for unseen queries and pretrained sign representations. To conclude: we do not claim to have solved word presence prediction. We deliver a reproducible system with honest evaluation: a consistent signal for unseen signs, and the best result in the official-like setting from combining in-domain exemplars with temporal alignment. Thank you, I am happy to take questions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
