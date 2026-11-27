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
    { text: { text: "WSLP 2026 · Task 3 WPP · Weekly progress", options: { x: 0.5, y: 5.27, w: 5, h: 0.25,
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
const chartBase = (title) => ({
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
s.addText("Weekly Research and Implementation Progress Report", { placeholder: "body" });
const meta = [["Student", "[Student name]"], ["Reg. / roll no.", "[Registration number]"], ["Department", "[Department]"],
  ["Supervisor", "[Project supervisor]"], ["Institution", "[Institution]"], ["Reporting week", "[Week / dates]"]];
meta.forEach(([k, v], i) => {
  const cx = 0.6 + (i % 2) * 4.4, cy = 3.45 + Math.floor(i / 2) * 0.42;
  T(s, [{ text: k + "   ", options: { color: HEX.mist, fontSize: 12 } }, { text: v, options: { color: HEX.white, fontSize: 12, bold: true } }],
    { x: cx, y: cy, w: 4.2, h: 0.35 });
});
T(s, "WSLP 2026 Shared Task 3 (co-located with EMNLP 2026) · Dataset: Exploration-Lab/WSLP (Hugging Face)",
  { x: 0.6, y: 4.95, w: 8.8, h: 0.3, fontSize: 10, color: HEX.mist });
s.addNotes("Good morning. This week I am reporting on our work for WSLP 2026 Task 3, Word/Sign Presence Prediction for Indian Sign Language. In one sentence: given a short video of a single sign and a longer video of someone signing a full sentence, we must decide whether that sign appears in the sentence. I will cover the problem, the data, the pipeline we built, the algorithms we tested, the results with honest evaluation, the limitations we found, and the plan for next week. Everything I show is measured on our own held-out data, because the official validation and test labels are not released.");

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
const row2 = ["Temporal sequence\nT × 100", "Query–sentence\nmatching", "Presence score", "Threshold →\n1 / 0"];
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
  ["Calibrated A9 + B2 ensemble", "planned: fit weights and threshold on training folds", "dash"],
  ["Better query hand landmarks", "planned: crop / detector study (probe: 0.56 → 0.61)", "dash"]];
fut.forEach(([h, d, st], i) => { const x = 0.5 + i * 3.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 3.6, w: 2.9, h: 1.0, rectRadius: 0.08, fill: { color: HEX.white },
    line: { color: st === "dash" ? HEX.slate : HEX.mist, width: 1.25, dashType: st === "dash" ? "dash" : "solid" }, objectName: "fut-" + i });
  T(s, [{ text: h, options: { bold: true, fontSize: 12, color: HEX.indigo, breakLine: true } }, { text: d, options: { fontSize: 10.5, color: HEX.slate } }],
    { x: x + 0.12, y: 3.68, w: 2.66, h: 0.85 }); });
T(s, [{ text: "Filled = implemented and verified end to end    ", options: { color: HEX.teal, bold: true } }, { text: "Dashed outline = planned", options: { color: HEX.slate, bold: true } }],
  { x: 0.5, y: 4.75, w: 9, h: 0.3, fontSize: 10.5 });
s.addNotes("This is the pipeline as it exists in the repository. We decode each video and keep about 15 frames per second. MediaPipe Holistic gives us body and hand landmarks per frame. We normalize them into a 100-number vector per frame, so a video becomes a sequence of length T by 100. Then the matching stage compares the query sequence with the sentence sequence and produces a presence score; a threshold learned on training data turns it into 1 or 0. All filled boxes are implemented and were verified end to end, including a command-line tool that reproduces our submission file exactly. Below: learned models are implemented but currently weaker; the dashed boxes are planned work.");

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

// ===== Slide 7 — Methodology & leakage =====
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
s.addNotes("Because the official labels are hidden, we evaluate on held-out training pairs, split into fit, selection and development folds by a stable hash. We use two protocols. In qgroup, all pairs of a query go to the same fold, so the dev queries are signs the method has never seen. In pair, we split individual pairs, so videos recur but pairings are new, which is exactly how the official sets are built. Numbers under the two protocols are not directly comparable. On the right is an important honesty point. If you ignore the video completely and only count how many positive and negative labels a sentence has elsewhere in training, you get 78% accuracy. That is an artifact of how the dataset was constructed. We do not use it, and it is not our model's performance.");

// ===== Slide 8 — Results =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation and results" });
s.addText("Experimental results (held-out dev folds)", { placeholder: "title" });
const qn = [["A1 global", "A1_global"], ["A2 sliding", "A2_sliding"], ["A3 SDTW", "A3_sdtw"], ["A7 SDTW-cos", "A7_sdtw_cos"], ["A9 +s-norm", "A9_sdtw_cos_snorm"]];
const pn = [["A9p cos+s-norm", "A9p_sdtw_cos_snorm_pair"], ["B1 exemplar", "B1_exemplar_pair"], ["B2 excl. source", "B2_exemplar_pair_exclsrc"]];
const mk = (arr) => [{ name: "Accuracy", labels: arr.map((a) => a[0]), values: arr.map((a) => r3(M(a[1]).accuracy)) },
  { name: "ROC-AUC", labels: arr.map((a) => a[0]), values: arr.map((a) => r3(M(a[1]).roc_auc)) }];
s.addChart(pres.charts.BAR, mk(qn), Object.assign(chartBase(`qgroup · unseen queries · n = ${M("A9_sdtw_cos_snorm").n.toLocaleString("en-US")}`),
  { x: 0.4, y: 1.0, w: 5.4, h: 3.35, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [HEX.teal, HEX.saffron],
    valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd" }));
s.addChart(pres.charts.BAR, mk(pn), Object.assign(chartBase(`pair · official-like · n = ${M("B2_exemplar_pair_exclsrc").n.toLocaleString("en-US")}`),
  { x: 5.95, y: 1.0, w: 3.65, h: 3.35, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [HEX.teal, HEX.saffron],
    valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd" }));
T(s, "Value axes start at 0.45; chance = 0.50. Compare methods within a chart, not across the two protocols.",
  { x: 0.5, y: 4.38, w: 9, h: 0.25, fontSize: 10, color: HEX.slate });
T(s, [{ text: "Best: ", options: { bold: true } }, { text: "A9 under qgroup (acc 0.550, AUC 0.582) · B2 under pair (acc 0.570, AUC 0.598).   " },
  { text: `Preliminary: untuned A9p + B2 rank average AUC ${r3(ENS.auc_rank_average).toFixed(3)} — ranking only, no calibrated threshold.`, options: { italic: true, color: HEX.saffron } }],
  { x: 0.5, y: 4.65, w: 9, h: 0.5, fontSize: 11 });
s.addNotes("Here are the measured results. Left, the qgroup protocol on 4,239 dev pairs with unseen queries: global pooling is near chance; temporal methods are better; switching from Euclidean to cosine distance gives the largest jump; and s-norm adds a little more. A9, cosine SDTW with s-norm, is best at 55.0% accuracy and AUC 0.582. Right, the pair protocol on 5,034 dev pairs: the exemplar method, which compares the sentence with other training sentences labelled for the same query, is best, and excluding exemplars from the same source broadcast actually improved it slightly, to 57.0% accuracy and AUC 0.598. Note the axes start at 0.45, so these are modest gains above chance. Finally, an untuned average of A9 and B2 reaches AUC 0.612, but that is preliminary: no threshold has been fitted yet.");

// ===== Slide 9 — Ablations & learned =====
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation and results" });
s.addText("Ablation study and learned models", { placeholder: "title" });
const abl = [["Normalization", "A4_sdtw_raw", "A3_sdtw"], ["Idle trim", "A5_sdtw_notrim", "A3_sdtw"], ["Cosine", "A3_sdtw", "A7_sdtw_cos"],
  ["s-norm (Eucl.)", "A3_sdtw", "A8_sdtw_snorm"], ["s-norm (cos)", "A7_sdtw_cos", "A9_sdtw_cos_snorm"]];
s.addChart(pres.charts.BAR, [{ name: "without", labels: abl.map((a) => a[0]), values: abl.map((a) => r3(M(a[1]).roc_auc)) },
  { name: "with", labels: abl.map((a) => a[0]), values: abl.map((a) => r3(M(a[2]).roc_auc)) }],
  Object.assign(chartBase("Ablations · ROC-AUC · qgroup dev (n = 4,239)"), { x: 0.4, y: 1.0, w: 5.3, h: 3.4, barDir: "col", barGrouping: "clustered",
    barGapWidthPct: 60, chartColors: [HEX.mist, HEX.teal], valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd" }));
const lv = [["L1 learned matcher (qgroup)", "L1_match_q"], ["L3 MIL spotter (qgroup)", "L3_mil_q"], ["A9 baseline (qgroup)", "A9_sdtw_cos_snorm"],
  ["L2 MIL spotter (pair)", "L2_mil_pair"], ["B2 exemplar (pair)", "B2_exemplar_pair_exclsrc"]];
s.addChart(pres.charts.BAR, [{ name: "ROC-AUC", labels: lv.map((a) => a[0]), values: lv.map((a) => r3(M(a[1]).roc_auc)) }],
  Object.assign(chartBase("Learned vs training-free · ROC-AUC"), { x: 5.85, y: 1.0, w: 3.75, h: 3.4, barDir: "bar", chartColors: [HEX.slate],
    valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd", showLegend: false, catAxisOrientation: "maxMin" }));
T(s, [{ text: "Every component helps; cosine distance helps most. ", options: { bold: true } },
  { text: "Learned models pass a 64-pair overfit test (95% acc) but underfit the full data (training loss 0.693 → 0.680) and stay below the training-free methods." }],
  { x: 0.5, y: 4.48, w: 9, h: 0.65, fontSize: 11 });
s.addNotes("An ablation removes one component at a time to see whether it really helps. All of these are SDTW on the qgroup dev set. Raw coordinates are worse than normalized ones, 0.517 versus 0.541 AUC. Trimming idle query frames helps, 0.541 versus 0.531. Cosine distance gives the largest gain, to 0.570. S-norm helps both the Euclidean and the cosine version, reaching 0.582. On the right are our learned models: a query-video matcher and a multiple-instance keyword spotter. Both can memorise 64 pairs, so the code works, but on the full data the training loss barely moves, and they stay below the training-free baselines. That is a negative result, and we report it as such.");

// ===== Slide 10 — Challenges =====
pres.addSection({ title: "Outlook" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Outlook" });
s.addText("Challenges and current limitations", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_domain_gap.png"), x: 0.4, y: 0.98, w: 5.5, h: 2.15, altText: "Frames of a query video (studio, isolated) and a positive sentence video (news broadcast)" });
const hq = [r3(HAND.query_lh), r3(HAND.sent_lh)], hr = [r3(HAND.query_rh), r3(HAND.sent_rh)];
s.addChart(pres.charts.BAR, [{ name: "left hand", labels: ["query videos", "sentence videos"], values: hq },
  { name: "right hand", labels: ["query videos", "sentence videos"], values: hr }],
  Object.assign(chartBase("Frames with hand detected"), { x: 6.05, y: 0.98, w: 3.55, h: 2.3, barDir: "col", barGrouping: "clustered",
    barGapWidthPct: 60, chartColors: [HEX.teal, HEX.saffron], valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25,
    valAxisLabelFormatCode: "0%", dataLabelFormatCode: "0%", dataLabelPosition: "outEnd" }));
const lim = [["Cross-domain gap", "studio dictionary signs vs fast news signing; different signers, framing, backgrounds"],
  ["Weak hand landmarks on queries", "wide shots → small hands; crop probe only 0.56 → 0.61 any-hand rate"],
  ["Modest absolute performance", "best accuracy 0.550 (qgroup) / 0.570 (pair); labels likely text-derived"],
  ["No labelled val/test", "all metrics come from internal dev folds of the training set"]];
lim.forEach(([h, d], i) => { const x = 0.5 + (i % 2) * 4.55, y = 3.45 + Math.floor(i / 2) * 0.85;
  card(s, x, y, 4.4, 0.75, HEX.light, "lim-" + i);
  T(s, [{ text: h, options: { bold: true, fontSize: 12, color: HEX.indigo, breakLine: true } }, { text: d, options: { fontSize: 10.5, color: HEX.slate } }],
    { x: x + 0.12, y: y + 0.07, w: 4.16, h: 0.65 }); });
s.addNotes("Why are the numbers modest? First, a domain gap: query videos are studio recordings of isolated dictionary signs, while sentences are fast news broadcasts by different signers. Second, landmark quality: on query videos MediaPipe finds the left hand in only about a third of frames and the right hand in under half, compared with over 90% on sentences, because the queries are wide full-body shots. We tested an upper-body crop, which only improved the any-hand rate from 0.56 to 0.61. Third, absolute performance is weak, around 55 to 57% accuracy, and the labels probably come from the English text, so a word may not be signed at all. And finally, the official labels are hidden, so all our numbers are internal estimates.");

// ===== Slide 11 — Next steps =====
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Outlook" });
s.addText("Next steps and conclusion", { placeholder: "title" });
T(s, "Completed and verified", { x: 0.5, y: 1.05, w: 4.3, h: 0.35, fontSize: 15, bold: true, color: HEX.mist, fontFace: "Cambria" });
const done = ["Dataset, split and leakage audit", "Landmarks for 9,329 / 9,329 videos", "Training-free matching suite + ablations",
  "Learned matcher and MIL models (negative result)", "Inference CLI; provisional official-format CSVs"];
T(s, done.map((d, i) => ({ text: d, options: { bullet: { code: "2713" }, breakLine: i < done.length - 1 } })),
  { x: 0.5, y: 1.45, w: 4.3, h: 2.2, fontSize: 13, color: HEX.white, paraSpaceAfter: 6 });
T(s, "Planned next", { x: 5.2, y: 1.05, w: 4.3, h: 0.35, fontSize: 15, bold: true, color: HEX.saffron, fontFace: "Cambria" });
const nxt = ["Calibrate and evaluate the A9 + B2 ensemble", "Improve query hand landmarks and features", "Refine temporal matching (weighting, windows)",
  "Final official-format predictions", "Final technical report"];
T(s, nxt.map((d, i) => ({ text: d, options: { bullet: { type: "number" }, breakLine: i < nxt.length - 1 } })),
  { x: 5.2, y: 1.45, w: 4.3, h: 2.2, fontSize: 13, color: HEX.white, paraSpaceAfter: 6 });
T(s, "Conclusion: a reproducible, leakage-aware WPP pipeline is in place; temporal alignment with cosine distance and score normalization gives a consistent but modest signal, and in-domain exemplars help most under the official-like protocol.",
  { x: 0.5, y: 3.8, w: 9, h: 0.65, fontSize: 12, italic: true, color: "CADCFC" });
T(s, "Sources: WSLP 2026 task page (exploration-lab.github.io/WSLP-2026) · Exploration-Lab/WSLP dataset (Hugging Face, CC BY-NC-ND 4.0) · official baseline zeleznyt/T5_for_SLT@WSLP2026 · MediaPipe Holistic Landmarker (Google).",
  { x: 0.5, y: 4.7, w: 8.3, h: 0.45, fontSize: 9, color: HEX.mist });
s.addNotes("To summarise what is done: the data audit, landmark extraction for every video, the matching suite with ablations, two learned models that we report as a negative result, and an inference tool that writes the official submission format. Next week, the most direct improvement is to properly calibrate the combination of A9 and B2 on training folds, since their scores are almost uncorrelated and the untuned combination already ranks better. Then we will work on query hand landmarks and feature weighting, generate the final predictions, and write the report. The conclusion: we have a reproducible and honest pipeline; the signal is real but modest, and the main bottleneck is the domain gap between query and sentence videos. Thank you, I am happy to take questions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
