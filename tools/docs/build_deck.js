// Builds reports/WSLP_Weekly_Progress_Presentation.pptx (second edition, 14 slides, contrastive spotter).
// Numbers are read from saved result files: reports/experiments/*/metrics.json, reports/contrastive/*.json,
// reports/cv/cv_summary.json, reports/improve/*.json. Figures: scripts/make_report_figures.py, scripts/make_p1_figures.py.
// The first-edition deck and builder are archived in reports/archive/pre_docs_upgrade_2026-11-19/.
// Run: node tools/docs/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "reports", "figures", "presentation");
const OUT = path.join(ROOT, "reports", "WSLP_Weekly_Progress_Presentation.pptx");
const J = (...p) => JSON.parse(fs.readFileSync(path.join(ROOT, ...p)));
const M = (n) => J("reports", "experiments", n, "metrics.json").dev;
const EV = (n) => J("reports", "contrastive", n + "_eval.json").by_score;
const CV = J("reports", "cv", "cv_summary.json");
const F4 = J("reports", "contrastive", "fusion_CANDIDATE_P1_4seed.json");
const F2 = J("reports", "contrastive", "fusion_e40ens2_old_p1hand_lex.json");
const FIN = J("reports", "experiments", "F1_final_system", "metrics.json");
const HAND_ACT = J("reports", "contrastive", "query_hand_detection_active_frames.json");
const f3 = (x) => (Math.round(x * 1000) / 1000).toFixed(3);
const pc = (x) => (Math.round(x * 1000) / 10).toFixed(1) + "%";
const ALLD = path.join(ROOT, "reports", "alldata", "fusion_CANDIDATE_P1_ALLDATA_4seed.json");
const HAS_ALL = fs.existsSync(ALLD);

const HEX = { ink: "1B2333", indigo: "1E2A44", teal: "00897B", saffron: "C7782A", slate: "5B6B82",
  mist: "A9B7C6", light: "F1F4F7", grid: "E3E8EE", red: "B23A48", white: "FFFFFF", green: "3D6A4A",
  tealTint: "E3F2F0", saffronTint: "F8EEE2", redTint: "F7E6E8" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "Word/Sign Presence Prediction in Indian Sign Language — WSLP 2026";
pres.subject = "From training-free matching to a contrastive Siamese pose spotter";

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: HEX.indigo },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.3, fontFace: "Cambria",
      fontSize: 30, bold: true, color: HEX.white, valign: "top", margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.7, w: 8.8, h: 0.45, fontFace: "Calibri",
      fontSize: 17, color: "CADCFC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.white }, margin: [0.4, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.62, fontFace: "Cambria",
      fontSize: 25, bold: true, color: HEX.indigo, valign: "middle", margin: 0, align: "left" }, text: "" } },
    { text: { text: "WSLP 2026 · Task 3 WPP · internal results on held-out training folds, not official scores", options: { x: 0.5, y: 5.27, w: 7, h: 0.25,
      fontFace: "Calibri", fontSize: 9, color: HEX.slate, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.27, w: 0.5, h: 0.25, fontFace: "Calibri", fontSize: 9, color: HEX.slate, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK", background: { color: HEX.indigo },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.62, fontFace: "Cambria",
      fontSize: 25, bold: true, color: HEX.white, valign: "middle", margin: 0, align: "left" }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.27, w: 0.5, h: 0.25, fontFace: "Calibri", fontSize: 9, color: "CADCFC", align: "right" },
});

const T = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: "Calibri", color: HEX.ink,
  margin: 0, valign: "top" }, o));
function tiles(slide, x, y, n, w, gap, colorFn, name) {
  for (let i = 0; i < n; i++) slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + i * (w + gap), y, w, h: w * 0.78,
    rectRadius: 0.05, fill: { color: colorFn(i) }, line: { color: colorFn(i), width: 0.5 }, objectName: `${name}-${i}` });
}
function card(slide, x, y, w, h, fill, name, line) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: line || { color: fill, width: 0.5 }, objectName: name });
}
function seg(slide, x1, y1, x2, y2, line) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1, line });
}
function arrow(slide, x1, y1, x2, y2, color) { seg(slide, x1, y1, x2, y2, { color: color || HEX.slate, width: 1.5, endArrowType: "triangle" }); }
function bullets(slide, items, o) {
  T(slide, items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } })),
    Object.assign({ fontSize: 12, paraSpaceAfter: 5 }, o));
}
function kpi(slide, x, y, w, value, label, color) {
  card(slide, x, y, w, 0.95, HEX.light, "kpi-" + label.slice(0, 8));
  T(slide, value, { x: x + 0.12, y: y + 0.07, w: w - 0.24, h: 0.45, fontSize: 21, bold: true, color: color || HEX.teal, fontFace: "Cambria" });
  T(slide, label, { x: x + 0.12, y: y + 0.52, w: w - 0.24, h: 0.4, fontSize: 9.5, color: HEX.slate });
}

const e30 = EV("P1a_pair_s0"), e40 = EV("P1b_pair_s0_e40"), eSrc = EV("P1b_source_s0_e40"), eQ = EV("P1a_qgroup_s0");
const noNCE = M("P1a_pair_noNCE_full_s0");
const cvp = CV.pooled.candidate, cvf = CV.pooled.final;
const cvAcc = CV.per_fold.accuracy;

// ===== 1 Title =====
let s = pres.addSlide({ masterName: "TITLE_DARK" });
tiles(s, 0.6, 0.55, 16, 0.34, 0.08, (i) => (i >= 6 && i <= 9 ? HEX.saffron : "34425F"), "motif");
T(s, "query sign found inside a continuous sentence", { x: 0.6, y: 0.9, w: 6, h: 0.3, fontSize: 10, color: HEX.mist, italic: true });
s.addText("Word/Sign Presence Prediction in Indian Sign Language — WSLP 2026", { placeholder: "title" });
s.addText("From training-free matching to a contrastive Siamese pose spotter", { placeholder: "body" });
[["Student", "[Student name]"], ["Reg. / roll no.", "[Registration number]"], ["Department", "[Department]"],
  ["Supervisor", "[Project supervisor]"], ["Institution", "[Institution]"], ["Date", "[Presentation date]"]].forEach(([k, v], i) => {
  T(s, [{ text: k + "   ", options: { color: HEX.mist, fontSize: 12 } }, { text: v, options: { color: HEX.white, fontSize: 12, bold: true } }],
    { x: 0.6 + (i % 2) * 4.4, y: 3.45 + Math.floor(i / 2) * 0.42, w: 4.2, h: 0.35 });
});
T(s, "WSLP 2026 Shared Task 3 · Dataset: Exploration-Lab/WSLP (Hugging Face) · all results internal, not official",
  { x: 0.6, y: 4.95, w: 8.8, h: 0.3, fontSize: 10, color: HEX.mist });
s.addNotes("This is WSLP 2026 Task 3, Word/Sign Presence Prediction for Indian Sign Language. Given a short video of one sign and a longer video of a signed sentence, we decide whether the sign appears in the sentence. I will show how the project went from training-free matching to a contrastive pose-spotting model, why that change worked, and how we evaluated it honestly. Every number is measured on held-out folds of the labelled training data, because the official validation and test labels are hidden.");

// ===== 2 Problem and motivation =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Problem and motivation", { placeholder: "title" });
T(s, "Why it matters", { x: 0.5, y: 1.05, w: 4.3, h: 0.3, fontSize: 14, bold: true, color: HEX.teal });
bullets(s, ["Search sign-language video by example: “find every news clip that uses this sign”",
  "Supports archives and accessibility without a full sign-to-text translator",
  "ISL is a complete language with its own grammar; labelled data are scarce"], { x: 0.5, y: 1.4, w: 4.3, h: 1.6 });
T(s, "Why it is hard", { x: 0.5, y: 3.0, w: 4.3, h: 0.3, fontSize: 14, bold: true, color: HEX.saffron });
bullets(s, ["The sign can be anywhere in the sentence, at any speed", "Coarticulation: signs blend into their neighbours",
  "Different signers, dominant hands and settings (studio dictionary vs news)"], { x: 0.5, y: 3.35, w: 4.3, h: 1.6 });
T(s, "Query: one isolated sign (studio)", { x: 5.2, y: 1.1, w: 4.3, h: 0.3, fontSize: 12, bold: true, color: HEX.teal });
tiles(s, 5.2, 1.45, 4, 0.42, 0.08, () => HEX.teal, "q");
T(s, "Sentence: continuous signing (news broadcast)", { x: 5.2, y: 2.2, w: 4.3, h: 0.3, fontSize: 12, bold: true, color: HEX.slate });
tiles(s, 5.2, 2.55, 9, 0.38, 0.07, (i) => (i >= 4 && i <= 6 ? HEX.saffron : HEX.mist), "sn");
T(s, "where? how fast? blended?", { x: 6.5, y: 2.95, w: 2.6, h: 0.3, fontSize: 11, italic: true, color: HEX.saffron, align: "center" });
arrow(s, 7.3, 3.35, 7.3, 3.75);
card(s, 6.05, 3.8, 2.5, 0.75, HEX.indigo, "out");
T(s, [{ text: "is_present", options: { fontSize: 12, color: HEX.mist, breakLine: true } }, { text: "1 = present · 0 = absent", options: { fontSize: 14, bold: true, color: HEX.white } }],
  { x: 6.1, y: 3.88, w: 2.4, h: 0.6, align: "center" });
s.addNotes("Why does this matter? Being able to search sign-language video by example, for instance finding every news clip that uses a particular sign, would help archives and accessibility without needing a full translation system. Why is it hard? The sign can be anywhere in the sentence and at any speed. In continuous signing, signs blend into their neighbours, which is called coarticulation. And the query is a studio dictionary recording while the sentence is a news broadcast by a different person, possibly with the other dominant hand.");

// ===== 3 WPP formulation =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Task formulation: Word/Sign Presence Prediction", { placeholder: "title" });
card(s, 0.5, 1.1, 4.4, 1.6, HEX.tealTint, "form");
T(s, [{ text: "Input  ", options: { bold: true, color: HEX.teal } }, { text: "query Q = (q₁ … q_Tq), sentence S = (s₁ … s_Ts); each frame 100 numbers", options: { breakLine: true } },
  { text: "Score  ", options: { bold: true, color: HEX.teal } }, { text: "g(Q, S) ∈ ℝ", options: { breakLine: true } },
  { text: "Decision  ", options: { bold: true, color: HEX.teal } }, { text: "ŷ = 1 if g(Q, S) ≥ τ, else 0", options: { breakLine: true } },
  { text: "Threshold  ", options: { bold: true, color: HEX.teal } }, { text: "τ chosen on labelled training folds only" }],
  { x: 0.65, y: 1.2, w: 4.1, h: 1.45, fontSize: 12.5, paraSpaceAfter: 4 });
T(s, "Example: query “national” + news sentence “… compete in any national or other domestic events” → 1; same query + a weather report → 0.",
  { x: 0.5, y: 2.9, w: 4.4, h: 0.8, fontSize: 11.5, italic: true, color: HEX.slate });
const cmp = [["Isolated sign recognition", "one clip → one word label", HEX.light, HEX.ink],
  ["Sign language translation", "sentence video → English text", HEX.light, HEX.ink],
  ["Official baseline (not reproduced)", "translate + recognise + substring check; needs text labels, no weights released", HEX.light, HEX.ink],
  ["Presence prediction (ours)", "(query, sentence) → 1 / 0: a search over time, compared directly on the videos", HEX.tealTint, HEX.teal]];
cmp.forEach(([h, d, f, hc], i) => { const y = 1.1 + i * 0.98;
  card(s, 5.2, y, 4.3, 0.86, f, "cmp-" + i);
  T(s, [{ text: h, options: { bold: true, fontSize: 12.5, color: hc, breakLine: true } }, { text: d, options: { fontSize: 11, color: HEX.ink } }],
    { x: 5.35, y: y + 0.08, w: 4.0, h: 0.72 }); });
s.addNotes("Formally, every system in this project computes a score g of Q and S and predicts present if the score passes a threshold. The threshold is always chosen on labelled training folds, never on validation or test. WPP differs from isolated recognition, which labels one clip, and from translation, which produces text. The official baseline solves it indirectly by translating and checking for the word as a substring; it needs text labels the WPP data does not have and no weights were released, so we did not reproduce it. We compare the two videos directly.");

// ===== 4 Dataset and challenges =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Dataset and challenges", { placeholder: "title" });
[["25,392", "unique training pairs", "25,432 rows, balanced; 40 exact duplicates removed"],
  ["1,410 / 7,857", "query / sentence videos", "each query reused in ~18 pairs: pairs are dependent"],
  ["1,413 + 1,413", "validation + test pairs", "labels hidden by the organisers"],
  ["9,329 / 9,329", "unique videos extracted", "MediaPipe landmarks, 0 failures"]].forEach(([n, l, d], i) => {
  const x = 0.5 + (i % 2) * 2.75, y = 1.08 + Math.floor(i / 2) * 1.55;
  card(s, x, y, 2.6, 1.42, HEX.light, "stat-" + i);
  T(s, n, { x: x + 0.15, y: y + 0.1, w: 2.35, h: 0.48, fontSize: 21, bold: true, color: HEX.indigo, fontFace: "Cambria" });
  T(s, l, { x: x + 0.15, y: y + 0.58, w: 2.35, h: 0.28, fontSize: 11.5, bold: true, color: HEX.teal });
  T(s, d, { x: x + 0.15, y: y + 0.86, w: 2.35, h: 0.52, fontSize: 10, color: HEX.slate }); });
card(s, 6.1, 1.08, 3.4, 1.42, HEX.tealTint, "reuse");
T(s, [{ text: "Video reuse", options: { bold: true, color: HEX.teal, breakLine: true } },
  { text: "99.6% of validation queries and 96.4% of validation sentences occur in training, but no pairing does → our main “pair” protocol mirrors this." }],
  { x: 6.25, y: 1.15, w: 3.1, h: 1.3, fontSize: 10.5 });
card(s, 6.1, 2.63, 3.4, 1.42, HEX.redTint, "artifact");
T(s, [{ text: "Annotation shortcut — never used", options: { bold: true, color: HEX.red, breakLine: true } },
  { text: "Counting a sentence's other labels, with no video, gives 0.780 accuracy. It reflects dataset construction, not sign recognition." }],
  { x: 6.25, y: 2.7, w: 3.1, h: 1.3, fontSize: 10.5 });
T(s, "Other challenges: labels probably derived from English text · studio-vs-news domain gap · missing hands in some query frames",
  { x: 0.5, y: 4.3, w: 9, h: 0.5, fontSize: 11, color: HEX.ink });
s.addNotes("The training CSV has 25,432 balanced rows; removing 40 exact duplicates leaves 25,392 unique pairs. They are built from only 1,410 query and 7,857 sentence videos, so each video appears in many pairs and the pairs are not independent. Validation and test have 1,413 pairs each with hidden labels. Almost every validation video also appears in training, but none of the pairings, which is why our main evaluation protocol splits by pair. Important honesty point: if you ignore the video and only count a sentence's other labels you reach 78% accuracy. That is an artefact of how the annotations were built; we document it and never use it. Labels also seem to come from English text, so a word can be present without a clearly visible sign.");

// ===== 5 Preprocessing =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Preprocessing and landmark representation", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_landmarks.png"), x: 0.45, y: 1.0, w: 3.2, h: 3.92, altText: "MediaPipe landmarks on a real sentence frame" });
[["1", "Sample ~15 fps", "query 25 fps and sentence 30 fps become comparable"], ["2", "MediaPipe Holistic", "33 pose + 21 + 21 hand landmarks per frame"],
  ["3", "Trim idle query frames", "keep frames with a raised hand (median 57 → 34)"], ["4", "Interpolate gaps", "flags record which values are real"],
  ["5", "Shoulder-centred body", "origin = shoulder midpoint, unit = shoulder width"], ["6", "Wrist-relative hands", "hand shape independent of position"]].forEach(([n, h, d], i) => {
  const y = 1.0 + i * 0.48;
  s.addShape(pres.shapes.OVAL, { x: 3.85, y: y + 0.04, w: 0.3, h: 0.3, fill: { color: HEX.teal }, line: { color: HEX.teal }, objectName: "st-" + n });
  T(s, n, { x: 3.85, y: y + 0.04, w: 0.3, h: 0.3, fontSize: 10.5, bold: true, color: HEX.white, align: "center", valign: "middle" });
  T(s, [{ text: h + "  ", options: { bold: true, fontSize: 11.5 } }, { text: d, options: { fontSize: 10, color: HEX.slate } }], { x: 4.27, y: y + 0.02, w: 5.25, h: 0.4, valign: "middle" }); });
let sx = 3.85; const unit = 5.0 / 100;
[["body 14", 14, HEX.indigo], ["left-hand shape 42", 42, HEX.teal], ["right-hand shape 42", 42, HEX.saffron], ["", 2, HEX.slate]].forEach(([l, n, col], i) => {
  s.addShape(pres.shapes.RECTANGLE, { x: sx, y: 3.97, w: n * unit - 0.02, h: 0.34, fill: { color: col }, line: { color: col }, objectName: "seg-" + i });
  if (l) T(s, l, { x: sx, y: 3.97, w: n * unit, h: 0.34, fontSize: 9.5, bold: true, color: HEX.white, align: "center", valign: "middle" }); sx += n * unit; });
T(s, "one frame = 100 numbers (last 2 = hand-visible flags); same features for old and new system", { x: 3.85, y: 4.36, w: 5.65, h: 0.25, fontSize: 9.5, color: HEX.slate });
T(s, [{ text: "Corrected: ", options: { bold: true, color: HEX.teal } }, { text: `during signing at least one query hand is detected in ${pc(HAND_ACT.any_act)} of frames (earlier 32% / 46% counted rest frames)` }],
  { x: 3.85, y: 4.68, w: 5.65, h: 0.45, fontSize: 10.5 });
s.addNotes("Every video becomes MediaPipe Holistic landmarks at about 15 frames per second. We trim the idle frames of the query, interpolate short gaps, put the body in a shoulder-centred coordinate frame scaled by shoulder width, and describe each hand's shape relative to its wrist. That gives 100 numbers per frame: 14 body, 42 per hand, and two flags saying whether each hand was really detected. The old and the new system use exactly the same features. One correction to our earlier report: we said query hands are found in only 32 and 46 percent of frames, but that included the resting frames; during the actual signing at least one hand is detected in 81 percent of frames.");

// ===== 6 Initial approach and limitations =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Initial approach: training-free matching (historical)", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_sdtw.png"), x: 0.45, y: 1.0, w: 4.6, h: 1.88, altText: "Subsequence DTW cost matrix and best path" });
bullets(s, ["A9: subsequence DTW (free start/end, slope limits) + cosine distance + score normalisation",
  "Exemplar spotting: compare the news sentence with other news sentences labelled for the query",
  "Percentile (ECDF) fusion 0.25 / 0.75, chosen on the selection fold; A9 fallback"], { x: 0.5, y: 3.0, w: 4.6, h: 1.6, fontSize: 11.5 });
kpi(s, 5.35, 1.05, 2.0, f3(FIN.dev.accuracy), "fold-0 pair-dev accuracy (previous FINAL)", HEX.slate);
kpi(s, 7.5, 1.05, 2.0, f3(cvf.accuracy), "5-fold out-of-fold accuracy (same recipe)", HEX.slate);
card(s, 5.35, 2.2, 4.15, 2.15, HEX.redTint, "lim");
T(s, [{ text: "Limits", options: { bold: true, color: HEX.red, breakLine: true } },
  { text: "Hand-designed frame comparison cannot learn what matters", options: { bullet: true, breakLine: true } },
  { text: "Studio-vs-news gap: A9 alone 0.544 under pair", options: { bullet: true, breakLine: true } },
  { text: "Exemplars need labelled sentences; slow", options: { bullet: true, breakLine: true } },
  { text: `First neural models (BCE loss only): stuck at loss 0.693 = ln 2, i.e. chance`, options: { bullet: true, breakLine: true } },
  { text: "Our conclusion then: “input too weak” — later shown wrong", options: { bullet: true, bold: true } }],
  { x: 5.5, y: 2.28, w: 3.9, h: 2.25, fontSize: 11 });
s.addNotes("Our first system was training-free. A9 aligns the query with the best part of the sentence using subsequence dynamic time warping with cosine distance and score normalisation. Exemplar spotting compares the news sentence with other news sentences that training labels say contain the query. A percentile fusion, chosen on the selection fold, combined both. It reached 58.6 percent on our main dev fold and 59.1 percent across all data in five-fold validation. Its limits: hand-designed comparisons cannot learn what matters, the domain gap is large, and exemplars are slow. Our first neural models, trained only with a yes/no loss, stayed exactly at chance, and we concluded that the input was too weak. That conclusion was wrong, as the next slide shows.");

// ===== 7 Research insight =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Research insight: the training objective was missing", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_p1_nce_ablation.png"), x: 0.4, y: 1.0, w: 5.6, h: 2.8, altText: "sel ROC-AUC per epoch with and without MIL-NCE" });
T(s, [{ text: "Same model, data and seed, 30 epochs:", options: { bold: true, breakLine: true } },
  { text: `BCE only: dev AUC ${f3(noNCE.roc_auc)}, loss stays at ln 2`, options: { bullet: true, breakLine: true } },
  { text: `BCE + MIL-NCE: dev AUC ${f3(e30.head.dev.roc_auc)} (head), ${f3(e30.sigma_handmax.dev.roc_auc)} (embedding score)`, options: { bullet: true } }],
  { x: 0.5, y: 3.9, w: 5.5, h: 1.2, fontSize: 11.5 });
card(s, 6.2, 1.0, 3.3, 1.5, HEX.tealTint, "why");
T(s, [{ text: "Why BCE alone fails", options: { bold: true, color: HEX.teal, breakLine: true } },
  { text: "With random embeddings every pair looks equally similar; a yes/no loss never says what to compare. A contrastive loss says “this sentence matches this query, not those”." }],
  { x: 6.35, y: 1.08, w: 3.0, h: 1.38, fontSize: 10.5 });
card(s, 6.2, 2.65, 3.3, 1.55, HEX.light, "src");
T(s, [{ text: "Where the idea came from", options: { bold: true, color: HEX.indigo, breakLine: true } },
  { text: "Apurbo, Ali & Hasan, WSLP 2026 (Task 3 system paper): without MIL-NCE their model is at chance. MIL-NCE: Miech et al., CVPR 2020.", options: { breakLine: true } },
  { text: "No code released: our implementation is our own.", options: { bold: true } }],
  { x: 6.35, y: 2.73, w: 3.0, h: 1.42, fontSize: 10.5 });
s.addNotes("While reviewing the WSLP 2026 proceedings we found a Task 3 system paper reporting exactly our failure: without a contrastive MIL-NCE loss their model is at chance. We tested it on our own implementation. Same architecture, same data, same seed. With only the yes-no loss, the selection AUC stays around 0.5 for all 30 epochs and the loss never leaves ln 2. Adding MIL-NCE, the model starts improving after about eight epochs and reaches a dev AUC of 0.72 from the head, and 0.76 from the embedding score. The reason: with random embeddings every pair looks equally similar, so a yes-no loss gives no consistent direction about what to compare. The contrastive loss directly teaches which clips show the same sign. No code was released with the paper, so our implementation is our own.");

// ===== 8 Architecture =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Current architecture: contrastive Siamese pose spotter", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_p1_architecture.png"), x: 0.45, y: 0.98, w: 9.1, h: 4.19, altText: "Shared encoder, embeddings, decision score, BCE head and MIL-NCE" });
s.addNotes("One shared encoder processes both videos: a per-frame stem, a short temporal convolution, learned position and domain embeddings so the encoder knows whether it reads a studio query or a news sentence, and a four-layer Transformer. Every frame becomes a 256-number vector of length one, and the query is also summarised by an attention-pooled vector v_q. The decision score is sigma, the similarity between v_q and the best-matching sentence frame; taking the maximum over frames is the multiple-instance idea, because we don't know where the sign is. During training, a classifier head reads the frame-to-frame cosine similarity map with multi-scale MIL pooling and is trained with BCE, while MIL-NCE trains the embeddings. About four million parameters.");

// ===== 9 Training objective =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Training objective: BCE + MIL-NCE", { placeholder: "title" });
const gx0 = 0.6, gy0 = 1.35, cs = 0.42;
T(s, "positive pairs in a batch: sentences (rows) × queries (columns)", { x: 0.5, y: 1.0, w: 4.3, h: 0.3, fontSize: 10.5, color: HEX.slate });
for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
  const masked = (i === 1 && j === 4) || (i === 4 && j === 1) || (i === 3 && j === 5);
  const col = i === j ? HEX.teal : masked ? HEX.white : HEX.grid;
  s.addShape(pres.shapes.RECTANGLE, { x: gx0 + j * cs, y: gy0 + i * cs, w: cs - 0.04, h: cs - 0.04, fill: { color: col },
    line: { color: masked ? HEX.slate : col, width: 0.75, dashType: masked ? "dash" : "solid" }, objectName: `g-${i}-${j}` });
}
T(s, [{ text: "■ ", options: { color: HEX.teal } }, { text: "true pair (target)   ", options: {} }, { text: "■ ", options: { color: HEX.mist } },
  { text: "negatives   ", options: {} }, { text: "□ ", options: { color: HEX.slate } }, { text: "masked: also positive per training labels" }],
  { x: 0.5, y: 3.95, w: 4.4, h: 0.3, fontSize: 9.5 });
card(s, 3.35, 1.35, 1.55, 1.25, HEX.light, "ex");
T(s, "σᵢⱼ = max over t of ⟨z_s,i[t], v_q,j⟩: the best moment of sentence i for query j", { x: 3.42, y: 1.42, w: 1.42, h: 1.15, fontSize: 9.5, color: HEX.ink });
card(s, 5.1, 1.0, 4.4, 1.55, HEX.tealTint, "eq");
T(s, [{ text: "Loss", options: { bold: true, color: HEX.teal, breakLine: true } },
  { text: "L_NCE = ½ [ CE over rows + CE over columns ] of σ / τ,  τ = 0.07", options: { breakLine: true } },
  { text: "L_BCE on the head, label smoothing 0.1", options: { breakLine: true } },
  { text: "L = L_BCE + 0.3 · L_NCE", options: { bold: true, breakLine: true } },
  { text: "Mask built from training-fold labels only", options: { italic: true } }],
  { x: 5.25, y: 1.08, w: 4.1, h: 1.42, fontSize: 11.5, paraSpaceAfter: 3 });
card(s, 5.1, 2.7, 4.4, 1.6, HEX.light, "tr");
T(s, [{ text: "Training recipe", options: { bold: true, color: HEX.indigo, breakLine: true } },
  { text: "batch 32 · AdamW 3e-4 · warm-up + cosine · EMA 0.999 · 40 epochs", options: { breakLine: true } },
  { text: "augment: speed ×0.8–1.25 · mirror both clips · noise · drop one query hand (10%)", options: { breakLine: true } },
  { text: "flat for ~8 epochs, then rises: no short early stopping", options: { breakLine: true } },
  { text: "≈36 min per model on an RTX 4060 laptop GPU" }],
  { x: 5.25, y: 2.78, w: 4.1, h: 1.45, fontSize: 10.5, paraSpaceAfter: 2 });
T(s, "Each sentence must pick its own query among the batch, and each query its own sentence.", { x: 0.5, y: 4.35, w: 4.4, h: 0.6, fontSize: 11, italic: true });
s.addNotes("This is the objective. In each batch of 32 pairs we take the positive pairs and compute, for every sentence and every query, sigma: the similarity of the query vector to the sentence's best moment. That gives this table, with the true pairs on the diagonal. MIL-NCE treats each row as a classification: which of these queries is mine? And each column the same way. The temperature of 0.07 makes the softmax sharp. Cells where the training labels say a sentence also contains another query in the batch are masked, so we never push genuine matches apart. The classifier head is trained with BCE with label smoothing, and the total loss is BCE plus 0.3 times MIL-NCE. We train for 40 epochs with AdamW, a cosine schedule, an exponential moving average of the weights, and augmentations for speed, handedness, noise and a missing hand.");

// ===== 10 Experiments and ablations =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Experiments and ablations (fold 0, selected on sel)", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_p1_progression.png"), x: 0.4, y: 1.0, w: 5.5, h: 2.83, altText: "Dev accuracy per development step" });
T(s, "Adopted: embedding score σ · mirror + handedness views · 40 epochs · 4 seeds · learned-space exemplars (fusion 0.75 / 0.25)",
  { x: 0.5, y: 3.95, w: 5.4, h: 0.6, fontSize: 11, color: HEX.teal, bold: true });
T(s, "Old training-free system: fusion weight 0 in all five folds.", { x: 0.5, y: 4.55, w: 5.4, h: 0.35, fontSize: 10.5, color: HEX.slate });
card(s, 6.1, 1.0, 3.4, 3.35, HEX.light, "rej");
T(s, [{ text: "Rejected (with reason)", options: { bold: true, color: HEX.red, breakLine: true } },
  { text: "Larger network 12.1M: under-fits (0.628)", options: { bullet: true, breakLine: true } },
  { text: "s-norm of network score: worse in 10/10 models", options: { bullet: true, breakLine: true } },
  { text: "Speed test-time augmentation: ±0.001 AUC", options: { bullet: true, breakLine: true } },
  { text: "Averaging all four mirror views: worse", options: { bullet: true, breakLine: true } },
  { text: "Stacking MLP: +1.6 apparent, mostly memorised video label priors; +0.4–0.7 on video-disjoint data", options: { bullet: true, breakLine: true } },
  { text: "Earlier: zoom/shear/crop augmentation, crop re-extraction, hand down-weighting", options: { bullet: true } }],
  { x: 6.25, y: 1.08, w: 3.1, h: 3.2, fontSize: 10.5, paraSpaceAfter: 4 });
s.addNotes("Each step was chosen on the selection fold; the dev numbers on this chart were read afterwards. Reading the embedding similarity instead of the classifier head, the mirror and handedness views, 40 instead of 30 epochs, a second model and learned exemplars, and finally four models took us from 63.8 to 71.9 percent on the main dev fold. The old training-free system gets weight zero in the fusion in all five folds. We also rejected ideas: a three-times larger network under-fits in the same schedule; score normalisation and speed augmentation do not help; and a stacking network looked 1.6 points better, but diagnostics showed it was memorising which recurring videos are usually labelled present, which is a shortcut, so we rejected it.");

// ===== 11 Evaluation methodology =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Evaluation methodology: leakage-aware validation", { placeholder: "title" });
[["pair", "split by (sentence, query)", "videos recur, pairings new: mirrors official val/test", HEX.saffron, HEX.saffronTint],
  ["source", "split by news broadcast", "dev sentences from broadcasts never seen in training", HEX.teal, HEX.tealTint],
  ["qgroup", "split by query", "every dev sign unseen in training", HEX.indigo, HEX.light]].forEach(([h, sub, d, col, tint], i) => {
  const y = 1.05 + i * 0.95;
  card(s, 0.5, y, 4.5, 0.85, tint, "prot-" + i);
  T(s, [{ text: h + "  ", options: { bold: true, fontSize: 14, color: col, fontFace: "Cambria" } }, { text: sub, options: { fontSize: 10.5, color: HEX.slate, breakLine: true } },
    { text: d, options: { fontSize: 10.5 } }], { x: 0.65, y: y + 0.08, w: 4.2, h: 0.72 }); });
T(s, "fit 70% trains · sel 10% chooses everything · dev 20% reported · stable hashes, never row order", { x: 0.5, y: 3.95, w: 4.5, h: 0.5, fontSize: 10.5, color: HEX.slate });
T(s, "5-fold out-of-fold rotation (pair_cv0–4)", { x: 5.3, y: 1.05, w: 4.2, h: 0.3, fontSize: 13, bold: true, color: HEX.indigo });
for (let k = 0; k < 5; k++) {
  const y = 1.45 + k * 0.42;
  T(s, "fold " + k, { x: 5.3, y, w: 0.6, h: 0.32, fontSize: 9.5, color: HEX.slate, valign: "middle" });
  for (let b = 0; b < 10; b++) {
    const u = b / 10; const v = ((u - 0.2 * k) % 1 + 1) % 1;
    const col = v < 0.2 ? HEX.saffron : v < 0.3 ? HEX.indigo : HEX.mist;
    s.addShape(pres.shapes.RECTANGLE, { x: 5.95 + b * 0.35, y: y + 0.02, w: 0.32, h: 0.28, fill: { color: col }, line: { color: col }, objectName: `cv-${k}-${b}` });
  }
}
T(s, [{ text: "■ dev  ", options: { color: HEX.saffron, bold: true } }, { text: "■ sel  ", options: { color: HEX.indigo, bold: true } }, { text: "■ fit", options: { color: HEX.slate, bold: true } }],
  { x: 5.95, y: 3.6, w: 3.5, h: 0.25, fontSize: 10 });
T(s, "Every one of the 25,392 pairs is in dev exactly once; models, exemplars, weights and thresholds are rebuilt in every fold.",
  { x: 5.3, y: 3.95, w: 4.2, h: 0.6, fontSize: 10.5 });
T(s, "Confidence intervals: paired bootstrap over pairs and over whole query signs.", { x: 0.5, y: 4.55, w: 9, h: 0.3, fontSize: 10.5, italic: true });
s.addNotes("Because the official labels are hidden, we split the labelled pairs by a stable hash into fit, selection and dev. Models train on fit, every choice is made on sel, and dev is reported. The pair protocol mirrors the official sets, where videos recur but pairings are new. Two stricter splits test new news broadcasts and unseen signs. For the main claim we rotate the dev band five times, so every one of the 25,392 labelled pairs is predicted exactly once by models that never saw it, rebuilding models, exemplar pools, weights and thresholds in each fold. Confidence intervals come from a paired bootstrap, also resampling whole query signs because pairs of the same query are correlated.");

// ===== 12 Results =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Results and comparison", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_p1_cv_folds.png"), x: 0.4, y: 1.0, w: 5.6, h: 2.62, altText: "Per-fold accuracy, previous recipe vs contrastive candidate" });
const ci = CV.delta_acc_candidate_minus_final;
kpi(s, 6.2, 1.0, 1.6, f3(cvp.accuracy), "5-fold OOF accuracy (2 models)");
kpi(s, 7.9, 1.0, 1.6, f3(cvp.macro_f1), "5-fold OOF macro-F1");
kpi(s, 6.2, 2.05, 1.6, f3(cvp.roc_auc), "5-fold OOF ROC-AUC");
kpi(s, 7.9, 2.05, 1.6, "+" + (cvp.accuracy - cvf.accuracy).toFixed(3), "vs previous recipe (0.591), all folds", HEX.saffron);
card(s, 0.5, 3.75, 9.0, 1.12, HEX.light, "res2");
T(s, [{ text: "Fold 0, 4 models: ", options: { bold: true } }, { text: `accuracy ${f3(F4.dev_all.accuracy)}, AUC ${f3(F4.dev_all.roc_auc)} (4 vs 2 models +1.1 points [0.3, 1.9]; fold 0 only, not 5-fold validated)`, options: { breakLine: true } },
  { text: "Robustness (1 model): ", options: { bold: true } }, { text: `held-out broadcasts ${f3(eSrc.sigma_handmax.dev.accuracy)} (A9 0.542) · unseen signs ${f3(eQ.align_handmax.dev.accuracy)} (A9 0.550)`, options: { breakLine: true } },
  { text: "Δ accuracy 95% CI: ", options: { bold: true } }, { text: "[0.116, 0.131] resampling pairs · [0.093, 0.155] resampling whole queries · same fusion weights in all 5 folds" }],
  { x: 0.65, y: 3.82, w: 8.7, h: 1.0, fontSize: 11, paraSpaceAfter: 3 });
s.addNotes("Across all five folds the contrastive candidate reaches 71.5 percent accuracy, macro-F1 0.714 and AUC 0.803, against 59.1 percent for our previous system: plus 12.3 points. The 95 percent interval is 9.3 to 15.5 points even when we resample whole query signs. It wins in every fold, and every fold independently chooses the same fusion weights. With four models, the main dev fold reaches 71.9 percent and AUC 0.807; that improvement is measured on that one fold only. On news broadcasts never seen in training a single model still reaches 66.9 percent, and on unseen signs 61.1 percent, both well above the training-free alignment. None of these is an official score.");

// ===== 13 Limitations =====
s = pres.addSlide({ masterName: "CONTENT" });
s.addText("Limitations", { placeholder: "title" });
s.addImage({ path: path.join(FIG, "fig_p1_robustness.png"), x: 0.4, y: 1.0, w: 4.7, h: 2.2, altText: "Accuracy on pair, held-out broadcast and unseen-sign splits" });
[["Internal evaluation only", "official labels hidden; portal appears closed; no official score"],
  ["Pair protocol", "videos recur, as in the official sets; stricter splits are 3–9 points lower"],
  ["Unseen signs", "0.611: the model partly memorises training queries"],
  ["Single-fold evidence", "4-model gain measured on fold 0 only; fold-0 dev read after sel choices"],
  ["Labels from text", "a word may be ‘present’ without a clearly visible sign"],
  ["Re-implementation", "built from a paper without code; details may differ"]].forEach(([h, d], i) => {
  const x = i < 2 ? 0.5 + i * 2.35 : 5.3, y = i < 2 ? 3.4 : 1.0 + (i - 2) * 1.03;
  const w = i < 2 ? 2.25 : 4.2;
  card(s, x, y, w, i < 2 ? 1.25 : 0.92, HEX.light, "lim-" + i);
  T(s, [{ text: h, options: { bold: true, fontSize: 12, color: HEX.indigo, breakLine: true } }, { text: d, options: { fontSize: 10.5, color: HEX.slate } }],
    { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: i < 2 ? 1.1 : 0.8 }); });
s.addNotes("All numbers are internal; the official labels are hidden and the evaluation portal appears closed. The pair protocol reuses videos exactly like the official sets, and the stricter splits are lower: 66.9 percent for new broadcasts and 61.1 percent for unseen signs, where the model partly memorises the queries it trained on. The four-model gain comes from one fold, and on that fold we read dev after each selection-fold choice, so it may be slightly optimistic; folds one to four never influenced a decision. Labels probably come from English text. And we re-implemented a paper without its code, so details may differ.");

// ===== 14 Conclusion =====
s = pres.addSlide({ masterName: "CLOSING_DARK" });
s.addText("Conclusion and future work", { placeholder: "title" });
T(s, "Contributions", { x: 0.5, y: 1.0, w: 4.4, h: 0.35, fontSize: 15, bold: true, color: HEX.mist, fontFace: "Cambria" });
const done = ["Leakage-aware audit; annotation shortcut documented, never used", "Landmarks for 9,329 / 9,329 videos; training-free baseline suite",
  "Found the real cause of failing neural models: the objective", "Own contrastive spotter: 0.715 OOF vs 0.591, robust on harder splits",
  "Bit-identical reproduction; audited submissions"];
T(s, done.map((d, i) => ({ text: d, options: { bullet: { code: "2713" }, breakLine: i < done.length - 1 } })),
  { x: 0.5, y: 1.4, w: 4.5, h: 2.5, fontSize: 12, color: HEX.white, paraSpaceAfter: 6 });
T(s, "Future work", { x: 5.2, y: 1.0, w: 4.3, h: 0.35, fontSize: 15, bold: true, color: HEX.saffron, fontFace: "Cambria" });
const nxt = ["Confirm the 4-model gain across all 5 folds", "Better unseen-sign generalisation (pretrained sign encoders)",
  "Face and mouthing cues; alternative hand landmarkers", "Evaluate localisation if timing labels appear", "Official evaluation if a post-competition phase opens"];
T(s, nxt.map((d, i) => ({ text: d, options: { bullet: { type: "number" }, breakLine: i < nxt.length - 1 } })),
  { x: 5.2, y: 1.4, w: 4.3, h: 2.5, fontSize: 12, color: HEX.white, paraSpaceAfter: 6 });
T(s, (HAS_ALL ? "Submission candidates: sel-calibrated CANDIDATE_P1_4seed (measured, fold 0) and CANDIDATE_P1_ALLDATA_4seed (same recipe retrained on all labelled pairs; not internally measurable). "
  : "Submission candidate: CANDIDATE_P1_4seed (measured, fold 0). ") + "WPP is not solved, but the system is honest, validated on all labelled data and reproducible.",
  { x: 0.5, y: 4.0, w: 9, h: 0.75, fontSize: 11.5, italic: true, color: "CADCFC" });
T(s, "Sources: WSLP 2026 task page · Exploration-Lab/WSLP dataset (CC BY-NC-ND 4.0) · Apurbo et al., WSLP 2026 (2026.wslp-1.8) · Miech et al., CVPR 2020 · MediaPipe Holistic.",
  { x: 0.5, y: 4.85, w: 8.3, h: 0.35, fontSize: 9, color: HEX.mist });
s.addNotes("To conclude. We built a reproducible, leakage-aware pipeline, found and fixed the real reason our neural models failed, and validated a contrastive pose spotter on all labelled data: 71.5 percent out-of-fold against 59.1 for our previous system, robust on held-out broadcasts, and exactly reproducible. Our submission candidates are the selection-calibrated four-model system, which is measured, and the same recipe retrained on all labelled pairs, whose extra benefit we cannot measure internally. Next steps: confirm four models across folds, improve unseen-sign generalisation, add face and mouthing cues, and obtain an official evaluation if possible. Thank you, I'm happy to take questions.");

(async () => { await pres.writeFile({ fileName: OUT }); console.log("wrote", OUT); })();
