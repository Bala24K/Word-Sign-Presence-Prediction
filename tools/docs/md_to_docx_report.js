// Report variant of md_to_docx.js (22 Nov 2026): no automatic page break before level-1 headings (use a line
// "<!-- pagebreak -->"), captions printed exactly as the image alt text, optional width "{width=60%}" after an image,
// TOC only when the line "<!-- toc -->" is present. Original converter unchanged.
// Minimal Markdown -> DOCX converter for the study guide (headings, paragraphs, **bold**, *italic*, `code`,
// bullet/numbered lists, tables, fenced code, images, blockquotes). Usage:
//   node tools/docs/md_to_docx.js reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.docx
const fs = require("fs");
const path = require("path");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
  ImageRun, AlignmentType, LevelFormat, BorderStyle, PageBreak, TableOfContents, Footer, Header, PageNumber } = D;

const [src, out, headerText] = process.argv.slice(2);
const baseDir = path.dirname(path.resolve(src));
const lines = fs.readFileSync(src, "utf8").replace(/\r/g, "").split("\n");

const INK = "1B2333", INDIGO = "1E2A44", TEAL = "00897B", SLATE = "5B6B82", LIGHT = "F1F4F7", TINT = "E3F2F0";
const BODY = "Calibri", HEAD = "Cambria", MONO = "Consolas";
const PAGE_W = 11906, MARGIN = 1134, CONTENT_W = PAGE_W - 2 * MARGIN; // A4, 2 cm margins (DXA)

function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: MONO, size: 19, color: INDIGO, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}

const children = [];
let numInstance = 0, inNumList = false, firstH1 = true;
const cellBorder = { style: BorderStyle.SINGLE, size: 4, color: "D5DCE4" };
const borders = { top: cellBorder, bottom: cellBorder, left: cellBorder, right: cellBorder };

for (let i = 0; i < lines.length; i++) {
  const line = lines[i];
  if (!/^\d+\.\s/.test(line)) inNumList = false;
  if (line.trim() === "<!-- titlepage -->") {           // centred title page: "SIZE|text" or "SIZEb|text" (bold), blank = space
    for (i++; i < lines.length && lines[i].trim() !== "<!-- /titlepage -->"; i++) {
      const tl = lines[i].match(/^(\d+)(b?)\|(.*)$/);
      if (!tl) { children.push(new Paragraph({ spacing: { after: 0 }, children: [new TextRun({ text: " ", size: 36 })] })); continue; }
      children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
        children: [new TextRun({ text: tl[3], size: Number(tl[1]) * 2, bold: tl[2] === "b", font: HEAD, color: INK })] }));
    }
    children.push(new Paragraph({ children: [new PageBreak()] }));
    continue;
  }
  if (line.trim() === "<!-- pagebreak -->") { children.push(new Paragraph({ children: [new PageBreak()] })); continue; }
  if (line.trim() === "<!-- toc -->") {
    children.push(new Paragraph({ spacing: { before: 120, after: 80 }, children: [new TextRun({ text: "Contents", font: HEAD, size: 26, bold: true, color: TEAL })] }),
      new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
      new Paragraph({ children: [new TextRun({ text: "(Right-click and choose Update Field if the list is empty.)", italics: true, size: 16, color: SLATE })] }));
    continue;
  }
  if (!line.trim() || line.trim() === "---" || line.trim().startsWith("<!--")) continue;

  // fenced code
  if (line.startsWith("```")) {
    const code = [];
    for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
    code.forEach((c, k) => children.push(new Paragraph({
      children: [new TextRun({ text: c || " ", font: MONO, size: 17, color: INK })],
      shading: { type: ShadingType.CLEAR, fill: LIGHT, color: "auto" },
      spacing: { before: k === 0 ? 120 : 0, after: k === code.length - 1 ? 160 : 0, line: 260 },
      indent: { left: 200, right: 200 },
    })));
    continue;
  }
  // headings
  let m = line.match(/^(#{1,3})\s+(.*)$/);
  if (m) {
    const lvl = m[1].length, text = m[2];
    if (lvl === 1 && firstH1) {
      firstH1 = false;
      children.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun(text)] }));
      continue;
    }
    children.push(new Paragraph({ heading: [null, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][lvl],
      children: runs(text) }));
    continue;
  }
  // image
  m = line.match(/^!\[([^\]]*)\]\(([^)]+)\)(\{width=(\d+)%\})?/);
  if (m) {
    const file = path.join(baseDir, m[2]);
    const { w, h, data } = pngSize(file);
    const maxW = Math.round(640 * (m[4] ? Number(m[4]) / 100 : 1)); const scale = maxW / w;
    const ww = Math.round(w * scale), hh = Math.round(h * scale);
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 60 },
      children: [new ImageRun({ type: "png", data, transformation: { width: ww, height: hh },
        altText: { title: m[1], description: m[1], name: path.basename(file) } })] }));
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: runs(m[1], { italics: true, size: 18, color: SLATE }) }));
    continue;
  }
  // table
  if (line.startsWith("|")) {
    const rowsTxt = [];
    for (; i < lines.length && lines[i].startsWith("|"); i++) rowsTxt.push(lines[i]);
    i--;
    const cells = rowsTxt.filter((r) => !/^\|[\s:|-]+\|$/.test(r)).map((r) => r.slice(1, -1).split("|").map((c) => c.trim()));
    const nCol = cells[0].length;
    const colW = Math.floor(CONTENT_W / nCol); const widths = Array(nCol).fill(colW);
    children.push(new Table({ width: { size: colW * nCol, type: WidthType.DXA }, columnWidths: widths,
      rows: cells.map((r, ri) => new TableRow({ tableHeader: ri === 0, children: r.map((c) => new TableCell({
        borders, width: { size: colW, type: WidthType.DXA },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: INDIGO, color: "auto" } : (ri % 2 === 0 ? { type: ShadingType.CLEAR, fill: "F7F9FB", color: "auto" } : undefined),
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new Paragraph({ spacing: { before: 0, after: 0 }, children: runs(c, ri === 0 ? { bold: true, color: "FFFFFF", size: 19 } : { size: 19 }) })],
      })) })) }));
    children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
    continue;
  }
  // blockquote
  if (line.startsWith(">")) {
    children.push(new Paragraph({ children: runs(line.replace(/^>\s?/, "")), shading: { type: ShadingType.CLEAR, fill: TINT, color: "auto" },
      indent: { left: 200, right: 200 }, spacing: { before: 120, after: 160 },
      border: { left: { style: BorderStyle.SINGLE, size: 18, color: TEAL, space: 8 } } }));
    continue;
  }
  // lists
  m = line.match(/^(\s*)-\s+(.*)$/);
  if (m) { children.push(new Paragraph({ numbering: { reference: "bullets", level: m[1].length >= 2 ? 1 : 0 }, children: runs(m[2]), spacing: { after: 60 } })); continue; }
  m = line.match(/^\d+\.\s+(.*)$/);
  if (m) {
    if (!inNumList) { numInstance++; inNumList = true; }
    children.push(new Paragraph({ numbering: { reference: "numbers", level: 0, instance: numInstance }, children: runs(m[1]), spacing: { after: 60 } }));
    continue;
  }
  // indented continuation inside a numbered list
  if (/^\s{3,}\S/.test(line)) { children.push(new Paragraph({ indent: { left: 720 }, children: runs(line.trim()), spacing: { after: 80 } })); continue; }
  children.push(new Paragraph({ children: runs(line), spacing: { after: 140, line: 300 } }));
}

const doc = new Document({
  creator: "WPP project", title: headerText || "Project Study and Presentation Guide", description: "WSLP 2026 Task 3",
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: BODY, size: 22, color: INK } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: HEAD, size: 48, bold: true, color: INDIGO }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: HEAD, size: 36, bold: true, color: INDIGO }, paragraph: { spacing: { before: 120, after: 200 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: HEAD, size: 28, bold: true, color: TEAL }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: BODY, size: 24, bold: true, color: INK }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
    { reference: "numbers", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: headerText || "WSLP 2026 Task 3 · Study and presentation guide", size: 16, color: SLATE })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: SLATE })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out, children.length, "blocks"); });
