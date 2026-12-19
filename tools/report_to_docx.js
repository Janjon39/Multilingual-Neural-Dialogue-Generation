// Build report/report.docx from report/report.md.
//
// Supports the Markdown subset used in the report: #/##/### headings, paragraphs, - and 1. lists,
// pipe tables, > quotes, ![caption](image.png) figures, and **bold**, *italic*, `code` inline.
//
// Usage (from the project root):  node tools/report_to_docx.js
// Then the PDF:                   powershell -File tools/docx_to_pdf.ps1
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
  ImageRun, AlignmentType, LevelFormat, BorderStyle, Footer, PageNumber, TableLayoutType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const MD = path.join(ROOT, "report", "report.md");
const OUT = path.join(ROOT, "report", "report.docx");

const FONT = "Calibri";
const MONO = "Consolas";
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1300;          // A4, ~0.9 in margins
const CONTENT_W = PAGE_W - 2 * MARGIN;                       // DXA
const MAX_IMG_PX = Math.round((CONTENT_W / 1440) * 96);      // content width in pixels at 96 dpi

// ---- inline markdown -> TextRuns ----------------------------------------------------------------
function inline(text, base = {}) {
  // "<br>" inside a table cell = line break
  if (text.includes("<br>")) {
    return text.split("<br>").flatMap((part, k) => {
      const r = inline(part, base);
      if (k > 0) r.unshift(new TextRun({ break: 1, ...base }));
      return r;
    });
  }
  const runs = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) runs.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) runs.push(new TextRun({ text: tok.slice(2, -2), bold: true, ...base }));
    else if (tok.startsWith("`")) runs.push(new TextRun({ text: tok.slice(1, -1), font: MONO, size: 19, ...base }));
    else runs.push(new TextRun({ text: tok.slice(1, -1), italics: true, ...base }));
    last = m.index + tok.length;
  }
  if (last < text.length) runs.push(new TextRun({ text: text.slice(last), ...base }));
  return runs;
}

// ---- images ---------------------------------------------------------------------------------------
function pngSize(buf) { return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) }; }

let figureCount = 0;
function figure(caption, src) {
  const file = path.resolve(path.dirname(MD), src);
  const data = fs.readFileSync(file);
  const { w, h } = pngSize(data);
  const width = Math.min(MAX_IMG_PX, Math.round(w / 1.6));   // figures are saved at ~160 dpi
  const height = Math.round(width * h / w);
  figureCount++;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width, height },
        altText: { title: caption, description: caption, name: path.basename(file) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: inline(caption, { italics: true, size: 19, color: "444444" }) }),
  ];
}

// ---- tables -----------------------------------------------------------------------------------------
function splitRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}
function table(lines) {
  const rows = lines.filter((l, i) => !(i === 1 && /^\|?\s*:?-{2,}/.test(l.trim()))).map(splitRow);
  const n = Math.max(...rows.map((r) => r.length));
  // column widths proportional to the longest cell text (with a floor), summing to CONTENT_W
  const lens = Array.from({ length: n }, (_, j) => Math.max(6, ...rows.map((r) => Math.min(60, (r[j] || "").length))));
  const total = lens.reduce((a, b) => a + b, 0);
  const widths = lens.map((l) => Math.floor((l / total) * CONTENT_W));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "B0B7C3" };
  const borders = { top: border, bottom: border, left: border, right: border };
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: Array.from({ length: n }, (_, j) => new TableCell({
        width: { size: widths[j], type: WidthType.DXA }, borders,
        margins: { top: 50, bottom: 50, left: 90, right: 90 },
        shading: i === 0 ? { type: ShadingType.CLEAR, color: "auto", fill: "E8EEF6" } : undefined,
        children: [new Paragraph({ spacing: { before: 0, after: 0 },
          children: inline(r[j] || "", { size: 18, bold: i === 0 ? true : undefined }) })],
      })),
    })),
  });
}

// ---- block parser -----------------------------------------------------------------------------------
function build(md) {
  const lines = md.replace(/\r/g, "").split("\n");
  const out = [];
  let para = [];
  let numberedInstance = 0;
  const flush = () => {
    if (para.length) out.push(new Paragraph({ spacing: { after: 140 }, children: inline(para.join(" ")) }));
    para = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const t = line.trim();
    if (!t) { flush(); continue; }
    let m;
    if ((m = /^(#{1,3})\s+(.*)$/.exec(t))) {
      flush();
      const level = m[1].length;
      if (level === 1) out.push(new Paragraph({ heading: HeadingLevel.TITLE, children: inline(m[2]) }));
      else out.push(new Paragraph({ heading: level === 2 ? HeadingLevel.HEADING_1 : HeadingLevel.HEADING_2,
        children: inline(m[2]) }));
      continue;
    }
    if ((m = /^!\[(.*)\]\((.*)\)$/.exec(t))) { flush(); out.push(...figure(m[1], m[2])); continue; }
    if (t.startsWith("|")) {
      flush();
      const block = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) block.push(lines[i++]);
      i--;
      out.push(table(block), new Paragraph({ spacing: { after: 120 }, children: [] }));
      continue;
    }
    if (t.startsWith(">")) {
      flush();
      out.push(new Paragraph({ spacing: { after: 140 }, indent: { left: 360 },
        border: { left: { style: BorderStyle.SINGLE, size: 12, color: "9AA5B1", space: 8 } },
        children: inline(t.replace(/^>\s?/, ""), { italics: true, color: "555555" }) }));
      continue;
    }
    if ((m = /^(\s*)[-*]\s+(.*)$/.exec(line)) || (m = /^(\s*)(\d+)\.\s+(.*)$/.exec(line))) {
      flush();
      const numbered = /^\s*\d+\./.test(line);
      if (numbered && !/^\s*\d+\./.test(lines[i - 1] || "")) numberedInstance++;
      const depth = m[1].length >= 2 ? 1 : 0;
      let text = numbered ? m[3] : m[2];
      // continuation lines (indented, not a new list item)
      while (i + 1 < lines.length && /^\s{2,}\S/.test(lines[i + 1]) && !/^\s*([-*]|\d+\.)\s/.test(lines[i + 1])) {
        text += " " + lines[++i].trim();
      }
      out.push(new Paragraph({
        numbering: numbered ? { reference: "numbers", level: depth, instance: numberedInstance }
                            : { reference: "bullets", level: depth },
        spacing: { after: 60 }, children: inline(text) }));
      continue;
    }
    para.push(t);
  }
  flush();
  return out;
}

const children = build(fs.readFileSync(MD, "utf8"));
const doc = new Document({
  creator: "NLP final project team",
  title: "Multilingual Neural Dialogue Generation for English and Arabic",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 40, bold: true, color: "1F3A5F" },
        paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1F3A5F" },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 25, bold: true, color: "2E5A88" },
        paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [0, 1].map((lvl) => ({ level: lvl, format: LevelFormat.BULLET,
        text: lvl ? "–" : "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360 * (lvl + 1) + 360, hanging: 300 } } } })) },
      { reference: "numbers", levels: [0, 1].map((lvl) => ({ level: lvl, format: LevelFormat.DECIMAL,
        text: `%${lvl + 1}.`, alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360 * (lvl + 1) + 360, hanging: 360 } } } })) },
    ],
  },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H },
      margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log(`wrote ${OUT} (${figureCount} figures)`);
});
