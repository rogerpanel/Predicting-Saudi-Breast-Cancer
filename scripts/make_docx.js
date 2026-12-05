// Build the Word files for submission: docs/submission/title_page.docx and cover_letter.docx.
// The cover letter is read from docs/cover_letter.md; word counts come from scripts/wordcount.py.
const fs = require("fs");
const { execSync } = require("child_process");
const { Document, Packer, Paragraph, TextRun, AlignmentType } = require("docx");

const FONT = "Times New Roman";
const TITLE = "Predicting breast cancer grade from routine clinical data: external validation and transport to Saudi case-mix";
const py = process.env.PY || "python3";
const wc = execSync(`${py} scripts/wordcount.py`).toString();
const count = (name) => { const m = wc.match(new RegExp(name + "\\s+texcount\\s+(\\d+)")); if (!m) throw new Error("no count: " + name); return Number(m[1]).toLocaleString("en-GB"); };

// inline markdown (**bold**, *italic*, `code`, <url>) -> runs
function runs(text, base = {}) {
  const out = []; const re = /\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`|<(https?:[^>]+)>/g; let i = 0, m;
  const push = (t, o = {}) => { if (t) out.push(new TextRun({ text: t, font: FONT, size: 24, ...base, ...o })); };
  while ((m = re.exec(text))) {
    push(text.slice(i, m.index));
    if (m[1] !== undefined) { const inner = m[1].replace(/^\*(.+)\*$/, "$1"); push(inner, { bold: true, italics: inner !== m[1] }); }
    else if (m[2] !== undefined) push(m[2], { italics: true });
    else push(m[3] !== undefined ? m[3] : m[4]);
    i = re.lastIndex;
  }
  push(text.slice(i)); return out;
}
const para = (text, o = {}) => new Paragraph({ children: runs(text, o.run), alignment: o.align, spacing: { after: o.after ?? 160, line: 300 }, indent: o.indent });
const field = (label, text) => new Paragraph({ spacing: { after: 160, line: 300 },
  children: [new TextRun({ text: label + ": ", bold: true, font: FONT, size: 24 }), ...runs(text)] });
const doc = (children) => new Document({
  styles: { default: { document: { run: { font: FONT, size: 24 } } } },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children }] });

// ---- title page ----
const titlePage = doc([
  para(TITLE, { align: AlignmentType.CENTER, run: { bold: true, size: 32 }, after: 320 }),
  para("Aminat Abiola Ajibola", { align: AlignmentType.CENTER, run: { size: 26 }, after: 80 }),
  para("College of Computer Science and Engineering, University of Hafr Al-Batin, Hafr Al-Batin, Eastern Province, Kingdom of Saudi Arabia", { align: AlignmentType.CENTER, after: 80 }),
  para("ORCID: 0000-0003-3387-6845", { align: AlignmentType.CENTER, after: 360 }),
  field("Corresponding author", "Dr. Aminat Abiola Ajibola, Assistant Professor, College of Computer Science and Engineering, University of Hafr Al-Batin, Eastern Province, Kingdom of Saudi Arabia. E-mail: a3ajibola@gmail.com. Telephone: +966-550047554."),
  field("Article type", "Original article"),
  field("Word count", `main text ${count("main text")} (limit 3,000); abstract ${count("abstract")} (limit 250)`),
  field("Display items", "6 (4 tables, 2 figures); Supplementary Material: 1 file"),
  field("Funding", "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."),
  field("Declaration of competing interest", "The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."),
  field("CRediT authorship contribution statement", "Aminat Abiola Ajibola: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft, Writing – review and editing."),
  field("Acknowledgements", "None."),
  field("Ethics", "Secondary analysis of de-identified, publicly released data; no ethics approval or consent was required."),
  field("Data and code availability", "All data are public. Code, configuration and result files that reproduce every number in the paper are available at https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer."),
  field("Declaration of generative AI and AI-assisted technologies", "The analysis code was written, and the manuscript text was drafted and edited, with the assistance of a generative AI tool (Claude Code, Anthropic) under the author's direction. The author reviewed and verified the code, the results and the text, and takes full responsibility for the content. The full declaration is in the manuscript."),
]);

// ---- cover letter (from the markdown source) ----
let md = fs.readFileSync("docs/cover_letter.md", "utf8");
md = md.split("\n---\n")[0].split("\n").filter((l) => !l.startsWith("#") && !l.startsWith(">")).join("\n");
const letter = [
  para("Dr. Aminat Abiola Ajibola", { run: { bold: true }, after: 0 }),
  para("College of Computer Science and Engineering, University of Hafr Al-Batin", { after: 0 }),
  para("Eastern Province, Kingdom of Saudi Arabia", { after: 0 }),
  para("a3ajibola@gmail.com · +966-550047554", { after: 320 }),
];
for (const block of md.split(/\n\s*\n/).map((b) => b.trim()).filter(Boolean)) {
  const lines = block.split("\n");
  if (lines.some((l) => /  $/.test(l)) || /^Dr\. /.test(lines[0])) {        // hard line breaks: address / signature
    if (/^Dr\. /.test(lines[0])) letter.push(para("", { after: 480 }));      // room for a signature
    lines.forEach((l, k) => letter.push(para(l.trim(), { after: k === lines.length - 1 ? 200 : 0 })));
  } else if (/^\d+\. /.test(lines[0])) {                                     // numbered list
    block.split(/\n(?=\d+\. )/).forEach((it) => letter.push(para(it.replace(/\s*\n\s*/g, " "), { indent: { left: 400, hanging: 400 }, after: 100 })));
  } else letter.push(para(lines.join(" ")));
}

(async () => {
  fs.mkdirSync("docs/submission", { recursive: true });
  fs.writeFileSync("docs/submission/title_page.docx", await Packer.toBuffer(titlePage));
  fs.writeFileSync("docs/submission/cover_letter.docx", await Packer.toBuffer(doc(letter)));
  console.log("wrote docs/submission/title_page.docx and cover_letter.docx");
})();
