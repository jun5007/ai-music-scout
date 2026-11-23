import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const artifactToolModule = process.env.ARTIFACT_TOOL_MODULE
  ? pathToFileURL(process.env.ARTIFACT_TOOL_MODULE).href
  : "@oai/artifact-tool";
const { SpreadsheetFile, Workbook } = await import(artifactToolModule);

const root = process.cwd();
const inputPath = path.join(root, "data", "processed", "step24_evaluation", "step24_pilot_plan.json");
const outputDir = path.join(root, "outputs", "step24_search_audit");
const previewDir = path.join(root, "reports", "step24_pilot_preview");
const data = JSON.parse(await fs.readFile(inputPath, "utf8"));
if (data.query_count !== 10 || data.human_judgments_present !== false) {
  throw new Error("Expected an unrated STEP 24 plan with exactly 10 queries");
}

const workbook = Workbook.create();
const summary = workbook.worksheets.add("진행 요약");
const evaluation = workbook.worksheets.add("관련도 평가");
const selection = workbook.worksheets.add("질의 선정");
const guide = workbook.worksheets.add("평가 안내");
for (const sheet of [summary, evaluation, selection, guide]) sheet.showGridLines = false;

const font = "Arial";
const dark = "#30235F";
const purple = "#6E56CF";
const lightPurple = "#EEE9FF";
const inputFill = "#FFF3C4";
const line = "#D9D4E8";

const flatRows = [];
for (const query of data.queries) {
  query.candidates_blind.forEach((candidate, index) => {
    flatRows.push([
      query.id,
      query.type,
      query.query,
      index + 1,
      candidate.song_id,
      candidate.title,
      candidate.tags,
      null,
      null,
    ]);
  });
}
if (flatRows.length !== data.candidate_count) throw new Error("Candidate count mismatch");
const lastRow = flatRows.length + 1;
const summaryLastRow = data.query_count + 10;

summary.getRange("A2:F2").merge();
summary.getRange("A2").values = [["STEP 24 소규모 검색 관련도 평가"]];
summary.getRange("A2").format = { font: { name: font, size: 15, bold: true, color: dark } };
summary.getRange("A4:B8").values = [
  ["항목", "값"],
  ["평가 질의", data.query_count],
  ["평가 후보 칸", flatRows.length],
  ["입력 완료", ""],
  ["C 조건", "미실행"],
];
summary.getRange("B7").formulas = [[`=SUM(D11:D${summaryLastRow})`]];
summary.getRange("A4:B4").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A5:B8").format.font = { name: font, size: 10, color: "#20222A" };
summary.getRange("A4:B8").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("A10:E10").values = [["query_id", "평가 질의", "후보 수", "입력 수", "상태"]];
summary.getRange(`A11:E${summaryLastRow}`).values = data.queries.map((query) => [query.id, query.query, query.candidate_count, "", ""]);
for (let row = 11; row <= summaryLastRow; row += 1) {
  summary.getRange(`D${row}`).formulas = [[
    `=COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},0)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},1)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},2)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},3)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},"판단 불가")`,
  ]];
  summary.getRange(`E${row}`).formulas = [[`=IF(D${row}=C${row},"완료","미완료")`]];
}
summary.getRange("A10:E10").format = { fill: dark, font: { name: font, size: 9, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange(`A11:E${summaryLastRow}`).format.font = { name: font, size: 9, color: "#20222A" };
summary.getRange("A:A").format.columnWidth = 24;
summary.getRange("B:B").format.columnWidth = 58;
summary.getRange("C:E").format.columnWidth = 14;
summary.freezePanes.freezeRows(10);

evaluation.getRange(`A1:I${lastRow}`).values = [[
  "query_id", "질의 유형", "평가 질의", "무작위 표시 순서", "song_id", "곡 제목", "태그", "관련도 점수", "평가 메모",
], ...flatRows];
evaluation.getRange("A1:I1").format = { fill: dark, font: { name: font, size: 9, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center", wrapText: true };
evaluation.getRange(`A2:I${lastRow}`).format = { font: { name: font, size: 9, color: "#20222A" }, verticalAlignment: "top" };
evaluation.getRange(`H2:I${lastRow}`).format.fill = inputFill;
evaluation.getRange(`H2:H${lastRow}`).dataValidation = { rule: { type: "list", values: ["0", "1", "2", "3", "판단 불가"] } };
evaluation.freezePanes.freezeRows(1);
evaluation.freezePanes.freezeColumns(3);
evaluation.tables.add(`A1:I${lastRow}`, true, "Step24PilotEvaluationTable").style = "TableStyleMedium4";
evaluation.getRange("A:A").format.columnWidth = 24;
evaluation.getRange("B:B").format.columnWidth = 22;
evaluation.getRange("C:C").format.columnWidth = 52;
evaluation.getRange("D:D").format.columnWidth = 16;
evaluation.getRange("E:E").format.columnWidth = 38;
evaluation.getRange("F:F").format.columnWidth = 34;
evaluation.getRange("G:G").format.columnWidth = 52;
evaluation.getRange("H:H").format.columnWidth = 18;
evaluation.getRange("I:I").format.columnWidth = 32;
evaluation.getRange(`C2:C${lastRow}`).format.wrapText = true;
evaluation.getRange(`F2:I${lastRow}`).format.wrapText = true;

selection.getRange(`A1:D${data.query_count + 1}`).values = [["query_id", "질의 유형", "평가 질의", "선정 이유"], ...data.queries.map((query) => [
  query.id,
  query.type,
  query.query,
  query.selection_reason,
])];
selection.getRange("A1:D1").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
selection.getRange(`A2:D${data.query_count + 1}`).format = { font: { name: font, size: 10, color: "#20222A" }, verticalAlignment: "top", wrapText: true };
selection.getRange("A:A").format.columnWidth = 26;
selection.getRange("B:B").format.columnWidth = 28;
selection.getRange("C:C").format.columnWidth = 58;
selection.getRange("D:D").format.columnWidth = 80;
selection.freezePanes.freezeRows(1);

guide.getRange("A2:B2").values = [["STEP 24 평가 안내", "설명"]];
guide.getRange("A3:B18").values = [
  ["목적", "STEP 23 전체 30개보다 부담이 작은 10개 질의 파일럿으로 평가 절차를 먼저 검증"],
  ["비교 범위", "A와 B 모두 STEP 9의 동일한 5,000곡, 제목과 태그만 사용"],
  ["블라인드", "A/B 방식, 원래 순위, 검색 점수, 인기도를 표시하지 않음"],
  ["중복 후보", "같은 질의의 A/B Top-5에 같은 곡이 있으면 한 번만 표시"],
  ["3점", "검색 의도와 매우 관련 있음"],
  ["2점", "검색 의도와 관련 있음"],
  ["1점", "일부 관련 있음"],
  ["0점", "관련 없음"],
  ["판단 불가", "제목과 태그만으로 평가하기 어려움. 0점으로 계산하지 않음"],
  ["평가 근거", "제목·태그 메타데이터 관련성만 평가하며 실제 음악 품질은 평가하지 않음"],
  ["Precision@5", "한 방식의 Top-5가 모두 숫자 평가일 때만 2점 이상을 관련 결과로 계산"],
  ["nDCG@5", "한 방식의 Top-5가 모두 숫자 평가일 때만 0~3점 순위 품질 계산"],
  ["미평가 처리", "빈칸과 판단 불가를 0점으로 바꾸지 않음"],
  ["현재 상태", "사람 평가 0건, Precision@5와 nDCG@5 미계산"],
  ["C 조건", "Qwen3 실제 실행 결과는 아직 연결하지 않았으며 성공 결과를 가정하지 않음"],
  ["개인정보", "이름·이메일·IP를 기록하지 않음"],
];
guide.getRange("A2:B2").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
guide.getRange("A3:A18").format = { fill: lightPurple, font: { name: font, size: 10, bold: true, color: dark }, verticalAlignment: "top" };
guide.getRange("B3:B18").format = { font: { name: font, size: 10, color: "#20222A" }, wrapText: true, verticalAlignment: "top" };
guide.getRange("A:A").format.columnWidth = 26;
guide.getRange("B:B").format.columnWidth = 96;
guide.getRange("A2:B18").format.borders = { preset: "outside", style: "thin", color: line };

summary.tabColor = dark;
evaluation.tabColor = purple;
selection.tabColor = "#8D7BC7";
guide.tabColor = "#8D7BC7";
workbook.recalculate();

const inspection = await workbook.inspect({ kind: "table", range: `진행 요약!A1:F${summaryLastRow}`, include: "values,formulas", tableMaxRows: 30, tableMaxCols: 6, maxChars: 16000 });
const errors = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 200 }, summary: "final formula error scan" });
console.log(inspection.ndjson);
console.log(errors.ndjson);

await fs.mkdir(outputDir, { recursive: true });
await fs.mkdir(previewDir, { recursive: true });
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outputDir, "step24_pilot_relevance_evaluation.xlsx"));
for (const [sheetName, range, filename] of [
  ["진행 요약", `A1:F${summaryLastRow}`, "summary.png"],
  ["관련도 평가", "A1:I14", "evaluation.png"],
  ["질의 선정", `A1:D${data.query_count + 1}`, "selection.png"],
  ["평가 안내", "A1:B18", "guide.png"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, filename), new Uint8Array(await preview.arrayBuffer()));
}

console.log(JSON.stringify({ rows: flatRows.length, output: path.join(outputDir, "step24_pilot_relevance_evaluation.xlsx") }));
