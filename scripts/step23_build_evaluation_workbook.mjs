import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const artifactToolModule = process.env.ARTIFACT_TOOL_MODULE
  ? pathToFileURL(process.env.ARTIFACT_TOOL_MODULE).href
  : "@oai/artifact-tool";
const { SpreadsheetFile, Workbook } = await import(artifactToolModule);

const root = process.cwd();
const inputPath = path.join(root, "data", "processed", "step23_evaluation", "step23_ab_results.json");
const outputDir = path.join(root, "outputs", "step23_search_evaluation");
const previewDir = path.join(root, "reports", "step23_evaluation_preview");
const data = JSON.parse(await fs.readFile(inputPath, "utf8"));
if (data.query_count !== 30 || data.sample.count !== 5000 || data.conditions.C !== "not_run") {
  throw new Error("Expected STEP 23 A/B results over 5,000 songs with C not run");
}

const workbook = Workbook.create();
const summary = workbook.worksheets.add("진행 요약");
const evaluation = workbook.worksheets.add("관련도 평가");
const queries = workbook.worksheets.add("질의 목록");
const guide = workbook.worksheets.add("평가 안내");
for (const sheet of [summary, evaluation, queries, guide]) sheet.showGridLines = false;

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
const lastRow = flatRows.length + 1;

summary.getRange("A2:F2").merge();
summary.getRange("A2").values = [["STEP 23 검색 관련도 평가 진행"]];
summary.getRange("A2").format = { font: { name: font, size: 15, bold: true, color: dark } };
summary.getRange("A4:B8").values = [
  ["항목", "값"],
  ["평가 질의", 30],
  ["평가 후보 칸", flatRows.length],
  ["입력 완료", ""],
  ["C 조건", "미실행"],
];
summary.getRange("B7").formulas = [[`=SUM(D11:D40)`]];
summary.getRange("A4:B4").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
summary.getRange("A5:B8").format.font = { name: font, size: 10, color: "#20222A" };
summary.getRange("A4:B8").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("A10:E10").values = [["query_id", "평가 질의", "후보 수", "입력 수", "상태"]];
const summaryRows = data.queries.map((query) => [query.id, query.query, query.candidate_count, "", ""]);
summary.getRange("A11:E40").values = summaryRows;
for (let row = 11; row <= 40; row += 1) {
  summary.getRange(`D${row}`).formulas = [[
    `=COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},0)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},1)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},2)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},3)+COUNTIFS('관련도 평가'!$A$2:$A$${lastRow},A${row},'관련도 평가'!$H$2:$H$${lastRow},"판단 불가")`,
  ]];
  summary.getRange(`E${row}`).formulas = [[`=IF(D${row}=C${row},"완료","미완료")`]];
}
summary.getRange("A10:E10").format = { fill: dark, font: { name: font, size: 9, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", wrapText: true };
summary.getRange("A11:E40").format.font = { name: font, size: 9, color: "#20222A" };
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
evaluation.tables.add(`A1:I${lastRow}`, true, "RelevanceEvaluationTable").style = "TableStyleMedium4";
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

queries.getRange("A1:C31").values = [["query_id", "질의 유형", "평가 질의"], ...data.queries.map((query) => [query.id, query.type, query.query])];
queries.getRange("A1:C1").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
queries.getRange("A2:C31").format.font = { name: font, size: 10, color: "#20222A" };
queries.getRange("A:A").format.columnWidth = 26;
queries.getRange("B:B").format.columnWidth = 28;
queries.getRange("C:C").format.columnWidth = 64;
queries.getRange("C2:C31").format.wrapText = true;
queries.freezePanes.freezeRows(1);

guide.getRange("A2:B2").values = [["STEP 23 평가 안내", "설명"]];
guide.getRange("A3:B17").values = [
  ["연구 질문", data.research_question],
  ["비교 범위", "A와 B 모두 STEP 9의 동일한 5,000곡, 제목과 태그만 사용"],
  ["검색 방식 블라인드", "관련도 평가 시 A/B 방식, 원래 순위, 점수, 인기도를 표시하지 않음"],
  ["3점", "검색 의도와 매우 관련 있음"],
  ["2점", "검색 의도와 관련 있음"],
  ["1점", "일부 관련 있음"],
  ["0점", "관련 없음"],
  ["판단 불가", "제목과 태그만으로 평가하기 어려움. 0점으로 계산하지 않음"],
  ["평가 근거", "이번 평가는 제목·태그 메타데이터 관련성 평가이며 실제 음악 품질 평가가 아님"],
  ["입력 위치", "관련도 평가 시트의 노란색 관련도 점수 칸"],
  ["Precision@5", "Top-5 전부 숫자 평가일 때만 2점 이상을 관련 결과로 계산"],
  ["nDCG@5", "Top-5 전부 숫자 평가일 때만 0~3점 순위 품질 계산"],
  ["현재 상태", "사람 평가 0건, 지표 미계산"],
  ["C 조건", "Qwen3 실제 결과 파일 검증 후 같은 질의·표본으로 워크북을 다시 생성"],
  ["개인정보", "이름·이메일·IP를 기록하지 않음"],
];
guide.getRange("A2:B2").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center" };
guide.getRange("A3:A17").format = { fill: lightPurple, font: { name: font, size: 10, bold: true, color: dark }, verticalAlignment: "top" };
guide.getRange("B3:B17").format = { font: { name: font, size: 10, color: "#20222A" }, wrapText: true, verticalAlignment: "top" };
guide.getRange("A:A").format.columnWidth = 26;
guide.getRange("B:B").format.columnWidth = 96;
guide.getRange("A2:B17").format.borders = { preset: "outside", style: "thin", color: line };

summary.tabColor = dark;
evaluation.tabColor = purple;
queries.tabColor = "#8D7BC7";
guide.tabColor = "#8D7BC7";
workbook.recalculate();

const inspection = await workbook.inspect({ kind: "table", range: "진행 요약!A1:F40", include: "values,formulas", tableMaxRows: 40, tableMaxCols: 6, maxChars: 16000 });
const errors = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 200 }, summary: "final formula error scan" });
console.log(inspection.ndjson);
console.log(errors.ndjson);

await fs.mkdir(outputDir, { recursive: true });
await fs.mkdir(previewDir, { recursive: true });
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outputDir, "step23_relevance_evaluation.xlsx"));
for (const [sheetName, range, filename] of [
  ["진행 요약", "A1:F40", "summary.png"],
  ["관련도 평가", "A1:I14", "evaluation.png"],
  ["질의 목록", "A1:C31", "queries.png"],
  ["평가 안내", "A1:B17", "guide.png"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, filename), new Uint8Array(await preview.arrayBuffer()));
}

console.log(JSON.stringify({ rows: flatRows.length, output: path.join(outputDir, "step23_relevance_evaluation.xlsx") }));

