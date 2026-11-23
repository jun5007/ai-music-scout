import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const artifactToolModule = process.env.ARTIFACT_TOOL_MODULE
  ? pathToFileURL(process.env.ARTIFACT_TOOL_MODULE).href
  : "@oai/artifact-tool";
const { FileBlob, SpreadsheetFile, Workbook } = await import(artifactToolModule);

const root = process.cwd();
const inputPath = path.join(root, "data", "processed", "lyrics_review", "step22_auto_review_results.json");
const manualPath = path.join(root, "data", "processed", "lyrics_review", "step22_manual_review_30.xlsx");
const outputDir = path.join(root, "outputs", "step22_auto_review");
const previewDir = path.join(root, "reports", "step22_auto_review_preview");
const data = JSON.parse(await fs.readFile(inputPath, "utf8"));
if (data.selected_count !== 30 || data.source_prompt_included !== false || data.human_labels_modified !== false) {
  throw new Error("Expected a 30-song automatic review without prompt text or human-label edits");
}

// Read only the human-input cells to prove the manual workbook is kept separate.
const manualBlob = await FileBlob.load(manualPath);
const manualWorkbook = await SpreadsheetFile.importXlsx(manualBlob);
const manualInputValues = manualWorkbook.worksheets.getItem("수동 검토").getRange("I2:O2").values[0];
const manualFirstRowNonblank = manualInputValues.filter((value) => value !== null && String(value).trim() !== "").length;

const workbook = Workbook.create();
const summary = workbook.worksheets.add("자동 검토 요약");
const results = workbook.worksheets.add("자동 검토 결과");
const method = workbook.worksheets.add("방법 및 한계");
for (const sheet of [summary, results, method]) sheet.showGridLines = false;

const font = "Arial";
const dark = "#30235F";
const purple = "#6E56CF";
const lightPurple = "#EEE9FF";
const lightBlue = "#DDF3FF";
const lightAmber = "#FFF3C4";
const lightRed = "#FFE2E2";
const line = "#D9D4E8";

summary.getRange("A2:H2").merge();
summary.getRange("A2").values = [["STEP 22 자동 가사 검토 결과"]];
summary.getRange("A2").format = { font: { name: font, size: 15, bold: true, color: dark }, verticalAlignment: "center" };
summary.getRange("A4:B4").values = [["항목", "곡 수"]];
summary.getRange("A5:B12").values = [
  ["자동 검토 대상", 30],
  ["자동 판정 가능", data.summary.review_status_counts["자동 판정 가능"] || 0],
  ["검토 필요", data.summary.review_status_counts["검토 필요"] || 0],
  ["전체 신뢰 보통", data.summary.confidence_counts["보통"] || 0],
  ["전체 신뢰 낮음", data.summary.confidence_counts["낮음"] || 0],
  ["권한 미확인", data.summary.rights_counts["미확인"] || 0],
  ["사람 검증 완료", 0],
  ["가사 원문 저장", 0],
];

const decisionFields = [
  ["가사 본문 후보", "lyrics_body_candidate"],
  ["생성 지시 혼합", "generation_instruction_mixed"],
  ["기악곡 후보", "instrumental_candidate"],
  ["판단 불가", "unjudgeable"],
];
summary.getRange("D4:G4").values = [["자동 판정", "예", "아니오", "불확실"]];
summary.getRange("D5:G8").values = decisionFields.map(([label, key]) => {
  const counts = data.summary.decision_counts[key] || {};
  return [label, counts["예"] || 0, counts["아니오"] || 0, counts["불확실"] || 0];
});

summary.getRange("A14:H14").merge();
summary.getRange("A14").values = [["중요: 자동 규칙 기반 분류이며 사람의 실제 검토 결과나 이용 권한 확인이 아닙니다."]];
summary.getRange("A14").format = { fill: lightAmber, font: { name: font, size: 10, bold: true, color: "#6F4E00" }, wrapText: true };
summary.getRange("A16:B20").values = [
  ["보존 확인", "값"],
  ["수동 검토 파일", "읽기만 수행"],
  ["첫 번째 행 입력 감지", manualFirstRowNonblank > 0 ? `입력 ${manualFirstRowNonblank}칸 보존` : "입력 없음"],
  ["수동 파일 SHA-256", data.manual_workbook_sha256_before],
  ["권한 상태", "30곡 모두 미확인"],
];

for (const headerRange of ["A4:B4", "D4:G4", "A16:B16"]) {
  summary.getRange(headerRange).format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center" };
}
summary.getRange("A5:B12").format.font = { name: font, size: 10, color: "#20222A" };
summary.getRange("D5:G8").format.font = { name: font, size: 10, color: "#20222A" };
summary.getRange("A17:B20").format.font = { name: font, size: 10, color: "#20222A" };
summary.getRange("A4:B12").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("D4:G8").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("A16:B20").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("A:A").format.columnWidth = 26;
summary.getRange("B:B").format.columnWidth = 46;
summary.getRange("C:C").format.columnWidth = 3;
summary.getRange("D:D").format.columnWidth = 24;
summary.getRange("E:G").format.columnWidth = 13;
summary.getRange("H:H").format.columnWidth = 4;
summary.getRange("B19").format.wrapText = true;
summary.getRange("A19:B19").format.rowHeight = 34;

const headers = [
  "순번", "선정 층", "song_id", "제목", "태그",
  "가사 본문 후보", "가사 신뢰", "가사 근거",
  "생성 지시 혼합", "혼합 신뢰", "혼합 근거",
  "기악곡 후보", "기악 신뢰", "기악 근거",
  "판단 불가", "판단 근거", "전체 신뢰", "검토 상태", "충돌·불확실 이유",
  "권한 상태", "사람 검증", "source_prompt SHA-256",
];
const stratumLabel = {
  lyrics_candidate: "가사 후보",
  instrumental_candidate: "기악 후보",
  mixed_or_conflicting: "혼합·충돌 후보",
  unknown: "미확인 후보",
};
const rows = data.records.map((record) => [
  record.review_order,
  stratumLabel[record.selection_stratum] || record.selection_stratum,
  record.song_id,
  record.title,
  record.tags,
  record.lyrics_body_candidate.value,
  record.lyrics_body_candidate.confidence,
  record.lyrics_body_candidate.reason,
  record.generation_instruction_mixed.value,
  record.generation_instruction_mixed.confidence,
  record.generation_instruction_mixed.reason,
  record.instrumental_candidate.value,
  record.instrumental_candidate.confidence,
  record.instrumental_candidate.reason,
  record.unjudgeable.value,
  record.unjudgeable.reason,
  record.overall_confidence,
  record.review_status,
  record.conflict_reasons.join("; ") || "없음",
  record.permission_status,
  record.human_verified ? "예" : "아니오",
  record.source_prompt_sha256,
]);
results.getRange("A1:V31").values = [headers, ...rows];
results.getRange("A1:V1").format = { fill: dark, font: { name: font, size: 9, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center", wrapText: true };
results.getRange("A2:V31").format.font = { name: font, size: 9, color: "#20222A" };
results.getRange("A2:V31").format.verticalAlignment = "top";
for (let row = 2; row <= 31; row += 1) {
  const status = rows[row - 2][17];
  results.getRange(`A${row}:V${row}`).format.fill = status === "검토 필요" ? lightRed : (row % 2 === 0 ? lightBlue : "#FFFFFF");
}
results.freezePanes.freezeRows(1);
results.freezePanes.freezeColumns(4);
results.tables.add("A1:V31", true, "AutoReviewTable").style = "TableStyleMedium4";
for (const col of ["A", "F", "G", "I", "J", "L", "M", "O", "Q", "R", "T", "U"]) results.getRange(`${col}:${col}`).format.columnWidth = 14;
results.getRange("B:B").format.columnWidth = 20;
results.getRange("C:C").format.columnWidth = 38;
results.getRange("D:D").format.columnWidth = 28;
results.getRange("E:E").format.columnWidth = 42;
for (const col of ["H", "K", "N", "P", "S"]) results.getRange(`${col}:${col}`).format.columnWidth = 44;
results.getRange("V:V").format.columnWidth = 66;
results.getRange("D2:V31").format.wrapText = true;

method.getRange("A2:B2").values = [["자동 검토 방법", "설명"]];
method.getRange("A3:B16").values = [
  ["대상", "STEP 22에서 고정한 30곡만 분석"],
  ["입력", "SQLite source_prompt를 읽기 전용으로 조회"],
  ["원문 저장", "없음. 구조 수치·판정·근거·SHA-256만 저장"],
  ["가사 후보", "섹션 표식 뒤 충분한 본문 또는 충분한 자연어형 다중행 구조"],
  ["지시문 혼합", "가사 본문 후보와 스타일·BPM·보컬 등 생성 지시 신호 동시 검출"],
  ["기악 후보", "기악·보컬 없음 신호와 가사 본문 미검출"],
  ["검토 필요", "낮은 신뢰, 가사·기악 충돌, 하나 이상의 불확실 판정"],
  ["신뢰 높음", "직접적인 구조 신호와 충분한 본문 또는 명시적 비가사 신호"],
  ["신뢰 보통", "구조 규칙은 충족하지만 사람 확인 없이 확정할 수 없음"],
  ["신뢰 낮음", "근거 부족 또는 규칙 사이 충돌"],
  ["사람 검증", "모든 행 아니오. 자동 결과를 정답으로 기록하지 않음"],
  ["권한", "실제 증빙이 없어 30곡 모두 미확인"],
  ["수동 파일", "가져와 첫 행 입력 존재만 확인했고 저장·변경하지 않음"],
  ["성능 해석", "같은 규칙으로 만든 자동 판정끼리 비교하므로 Precision·Recall을 계산하지 않음"],
];
method.getRange("A2:B2").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center" };
method.getRange("A3:A16").format = { fill: lightPurple, font: { name: font, size: 10, bold: true, color: dark }, verticalAlignment: "top" };
method.getRange("B3:B16").format = { font: { name: font, size: 10, color: "#20222A" }, wrapText: true, verticalAlignment: "top" };
method.getRange("A:A").format.columnWidth = 25;
method.getRange("B:B").format.columnWidth = 92;
method.getRange("A2:B16").format.borders = { preset: "outside", style: "thin", color: line };

summary.tabColor = dark;
results.tabColor = purple;
method.tabColor = "#8D7BC7";
workbook.recalculate();

const summaryInspection = await workbook.inspect({ kind: "table", range: "자동 검토 요약!A1:H20", include: "values,formulas", tableMaxRows: 20, tableMaxCols: 8, maxChars: 10000 });
const errorInspection = await workbook.inspect({ kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options: { useRegex: true, maxResults: 100 }, summary: "final formula error scan" });
console.log(summaryInspection.ndjson);
console.log(errorInspection.ndjson);

await fs.mkdir(outputDir, { recursive: true });
await fs.mkdir(previewDir, { recursive: true });
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outputDir, "step22_auto_review_30.xlsx"));
for (const [sheetName, range, filename] of [
  ["자동 검토 요약", "A1:H20", "summary.png"],
  ["자동 검토 결과", "A1:V12", "results.png"],
  ["방법 및 한계", "A1:B16", "method.png"],
]) {
  const preview = await workbook.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, filename), new Uint8Array(await preview.arrayBuffer()));
}

console.log(JSON.stringify({ manualFirstRowNonblank, output: path.join(outputDir, "step22_auto_review_30.xlsx") }));

