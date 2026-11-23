import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

// The normal project command uses the package name. Codex Desktop's bundled
// runtime can provide an explicit module path without installing a dependency.
const artifactToolModule = process.env.ARTIFACT_TOOL_MODULE
  ? pathToFileURL(process.env.ARTIFACT_TOOL_MODULE).href
  : "@oai/artifact-tool";
const { SpreadsheetFile, Workbook } = await import(artifactToolModule);

const root = process.cwd();
const inputPath = path.join(root, "data", "processed", "lyrics_review", "step22_selection_manifest.json");
const outputDir = path.join(root, "data", "processed", "lyrics_review");
const previewDir = path.join(root, "reports", "step22_review_preview");
const manifest = JSON.parse(await fs.readFile(inputPath, "utf8"));
if (manifest.selected_count !== 30 || manifest.source_prompt_included !== false) {
  throw new Error("Expected a 30-song manifest without source_prompt text");
}

const workbook = Workbook.create();
const summary = workbook.worksheets.add("평가 요약");
const review = workbook.worksheets.add("수동 검토");
const evidence = workbook.worksheets.add("자동 근거");
const guide = workbook.worksheets.add("검토 안내");
for (const sheet of [summary, review, evidence, guide]) sheet.showGridLines = false;

const font = "Arial";
const dark = "#30235F";
const purple = "#6E56CF";
const lightPurple = "#EEE9FF";
const inputFill = "#FFF3C4";
const line = "#D9D4E8";
const muted = "#5F6470";

// Review sheet: one record per row, with human inputs separated from automatic evidence.
const headers = [
  "검토 순번", "선정 층", "song_id", "제목", "태그", "자동 분류", "자동 분류 근거", "source_prompt SHA-256",
  "실제 가사 본문", "생성 지시 혼합", "기악곡", "판단 불가", "권한 확인 상태", "권한 근거 참조", "검토 메모",
  "내용 검토 상태", "권한 검토 상태", "자동 가사 예측", "자동 기악 예측", "자동 혼합 예측",
];
const stratumLabel = {
  lyrics_candidate: "가사 후보",
  instrumental_candidate: "기악 후보",
  mixed_or_conflicting: "혼합·충돌 후보",
  unknown: "미확인 후보",
};
const yn = (value) => value === "yes" ? "예" : "아니오";
const reviewRows = manifest.records.map((row) => [
  row.review_order, stratumLabel[row.selection_stratum], row.song_id, row.title, row.tags,
  row.auto_category, row.auto_reason, row.source_prompt_sha256,
  "", "", "", "", "", "", "", "", "",
  yn(row.auto_lyrics_prediction), yn(row.auto_instrumental_prediction), yn(row.auto_mixed_prediction),
]);
review.getRange("A1:T31").values = [headers, ...reviewRows];
for (let row = 2; row <= 31; row += 1) {
  review.getRange(`P${row}`).formulas = [[`=IF(AND(I${row}<>"",J${row}<>"",K${row}<>"",L${row}<>""),"완료","미완료")`]];
  review.getRange(`Q${row}`).formulas = [[`=IF(M${row}="","미완료",IF(AND(M${row}="확인됨",N${row}=""),"근거 필요","완료"))`]];
}
review.getRange("I2:K31").dataValidation = { rule: { type: "list", values: ["예", "아니오", "불확실"] } };
review.getRange("L2:L31").dataValidation = { rule: { type: "list", values: ["예", "아니오"] } };
review.getRange("M2:M31").dataValidation = { rule: { type: "list", values: ["미확인", "확인됨", "사용 불가", "판단 불가"] } };
review.tables.add("A1:T31", true, "LyricsReviewTable");
review.freezePanes.freezeRows(1);
review.freezePanes.freezeColumns(4);
review.getRange("A1:T31").format.font = { name: font, size: 10, color: "#20222A" };
review.getRange("A1:T1").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center", wrapText: true };
review.getRange("I2:O31").format.fill = inputFill;
review.getRange("D2:G31").format.wrapText = true;
review.getRange("N2:O31").format.wrapText = true;
review.getRange("A1:T31").format.verticalAlignment = "center";
review.getRange("A:A").format.columnWidth = 9;
review.getRange("B:B").format.columnWidth = 14;
review.getRange("C:C").format.columnWidth = 38;
review.getRange("D:D").format.columnWidth = 24;
review.getRange("E:E").format.columnWidth = 34;
review.getRange("F:F").format.columnWidth = 27;
review.getRange("G:G").format.columnWidth = 38;
review.getRange("H:H").format.columnWidth = 66;
review.getRange("I:M").format.columnWidth = 15;
review.getRange("N:N").format.columnWidth = 28;
review.getRange("O:O").format.columnWidth = 32;
review.getRange("P:T").format.columnWidth = 16;
review.getRange("A1:T1").format.rowHeight = 34;

// Automatic evidence stays separate from the human judgments.
const evidenceHeaders = ["검토 순번", "song_id", "창작자", "한국어 후보", "장르 버킷", "선정 하위군", "표식", "문자 수", "줄 수", "본문 줄 수", "본문 토큰 수", "지시 신호 수", "명시적 기악 신호", "길이 구간"];
const evidenceRows = manifest.records.map((row) => [
  row.review_order, row.song_id, row.creator_name, row.ko_candidate ? "예" : "아니오", row.genre_bucket,
  row.selection_subgroup, row.marker_names.join(", ") || "없음", row.prompt_char_count, row.prompt_line_count,
  row.body_line_count, row.body_token_count, row.instruction_hits, row.explicit_instrumental ? "예" : "아니오", row.length_bucket,
]);
evidence.getRange("A1:N31").values = [evidenceHeaders, ...evidenceRows];
evidence.tables.add("A1:N31", true, "AutoEvidenceTable");
evidence.freezePanes.freezeRows(1);
evidence.freezePanes.freezeColumns(2);
evidence.getRange("A1:N31").format.font = { name: font, size: 10, color: "#20222A" };
evidence.getRange("A1:N1").format = { fill: "#514A68", font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center", wrapText: true };
evidence.getRange("A:N").format.autofitColumns();
evidence.getRange("B:B").format.columnWidth = 38;
evidence.getRange("C:C").format.columnWidth = 24;
evidence.getRange("F:G").format.columnWidth = 28;

// Summary and error evaluation. Metrics remain unavailable until a human enters labels.
summary.getRange("A2:H2").merge();
summary.getRange("A2").values = [["STEP 22 가사 데이터 수동 검증 파일럿"]];
summary.getRange("A2:H2").format = { font: { name: font, size: 16, bold: true, color: dark }, verticalAlignment: "center" };
summary.getRange("A4:B10").values = [
  ["항목", "값"], ["선정 곡", 30], ["가사 후보", 10], ["기악 후보", 6], ["혼합·충돌 후보", 8], ["미확인 후보", 6], ["고유 창작자", manifest.unique_creators],
];
summary.getRange("D4:E10").values = [
  ["검토 상태", "값"], ["내용 검토 완료", ""], ["권한 검토 완료", ""], ["권한 확인됨", ""], ["판단 불가", ""], ["한국어 후보", manifest.ko_candidate_count], ["원문 저장", "없음"],
];
summary.getRange("E5").formulas = [[`=COUNTIF('수동 검토'!P2:P31,"완료")`]];
summary.getRange("E6").formulas = [[`=COUNTIF('수동 검토'!Q2:Q31,"완료")`]];
summary.getRange("E7").formulas = [[`=COUNTIF('수동 검토'!M2:M31,"확인됨")`]];
summary.getRange("E8").formulas = [[`=COUNTIF('수동 검토'!L2:L31,"예")`]];

summary.getRange("A13:H13").values = [["평가 대상", "TP", "FP", "FN", "TN", "Precision", "Recall", "평가 가능 행"]];
summary.getRange("A14:A16").values = [["가사 본문"], ["기악곡"], ["생성 지시 혼합"]];
const specs = [
  {row: 14, auto: "R", human: "I"},
  {row: 15, auto: "S", human: "K"},
  {row: 16, auto: "T", human: "J"},
];
for (const spec of specs) {
  const r = spec.row;
  const a = spec.auto;
  const h = spec.human;
  summary.getRange(`B${r}`).formulas = [[`=COUNTIFS('수동 검토'!${a}$2:${a}$31,"예",'수동 검토'!${h}$2:${h}$31,"예",'수동 검토'!L$2:L$31,"아니오")`]];
  summary.getRange(`C${r}`).formulas = [[`=COUNTIFS('수동 검토'!${a}$2:${a}$31,"예",'수동 검토'!${h}$2:${h}$31,"아니오",'수동 검토'!L$2:L$31,"아니오")`]];
  summary.getRange(`D${r}`).formulas = [[`=COUNTIFS('수동 검토'!${a}$2:${a}$31,"아니오",'수동 검토'!${h}$2:${h}$31,"예",'수동 검토'!L$2:L$31,"아니오")`]];
  summary.getRange(`E${r}`).formulas = [[`=COUNTIFS('수동 검토'!${a}$2:${a}$31,"아니오",'수동 검토'!${h}$2:${h}$31,"아니오",'수동 검토'!L$2:L$31,"아니오")`]];
  summary.getRange(`F${r}`).formulas = [[`=IF(B${r}+C${r}=0,"n.a.",B${r}/(B${r}+C${r}))`]];
  summary.getRange(`G${r}`).formulas = [[`=IF(B${r}+D${r}=0,"n.a.",B${r}/(B${r}+D${r}))`]];
  summary.getRange(`H${r}`).formulas = [[`=SUM(B${r}:E${r})`]];
}
summary.getRange("F14:G16").format.numberFormat = "0.0%";

summary.getRange("A19:B24").values = [
  ["200곡 확대 판단", "상태"],
  ["전체 내용 검토 24곡 이상", ""],
  ["각 층 검토율 80% 이상", ""],
  ["가사 Precision·Recall 80% 이상", ""],
  ["분류 확대 권고", ""],
  ["가사 임베딩", "권한 검토와 별도 사용자 승인 필요"],
];
summary.getRange("B20").formulas = [[`=IF(E5>=24,"충족","미충족")`]];
summary.getRange("B21").formulas = [[`=IF(AND(COUNTIFS('수동 검토'!B2:B31,"가사 후보",'수동 검토'!P2:P31,"완료")>=8,COUNTIFS('수동 검토'!B2:B31,"기악 후보",'수동 검토'!P2:P31,"완료")>=5,COUNTIFS('수동 검토'!B2:B31,"혼합·충돌 후보",'수동 검토'!P2:P31,"완료")>=7,COUNTIFS('수동 검토'!B2:B31,"미확인 후보",'수동 검토'!P2:P31,"완료")>=5),"충족","미충족")`]];
summary.getRange("B22").formulas = [[`=IF(AND(ISNUMBER(F14),ISNUMBER(G14),F14>=0.8,G14>=0.8),"충족","미충족")`]];
summary.getRange("B23").formulas = [[`=IF(AND(B20="충족",B21="충족",B22="충족"),"200곡으로 확대 가능","추가 검토 또는 규칙 수정")`]];

for (const range of ["A4:B4", "D4:E4", "A13:H13", "A19:B19"]) {
  summary.getRange(range).format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center" };
}
summary.getRange("A4:H24").format.font = { name: font, size: 10, color: "#20222A" };
summary.getRange("A4:B10").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("D4:E10").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("A13:H16").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("A19:B24").format.borders = { preset: "outside", style: "thin", color: line };
summary.getRange("A:H").format.columnWidth = 16;
summary.getRange("A:A").format.columnWidth = 23;
summary.getRange("B:B").format.columnWidth = 29;
summary.getRange("D:D").format.columnWidth = 22;
summary.getRange("E:E").format.columnWidth = 18;
summary.getRange("A1:H24").format.verticalAlignment = "center";

// Local-only instructions and codebook. No source_prompt text is embedded.
guide.getRange("A2:B2").values = [["STEP 22 검토 안내", "설명"]];
guide.getRange("A3:B18").values = [
  ["원문 확인 명령", "python scripts/step22_show_source_prompt.py --song-id <song_id> --acknowledge-local-only"],
  ["원문 보안", "터미널에서 한 곡씩 확인하고 Git·보고서·공개 API에 복사하지 않습니다."],
  ["실제 가사 본문", "예 / 아니오 / 불확실 중 선택"],
  ["생성 지시 혼합", "가사 본문과 스타일·BPM·보컬 등 생성 지시가 함께 있으면 예"],
  ["기악곡", "원문 구조상 가사 본문 없이 기악 지시만 있으면 예. 음원을 들은 판단이 아닙니다."],
  ["판단 불가", "본문이 너무 짧거나 산문·URL·표식 오류 등으로 판정하기 어려우면 예"],
  ["권한 확인 상태", "미확인 / 확인됨 / 사용 불가 / 판단 불가"],
  ["권한 근거 참조", "확인됨 선택 시 로컬 계약·동의·라이선스 근거의 경로 또는 식별자만 기록"],
  ["검토 메모", "가사 원문을 붙이지 말고 오류 유형만 요약"],
  ["가사 후보", "자동 규칙에서 표식 본문 또는 충분한 다중행 본문을 찾은 곡"],
  ["기악 후보", "기악 신호가 있고 충분한 가사 본문을 찾지 못한 곡"],
  ["혼합·충돌 후보", "본문과 기악 또는 생성 지시 신호가 동시에 나온 곡"],
  ["미확인 후보", "짧은 텍스트·태그형·산문 등 자동 판정이 어려운 곡"],
  ["분류 평가", "판단 불가를 제외한 사람 판정만 TP·FP·FN·TN에 포함"],
  ["200곡 확대", "24곡 이상 완료, 각 층 80% 이상 완료, 가사 precision·recall 80% 이상이면 분류 검토 확대"],
  ["임베딩 진행", "분류 확대와 별개이며 권한 검토와 사용자 승인이 추가로 필요"],
];
guide.getRange("A2:B18").format.font = { name: font, size: 10, color: "#20222A" };
guide.getRange("A2:B2").format = { fill: dark, font: { name: font, size: 10, bold: true, color: "#FFFFFF" }, horizontalAlignment: "center", verticalAlignment: "center" };
guide.getRange("A3:A18").format = { fill: lightPurple, font: { name: font, size: 10, bold: true, color: dark }, verticalAlignment: "top" };
guide.getRange("B3:B18").format.wrapText = true;
guide.getRange("A:A").format.columnWidth = 24;
guide.getRange("B:B").format.columnWidth = 92;
guide.getRange("A2:B18").format.borders = { preset: "outside", style: "thin", color: line };

summary.tabColor = dark;
review.tabColor = purple;
guide.tabColor = "#8D7BC7";
workbook.recalculate();

await fs.mkdir(outputDir, {recursive: true});
await fs.mkdir(previewDir, {recursive: true});
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(path.join(outputDir, "step22_manual_review_30.xlsx"));
for (const [sheetName, range, filename] of [
  ["평가 요약", "A1:H24", "summary.png"],
  ["수동 검토", "A1:T12", "review.png"],
  ["자동 근거", "A1:N12", "evidence.png"],
  ["검토 안내", "A1:B18", "guide.png"],
]) {
  const preview = await workbook.render({sheetName, range, scale: 1, format: "png"});
  await fs.writeFile(path.join(previewDir, filename), new Uint8Array(await preview.arrayBuffer()));
}

const inspection = await workbook.inspect({kind: "table", range: "평가 요약!A1:H24", include: "values,formulas", tableMaxRows: 24, tableMaxCols: 8, maxChars: 12000});
console.log(inspection.ndjson);
