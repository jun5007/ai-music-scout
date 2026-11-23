import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const artifactToolModule = process.env.ARTIFACT_TOOL_MODULE
  ? pathToFileURL(process.env.ARTIFACT_TOOL_MODULE).href
  : "@oai/artifact-tool";
const { FileBlob, SpreadsheetFile } = await import(artifactToolModule);

const root = process.cwd();
const workbookPath = process.argv[2] || path.join(root, "outputs", "step23_search_evaluation", "step23_relevance_evaluation.xlsx");
const resultsPath = path.join(root, "data", "processed", "step23_evaluation", "step23_ab_results.json");
const outputPath = path.join(root, "data", "processed", "step23_evaluation", "step23_ratings.json");
const results = JSON.parse(await fs.readFile(resultsPath, "utf8"));
const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(workbookPath));
const sheet = workbook.worksheets.getItem("관련도 평가");
const rows = sheet.getRange("A2:H1000").values;
const valid = new Set([0, 1, 2, 3, "0", "1", "2", "3", "판단 불가"]);
const judgments = {};
let rated = 0;
for (const row of rows) {
  const queryId = row[0] == null ? "" : String(row[0]).trim();
  const songId = row[4] == null ? "" : String(row[4]).trim();
  const value = row[7];
  if (!queryId && !songId) continue;
  if (!queryId || !songId) throw new Error("평가 행의 query_id 또는 song_id가 비었습니다.");
  if (value == null || String(value).trim() === "") continue;
  if (!valid.has(value)) throw new Error(`허용되지 않은 평가값: ${queryId}/${songId}`);
  judgments[queryId] ||= {};
  if (Object.hasOwn(judgments[queryId], songId)) throw new Error(`중복 평가 행: ${queryId}/${songId}`);
  judgments[queryId][songId] = value === "판단 불가" ? "unjudgeable" : Number(value);
  rated += 1;
}
const output = {
  schema_version: 1,
  evaluation_id: results.evaluation_id,
  valid_values: [0, 1, 2, 3, "unjudgeable"],
  judgments,
};
await fs.writeFile(outputPath, JSON.stringify(output, null, 2) + "\n", "utf8");
console.log(JSON.stringify({ rated, output: outputPath }));

