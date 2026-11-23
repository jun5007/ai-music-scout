"use strict";

const page = document.body.dataset.studioPage;
const statusNode = document.querySelector("#tool-status");
const resultNode = document.querySelector("#tool-results");

function localId(key) {
  let value = localStorage.getItem(key);
  if (!value) {
    value = crypto.randomUUID();
    localStorage.setItem(key, value);
  }
  return value;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || "요청을 처리하지 못했습니다.");
  return body;
}

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function selectedSongId(form) {
  const songId = String(new FormData(form).get("song_id") || "").trim();
  if (!songId) statusNode.textContent = "먼저 음악을 검색해 선택해 주세요.";
  return songId;
}

if (page === "charts") {
  document.querySelector("#rating-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const songId = selectedSongId(event.currentTarget);
    if (!songId) return;
    try {
      await postJson("/api/community/ratings", {
        song_id: songId, score: Number(data.get("score")),
        rater_id: localId("ai-music-scout-community-rater"),
      });
      statusNode.textContent = "평점을 저장했습니다. 차트를 갱신합니다.";
      window.setTimeout(() => window.location.reload(), 500);
    } catch (error) { statusNode.textContent = error.message; }
  });
}

if (page === "battle") {
  document.querySelectorAll(".battle-vote").forEach((button) => button.addEventListener("click", async () => {
    const battleId = document.querySelector(".battle-grid").dataset.battleId;
    try {
      const body = await postJson("/api/battle/vote", {
        battle_id: battleId, choice: button.dataset.choice,
        voter_id: localId("ai-music-scout-battle-voter"),
        reason: document.querySelector("#battle-reason")?.value || "",
      });
      statusNode.textContent = "투표가 저장되었습니다. 정체와 로컬 집계를 공개합니다.";
      const target = document.querySelector("#battle-results");
      target.replaceChildren(
        element("strong", `A ${body.counts.A}표 · B ${body.counts.B}표 · 총 ${body.total}표`),
        element("p", body.tracks.map((track) => `${track.side}: ${track.label}`).join(" / ")),
      );
      document.querySelectorAll(".battle-vote").forEach((item) => { item.disabled = true; });
    } catch (error) { statusNode.textContent = error.message; }
  }));
}

if (page === "mentors") {
  document.querySelector("#mentor-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const songId = selectedSongId(event.currentTarget);
    if (!songId) return;
    try {
      const body = await postJson("/api/mentors/analyze", {song_id: songId});
      resultNode.replaceChildren();
      body.results.forEach((result) => {
        const card = element("article", "", "studio-panel mentor-card");
        card.append(element("h2", result.display_name), element("p", result.summary));
        result.evidence.forEach((evidence) => card.append(element("p", `${evidence.criterion}: ${evidence.assessment}`)));
        card.append(element("p", `공식 목록의 사람 비교 후보: ${result.reference_candidates.map((item) => item.title).join(", ")}`));
        card.append(element("small", result.limitations.join(" · ")));
        resultNode.append(card);
      });
      statusNode.textContent = `${body.song.title}의 제목·태그 근거만 비교했습니다.`;
    } catch (error) { statusNode.textContent = error.message; }
  });
}

if (page === "dance") {
  document.querySelector("#dance-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const songId = selectedSongId(event.currentTarget);
    if (!songId) return;
    try {
      const body = await postJson("/api/dance/plan", {
        song_id: songId,
        style: data.get("style"),
        difficulty: data.get("difficulty"),
        analysis_mode: data.get("analysis_mode"),
      });
      resultNode.replaceChildren();
      body.plan.steps.forEach((step) => {
        const card = element("article", "", "studio-panel dance-step");
        card.append(element("b", String(step.count)), element("h3", step.move_name), element("p", step.instruction), element("small", step.safety_note));
        resultNode.append(card);
      });
      const vlmPanel = document.querySelector("#vlm-result");
      if (body.vlm_analysis) {
        vlmPanel.hidden = false;
        document.querySelector("#vlm-mode").textContent = "Mock VLM · 실제 모델 아님";
        document.querySelector("#vlm-description").textContent = body.vlm_analysis.movement_description;
        document.querySelector("#vlm-parts").textContent = body.vlm_analysis.body_parts.join(", ");
        document.querySelector("#vlm-direction").textContent = body.vlm_analysis.movement_direction;
        document.querySelector("#vlm-evidence").textContent = body.vlm_analysis.evidence_type;
      } else {
        vlmPanel.hidden = true;
      }
      const songMeta = document.querySelector("#dance-song-meta");
      songMeta.hidden = false;
      songMeta.textContent = `곡: ${body.song.title} · 창작자: ${body.song.creator_name} · 태그/분위기 단서: ${(body.song.tags || []).join(", ") || "미확인"}`;
      statusNode.textContent = `${body.song.title}: ${body.plan.analysis_mode} 기반 8카운트 초안. BPM·비트 동기화는 미확인입니다.`;
    } catch (error) { statusNode.textContent = error.message; }
  });
}

if (page === "my-music") {
  const raterId = localStorage.getItem("ai-music-scout-community-rater");
  if (!raterId) {
    statusNode.textContent = "이 브라우저에 저장된 곡 품질 평점이 없습니다.";
  } else {
    fetch(`/api/community/my-ratings?rater_id=${encodeURIComponent(raterId)}`)
      .then((response) => response.json())
      .then((body) => {
        resultNode.replaceChildren();
        if (!body.ratings?.length) resultNode.append(element("p", "저장된 곡 품질 평점이 없습니다."));
        body.ratings?.forEach((item) => resultNode.append(element("p", `${item.song.title} · ${item.score}/5`)));
      })
      .catch(() => { statusNode.textContent = "로컬 평점을 불러오지 못했습니다."; });
  }
}
