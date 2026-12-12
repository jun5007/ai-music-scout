(() => {
  "use strict";
  const form = document.querySelector("#recommend-form");
  if (!form) return;
  const input = document.querySelector("#preference");
  const count = document.querySelector("#preference-count");
  const progress = document.querySelector("#recommend-progress");
  const errorBox = document.querySelector("#recommend-error");
  const profileSection = document.querySelector("#profile-section");
  const profileGrid = document.querySelector("#profile-grid");
  const resultsSection = document.querySelector("#recommend-results");
  const resultGrid = document.querySelector("#recommend-grid");
  const meta = document.querySelector("#recommend-meta");
  const submit = form.querySelector("button[type='submit']");
  const stateBox = document.querySelector("#recommend-state");
  const stateLabel = document.querySelector("#recommend-state-label");
  const unavailableBox = document.querySelector("#recommend-unavailable");
  const unavailableDetail = document.querySelector("#recommend-unavailable-detail");
  let modelAvailable = form.dataset.modelAvailable === "true";
  let currentState = modelAvailable ? "idle" : "model-unavailable";

  const escapeHtml = (value) => String(value ?? "").replace(/[&<>'"]/g, (char) => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[char]));
  const labels = {
    preferred_genres: "선호 장르", preferred_moods: "선호 분위기",
    preferred_instruments: "선호 악기", preferred_vocals: "선호 보컬",
    listening_contexts: "청취 상황",
    excluded_genres: "제외 장르", excluded_moods: "제외 분위기",
    excluded_vocals: "제외 보컬", excluded_lyrics: "제외 가사 조건",
    optional_conditions: "허용·선택 조건", disliked_elements: "비선호 요소",
    unknown_information: "원문에서 알 수 없음"
  };
  const updateCount = () => { count.textContent = input.value.length; };
  input.addEventListener("input", updateCount);

  const stateLabels = {
    "model-unavailable": "모델 없음",
    idle: "입력 대기",
    analyzing: "분석 중",
    complete: "완료",
    error: "오류",
  };
  const setState = (state) => {
    currentState = state;
    stateBox.dataset.state = state;
    stateLabel.textContent = stateLabels[state] || state;
    progress.hidden = state !== "analyzing";
    if (state !== "error") errorBox.hidden = true;
  };
  const setAvailability = (available, message = "") => {
    modelAvailable = available === true;
    form.dataset.modelAvailable = modelAvailable ? "true" : "false";
    unavailableBox.hidden = modelAvailable;
    submit.disabled = !modelAvailable || currentState === "analyzing";
    submit.setAttribute("aria-disabled", submit.disabled ? "true" : "false");
    if (!modelAvailable) {
      unavailableDetail.textContent = message || "로컬 LLM 서버를 시작하면 사용할 수 있습니다. 기존 일반 검색과 AI 의미 검색은 정상 작동합니다.";
      setState("model-unavailable");
    } else if (currentState === "model-unavailable") {
      setState("idle");
    }
  };
  const refreshAvailability = async () => {
    try {
      const response = await fetch("/api/recommendations/status", {cache: "no-store"});
      const status = await response.json();
      const message = status?.llm?.message || "";
      setAvailability(response.ok && status.available === true, message);
      return response.ok && status.available === true;
    } catch (error) {
      setAvailability(false, "로컬 추천 상태를 확인하지 못했습니다. 일반 검색과 AI 의미 검색은 계속 사용할 수 있습니다.");
      return false;
    }
  };

  document.querySelectorAll("[data-example]").forEach((button) => button.addEventListener("click", () => {
    input.value = button.dataset.example;
    updateCount();
    input.focus();
  }));

  const renderProfile = (profile) => {
    profileGrid.innerHTML = Object.entries(labels).map(([key, label]) => {
      const values = profile[key] || [];
      const chips = values.length ? values.map((value) => `<span>${escapeHtml(value)}</span>`).join("") : "<em>없음</em>";
      const negative = key === "disliked_elements" || key.startsWith("excluded_");
      return `<article class="profile-card ${negative ? "negative" : ""}"><h3>${label}</h3><div>${chips}</div></article>`;
    }).join("");
  };

  const renderSongs = (songs) => {
    resultGrid.innerHTML = songs.map((song) => {
      const tags = (song.tags || []).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
      const evidenceDetails = Array.isArray(song.evidence_details) ? song.evidence_details : [];
      const evidence = evidenceDetails.length
        ? evidenceDetails.map((item) => `<b>${escapeHtml(item.term)} (${item.source_type === "title" ? "제목" : "태그"})</b>`).join("")
        : (song.evidence_terms || []).map((term) => `<b>${escapeHtml(term)}</b>`).join("");
      const songId = encodeURIComponent(String(song.song_id || ""));
      const reasonIsFallback = song.recommendation_reason_source === "metadata_fallback";
      const reasonLabel = reasonIsFallback ? "메타데이터 안전 설명" : "AI 추천 이유";
      const evidenceText = evidence || "확인 가능한 제목·태그 없음";
      return `<article class="song-card recommendation-card" data-song-id="${escapeHtml(song.song_id)}">
        <div class="cover" style="--hue:${Number(song.art_hue) || 220};--hue-2:${Number(song.art_hue_secondary) || 276}">
          <div class="cover-grid" aria-hidden="true"></div><span class="cover-initial" aria-hidden="true">${escapeHtml(song.initial)}</span>
          <span class="recommend-rank">#${song.recommendation_rank}</span>
        </div>
        <div class="card-body"><div class="card-title-row"><div><h3>${escapeHtml(song.title)}</h3><p>${escapeHtml(song.creator_name)}</p></div><span class="permission-dot" title="권한 미확인"></span></div>
          <div class="tag-list">${tags}</div>
          <div class="ai-reason" data-reason-source="${reasonIsFallback ? "metadata_fallback" : "qwen"}"><span>${reasonLabel}</span><p>${escapeHtml(song.recommendation_reason)}</p><div class="reason-evidence">프로그램 검증 근거 ${evidenceText}</div></div>
          <div class="metrics"><div><span>재생</span><strong>${escapeHtml(song.play_range)}</strong></div><div><span>좋아요</span><strong>${escapeHtml(song.upvote_range)}</strong></div></div>
          <a class="suno-link" href="${escapeHtml(song.suno_url)}" target="_blank" rel="noopener noreferrer"><span>Suno에서 듣기</span><span aria-hidden="true">↗</span></a>
          <nav class="song-service-actions" aria-label="추천 곡 활용"><a href="/mentors?song_id=${songId}">AI 멘토 분석</a><a href="/dance?song_id=${songId}">안무 만들기</a></nav>
        </div></article>`;
    }).join("");
  };

  const showError = (message) => {
    errorBox.innerHTML = `<span aria-hidden="true">!</span><div><strong>추천을 완료하지 못했습니다.</strong><p>${escapeHtml(message)}</p><a href="/?mode=ai">AI 의미 검색 계속 사용하기 →</a></div>`;
    errorBox.hidden = false;
    setState("error");
    errorBox.hidden = false;
  };

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (currentState === "analyzing") return;
    const availableNow = await refreshAvailability();
    if (!availableNow) return;
    profileSection.hidden = true;
    resultsSection.hidden = true;
    setState("analyzing");
    submit.disabled = true;
    submit.setAttribute("aria-disabled", "true");
    try {
      const response = await fetch("/api/recommendations", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({preference: input.value, limit: 8})});
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "서버 응답을 확인할 수 없습니다.");
      renderProfile(payload.profile);
      renderSongs(payload.songs);
      const fallbackCount = Number(payload.explanation_status?.fallback_count || 0);
      const fallbackNotice = fallbackCount ? ` · 안전 설명 ${fallbackCount}곡` : "";
      const excludedCount = Number(payload.constraint_status?.hard_conflict_candidates_excluded || 0);
      const exclusionNotice = excludedCount ? ` · 제외 조건 충돌 ${excludedCount}곡 제외` : "";
      const shortfallNotice = payload.constraint_status?.result_shortfall ? " · 조건을 지키기 위해 결과 수가 줄었습니다" : "";
      meta.textContent = `${payload.sample_size.toLocaleString("ko-KR")}곡 실험 표본 · 총 ${(payload.timing_ms.total / 1000).toFixed(1)}초 · ${payload.songs.length}곡${fallbackNotice}${exclusionNotice}${shortfallNotice}`;
      profileSection.hidden = false;
      resultsSection.hidden = false;
      setState("complete");
      profileSection.scrollIntoView({behavior:"smooth", block:"start"});
    } catch (error) {
      showError(error.message || "알 수 없는 오류가 발생했습니다.");
    } finally {
      if (currentState === "analyzing") setState("idle");
      submit.disabled = !modelAvailable;
      submit.setAttribute("aria-disabled", submit.disabled ? "true" : "false");
    }
  });
  document.querySelector("#edit-preference").addEventListener("click", () => input.focus());
  document.querySelector("#recommend-again").addEventListener("click", () => form.requestSubmit());
  window.addEventListener("focus", refreshAvailability);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") refreshAvailability();
  });
  window.setInterval(refreshAvailability, 15000);
  setAvailability(modelAvailable);
  updateCount();
})();
