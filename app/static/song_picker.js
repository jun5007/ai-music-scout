"use strict";
document.querySelectorAll("[data-song-picker]").forEach((picker) => {
  const queryInput = picker.querySelector("[data-song-picker-query]");
  const searchButton = picker.querySelector("[data-song-picker-search]");
  const status = picker.querySelector("[data-song-picker-status]");
  const results = picker.querySelector("[data-song-picker-results]");
  const selectedPanel = picker.querySelector("[data-selected-song]");
  const valueInput = picker.querySelector("[data-song-picker-value]");
  const changeButton = picker.querySelector("[data-song-picker-change]");
  const submitButton = picker.closest("form")?.querySelector("[data-requires-song]");
  let controller = null;
  const setSubmitState = () => { if (submitButton) submitButton.disabled = !valueInput.value; };
  const updateUrl = (songId) => { const url = new URL(window.location.href); if (songId) url.searchParams.set("song_id", songId); else url.searchParams.delete("song_id"); window.history.replaceState({}, "", url); };
  const setSelected = (song) => {
    valueInput.value = song.song_id;
    selectedPanel.querySelector("[data-selected-title]").textContent = song.title || "제목 없음";
    selectedPanel.querySelector("[data-selected-creator]").textContent = song.creator_name || song.creator_handle || "창작자 미확인";
    selectedPanel.querySelector("[data-selected-tags]").textContent = song.tags?.length ? song.tags.join(", ") : "태그 미확인";
    selectedPanel.querySelectorAll("[data-song-action]").forEach((link) => { link.href = `/${link.dataset.songAction}?song_id=${encodeURIComponent(song.song_id)}`; });
    selectedPanel.hidden = false; results.hidden = true; results.replaceChildren();
    status.textContent = `‘${song.title || "제목 없음"}’을 선택했습니다.`;
    updateUrl(song.song_id); setSubmitState();
  };
  const clearSelected = () => { valueInput.value = ""; selectedPanel.hidden = true; updateUrl(""); setSubmitState(); status.textContent = "새 곡을 검색해 선택해 주세요."; queryInput.focus(); };
  const resultButton = (song) => {
    const button = document.createElement("button"); button.type = "button"; button.className = "song-picker-result"; button.setAttribute("role", "option");
    const title = document.createElement("strong"); title.textContent = song.title || "제목 없음";
    const creator = document.createElement("span"); creator.textContent = song.creator_name || song.creator_handle || "창작자 미확인";
    const tags = document.createElement("small"); tags.textContent = song.tags?.length ? song.tags.join(", ") : "태그 미확인";
    button.append(title, creator, tags); button.addEventListener("click", () => setSelected(song)); return button;
  };
  const search = async () => {
    const query = queryInput.value.trim().replace(/\s+/g, " ");
    if (query.length < 2) { status.textContent = "검색어를 두 글자 이상 입력해 주세요."; results.hidden = true; return; }
    controller?.abort(); controller = new AbortController(); searchButton.disabled = true; queryInput.setAttribute("aria-busy", "true"); status.textContent = "음악을 검색하고 있어요…"; results.hidden = true;
    try {
      const response = await fetch(`/api/song-selection/search?q=${encodeURIComponent(query)}&limit=8`, {signal: controller.signal});
      const body = await response.json(); if (!response.ok) throw new Error(body.detail || "검색하지 못했습니다."); results.replaceChildren();
      if (!body.songs.length) { status.textContent = "검색 결과가 없습니다. 다른 제목이나 태그를 입력해 보세요."; return; }
      body.songs.forEach((song) => results.append(resultButton(song))); results.hidden = false; status.textContent = `${body.songs.length}곡을 찾았습니다. 사용할 곡을 선택해 주세요.`; results.querySelector("button")?.focus();
    } catch (error) { if (error.name !== "AbortError") status.textContent = error.message || "검색 중 오류가 발생했습니다."; }
    finally { searchButton.disabled = false; queryInput.removeAttribute("aria-busy"); }
  };
  searchButton.addEventListener("click", search);
  queryInput.addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); search(); } });
  changeButton.addEventListener("click", clearSelected); setSubmitState();
});
