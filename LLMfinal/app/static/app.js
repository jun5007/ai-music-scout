(() => {
  const form = document.querySelector("[data-search-form]");
  const searchInput = document.querySelector("[data-testid='search-input']");
  const searchButton = form?.querySelector("[data-testid='search-submit']");
  const searchButtonLabel = form?.querySelector("[data-search-button-label]");
  const searchStatus = document.querySelector("[data-search-status]");
  const searchStatusTitle = searchStatus?.querySelector("[data-search-status-title]");
  const searchStatusDetail = searchStatus?.querySelector("[data-search-status-detail]");
  const originalButtonLabel = searchButtonLabel?.textContent || "음악 찾기";
  let searchSubmitting = false;

  form?.addEventListener("submit", (event) => {
    if (searchSubmitting) {
      event.preventDefault();
      return;
    }
    searchSubmitting = true;
    form.classList.add("is-loading");
    form.setAttribute("aria-busy", "true");
    if (searchButton) searchButton.disabled = true;
    if (searchButtonLabel) searchButtonLabel.textContent = "검색 중";
    if (searchStatus) {
      searchStatus.hidden = false;
      searchStatus.dataset.state = "searching";
    }
    if (searchStatusTitle) searchStatusTitle.textContent = "검색 중";
    if (searchStatusDetail) searchStatusDetail.textContent = "조건에 맞는 음악을 찾고 있습니다. 중복 요청은 잠시 막습니다.";
  });

  window.addEventListener("pageshow", (event) => {
    if (!event.persisted || !form) return;
    searchSubmitting = false;
    form.classList.remove("is-loading");
    form.removeAttribute("aria-busy");
    if (searchButton) searchButton.disabled = false;
    if (searchButtonLabel) searchButtonLabel.textContent = originalButtonLabel;
    if (searchStatus) searchStatus.dataset.state = searchStatus.dataset.serverState || "idle";
  });

  document.addEventListener("keydown", (event) => {
    const target = event.target;
    const isTyping = target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement;
    if (event.key === "/" && !isTyping) {
      event.preventDefault();
      searchInput?.focus();
    }
  });

  const evaluationApp = document.querySelector("[data-evaluation-app]");
  if (!evaluationApp) return;

  const queryId = evaluationApp.dataset.queryId;
  const draftKey = queryId ? `ai-music-scout-evaluation-draft:${queryId}` : null;
  const saveStatus = evaluationApp.querySelector("[data-save-status]");

  const collectDraft = () => {
    const judgments = {};
    const listening = {};
    evaluationApp.querySelectorAll("[data-rating-card]").forEach((card) => {
      const value = card.dataset.currentRating;
      if (value) judgments[card.dataset.songId] = value;
      if (card.dataset.listeningDirty === "true") {
        const listened = card.querySelector("[data-listened-checkbox]")?.checked === true;
        const unavailable = card.querySelector("[data-unavailable-checkbox]")?.checked === true;
        listening[card.dataset.songId] = {
          listened,
          playback_status: unavailable ? "unavailable" : (listened ? "playable" : "not_reported"),
        };
      }
    });
    return { judgments, listening };
  };

  const persistDraft = () => {
    if (!draftKey) return;
    window.sessionStorage.setItem(draftKey, JSON.stringify(collectDraft()));
  };

  if (draftKey) {
    try {
      const draft = JSON.parse(window.sessionStorage.getItem(draftKey) || "null");
      if (draft) {
        evaluationApp.querySelectorAll("[data-rating-card]").forEach((card) => {
          const rating = draft.judgments?.[card.dataset.songId];
          if (rating !== undefined) {
            card.dataset.currentRating = String(rating);
            card.querySelectorAll("[data-rating-value]").forEach((button) => {
              const selected = button.dataset.ratingValue === String(rating);
              button.classList.toggle("selected", selected);
              button.setAttribute("aria-pressed", selected ? "true" : "false");
            });
          }
          const listening = draft.listening?.[card.dataset.songId];
          if (listening) {
            const listenedBox = card.querySelector("[data-listened-checkbox]");
            const unavailableBox = card.querySelector("[data-unavailable-checkbox]");
            if (listenedBox) listenedBox.checked = listening.listened === true;
            if (unavailableBox) unavailableBox.checked = listening.playback_status === "unavailable";
            card.dataset.listeningDirty = "true";
          }
        });
        saveStatus.textContent = "이 탭에 남아 있던 선택을 복원했습니다. 저장 전 내용을 확인해 주세요.";
      }
    } catch (error) {
      window.sessionStorage.removeItem(draftKey);
    }
  }

  evaluationApp.querySelectorAll("[data-rating-card]").forEach((card) => {
    card.querySelectorAll("[data-rating-value]").forEach((button) => {
      button.addEventListener("click", () => {
        card.querySelectorAll("[data-rating-value]").forEach((candidate) => {
          const selected = candidate === button;
          candidate.classList.toggle("selected", selected);
          candidate.setAttribute("aria-pressed", selected ? "true" : "false");
        });
        card.dataset.currentRating = button.dataset.ratingValue;
        persistDraft();
      });
    });

    const listenedBox = card.querySelector("[data-listened-checkbox]");
    const unavailableBox = card.querySelector("[data-unavailable-checkbox]");
    listenedBox?.addEventListener("change", () => {
      if (listenedBox.checked && unavailableBox) unavailableBox.checked = false;
      card.dataset.listeningDirty = "true";
      persistDraft();
    });
    unavailableBox?.addEventListener("change", () => {
      if (unavailableBox.checked && listenedBox) listenedBox.checked = false;
      card.dataset.listeningDirty = "true";
      persistDraft();
    });
    card.querySelector("[data-listen-link]")?.addEventListener("click", () => {
      saveStatus.textContent = "Suno 새 탭에서 20~30초 들은 뒤 돌아와 ‘들어봤음’을 직접 체크해 주세요.";
      persistDraft();
    });
  });

  const saveButton = evaluationApp.querySelector("[data-save-evaluation]");
  saveButton?.addEventListener("click", async () => {
    const draft = collectDraft();
    const judgments = Object.fromEntries(
      Object.entries(draft.judgments).map(([songId, value]) => [
        songId,
        value === "unjudgeable" ? value : Number(value),
      ]),
    );
    if (!Object.keys(judgments).length && !Object.keys(draft.listening).length) {
      saveStatus.textContent = "최소 한 곡의 점수나 청취 상태를 입력한 뒤 저장해 주세요.";
      return;
    }
    saveButton.disabled = true;
    saveStatus.textContent = "이 기기에 저장하는 중입니다…";
    try {
      const response = await fetch("/api/evaluation/ratings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query_id: queryId, judgments, listening: draft.listening }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      if (draftKey) window.sessionStorage.removeItem(draftKey);
      saveStatus.textContent = "저장했습니다. 다음 질의로 이동합니다.";
      window.setTimeout(() => window.location.assign(evaluationApp.dataset.nextUrl), 450);
    } catch (error) {
      saveButton.disabled = false;
      saveStatus.textContent = "저장하지 못했습니다. 로컬 서버 상태를 확인해 주세요.";
    }
  });
})();
