(() => {
  const localPilot = document.querySelector("[data-local-audio-pilot]");
  if (localPilot) {
    const audio = document.querySelector("#local-demo-audio");
    const play = document.querySelector("[data-audio-play]");
    const pause = document.querySelector("[data-audio-pause]");
    const current = document.querySelector("[data-audio-current]");
    const duration = document.querySelector("[data-audio-duration]");
    const progress = document.querySelector("[data-audio-progress]");
    const phase = document.querySelector("[data-audio-phase]");
    const status = document.querySelector("[data-audio-status]");
    const listened = document.querySelector("[data-demo-listened]");
    const ratingField = document.querySelector("[data-demo-rating-field]");
    const ratingButtons = document.querySelectorAll("[data-demo-rating]");
    const saveStatus = document.querySelector("[data-demo-save-status]");
    const stateKey = `ai-music-scout-step13-demo-${localPilot.dataset.demoId}`;

    const formatSeconds = (value) => {
      const safe = Number.isFinite(value) ? Math.max(0, Math.floor(value)) : 0;
      return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, "0")}`;
    };
    const setRatingEnabled = (enabled) => {
      ratingField.disabled = !enabled;
      ratingButtons.forEach((button) => { button.disabled = !enabled; });
    };
    const storeState = (rating = null) => {
      const payload = {
        version: 1,
        demo_id: localPilot.dataset.demoId,
        listened: listened.checked,
        rating,
        completed: listened.checked && rating !== null,
        saved_at: new Date().toISOString(),
        excluded_from_search_metrics: true,
      };
      window.localStorage.setItem(stateKey, JSON.stringify(payload));
      return payload;
    };
    const showRating = (value) => {
      ratingButtons.forEach((button) => {
        const selected = button.dataset.demoRating === String(value);
        button.classList.toggle("selected", selected);
        button.setAttribute("aria-pressed", selected ? "true" : "false");
      });
    };

    let restoredRating = null;
    try {
      const restored = JSON.parse(window.localStorage.getItem(stateKey) || "null");
      if (restored?.demo_id === localPilot.dataset.demoId) {
        listened.checked = restored.listened === true;
        restoredRating = restored.rating ?? null;
        showRating(restoredRating);
        if (restored.completed) saveStatus.textContent = "STEP 13 데모 평가 완료 · 이 브라우저에서 복원했습니다.";
      }
    } catch (_error) {
      window.localStorage.removeItem(stateKey);
    }

    if (audio) {
      audio.autoplay = false;
      audio.addEventListener("loadedmetadata", () => {
        duration.textContent = formatSeconds(audio.duration);
        status.textContent = "재생 준비 완료 · 자동 재생하지 않습니다.";
        play.disabled = false;
        pause.disabled = false;
      });
      audio.addEventListener("play", () => {
        phase.textContent = "재생 중";
        status.textContent = "프로젝트 소유 데모 사운드를 재생 중입니다.";
        listened.disabled = false;
      });
      audio.addEventListener("pause", () => {
        if (!audio.ended) {
          phase.textContent = "일시정지";
          status.textContent = "재생이 일시정지됐습니다.";
        }
      });
      audio.addEventListener("timeupdate", () => {
        current.textContent = formatSeconds(audio.currentTime);
        progress.value = audio.duration ? Math.round((audio.currentTime / audio.duration) * 1000) : 0;
      });
      audio.addEventListener("ended", () => {
        phase.textContent = "재생 종료";
        status.textContent = "20초 테스트 사운드 재생이 끝났습니다. 들어봤음을 확인하고 평가하세요.";
      });
      audio.addEventListener("error", () => {
        phase.textContent = "오류";
        status.textContent = "테스트 오디오를 재생할 수 없습니다. 파일과 브라우저 오디오 설정을 확인해 주세요.";
        play.disabled = true;
        pause.disabled = true;
      });
      play.addEventListener("click", async () => {
        try { await audio.play(); } catch (_error) { status.textContent = "브라우저가 재생을 시작하지 못했습니다. 다시 눌러 주세요."; }
      });
      pause.addEventListener("click", () => audio.pause());
      progress.addEventListener("input", () => {
        if (audio.duration) audio.currentTime = (Number(progress.value) / 1000) * audio.duration;
      });
    }

    listened.disabled = listened.checked ? false : true;
    setRatingEnabled(listened.checked);
    listened.addEventListener("change", () => {
      setRatingEnabled(listened.checked);
      if (!listened.checked) {
        restoredRating = null;
        showRating(null);
      }
      storeState(listened.checked ? restoredRating : null);
      saveStatus.textContent = listened.checked ? "들어봤음을 저장했습니다. 이제 관련성을 평가하세요." : "청취 확인을 해제했습니다.";
    });
    ratingButtons.forEach((button) => {
      button.addEventListener("click", () => {
        if (!listened.checked) return;
        restoredRating = button.dataset.demoRating;
        showRating(restoredRating);
        storeState(restoredRating);
        saveStatus.textContent = "STEP 13 데모 평가 완료 · 검색 품질 지표에는 반영되지 않습니다.";
      });
    });
  }

  const app = document.querySelector("[data-player-pilot]");
  if (!app || app.dataset.active !== "true") return;

  const iframe = document.querySelector("#soundcloud-widget");
  const status = document.querySelector("[data-widget-status]");
  const playButton = document.querySelector("[data-widget-play]");
  const pauseButton = document.querySelector("[data-widget-pause]");
  const position = document.querySelector("[data-widget-position]");
  const progress = document.querySelector("[data-widget-progress]");
  const ratingStatus = document.querySelector("[data-pilot-save-status]");
  const ratingKey = "ai-music-scout-step12-pilot-rating";

  const formatTime = (milliseconds) => {
    const seconds = Math.max(0, Math.floor(milliseconds / 1000));
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  };

  if (!iframe || !window.SC?.Widget) {
    if (status) status.textContent = "공식 Widget API를 불러오지 못했습니다. 원본 링크를 이용해 주세요.";
    return;
  }

  const widget = window.SC.Widget(iframe);
  widget.bind(window.SC.Widget.Events.READY, () => {
    status.textContent = "공식 플레이어가 준비됐습니다. 자동 재생하지 않습니다.";
    playButton.disabled = false;
    pauseButton.disabled = false;
  });
  widget.bind(window.SC.Widget.Events.ERROR, () => {
    status.textContent = "곡을 불러올 수 없습니다. 삭제·비공개·지역 제한 또는 임베드 설정을 확인해 주세요.";
    playButton.disabled = true;
    pauseButton.disabled = true;
  });
  widget.bind(window.SC.Widget.Events.PLAY, () => {
    status.textContent = "재생 중 · 사용자가 직접 시작했습니다.";
  });
  widget.bind(window.SC.Widget.Events.PAUSE, () => {
    status.textContent = "일시정지됨";
  });
  widget.bind(window.SC.Widget.Events.PLAY_PROGRESS, (event) => {
    position.textContent = formatTime(event.currentPosition || 0);
    progress.style.width = `${Math.min(100, Math.max(0, (event.relativePosition || 0) * 100))}%`;
  });
  playButton.addEventListener("click", () => widget.play());
  pauseButton.addEventListener("click", () => widget.pause());

  const restoreRating = window.localStorage.getItem(ratingKey);
  document.querySelectorAll("[data-pilot-rating]").forEach((button) => {
    const selected = button.dataset.pilotRating === restoreRating;
    button.classList.toggle("selected", selected);
    button.setAttribute("aria-pressed", selected ? "true" : "false");
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-pilot-rating]").forEach((candidate) => {
        const active = candidate === button;
        candidate.classList.toggle("selected", active);
        candidate.setAttribute("aria-pressed", active ? "true" : "false");
      });
      window.localStorage.setItem(ratingKey, button.dataset.pilotRating);
      ratingStatus.textContent = "STEP 12 파일럿 평가를 이 브라우저에 저장했습니다.";
    });
  });
})();
