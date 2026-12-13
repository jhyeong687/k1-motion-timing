"use strict";

(() => {
  function revealAnchor() {
    const id = location.hash.slice(1);
    const target = document.getElementById(id);
    if (!target) return;
    let expanded = false;
    for (let node = target; node; node = node.parentElement) {
      if (node instanceof HTMLDetailsElement && !node.open) {
        node.open = true;
        expanded = true;
      }
    }
    if (expanded) target.scrollIntoView({behavior: "instant"});
  }
  revealAnchor();
  window.addEventListener("hashchange", revealAnchor);
  document.querySelectorAll('a[href^="#"]').forEach(a => a.addEventListener("click", () => {
    if (a.hash === location.hash) revealAnchor();
  }));
  document.querySelectorAll("details").forEach(el => el.addEventListener("toggle", () => {
    if (!el.open) el.querySelectorAll("video").forEach(movie => movie.pause());
  }));

  const chooser = document.querySelector(".motion-switch");
  if (!chooser) return;
  const controls = [...chooser.querySelectorAll("button")];
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  const players = controls.map(button => {
    const card = document.getElementById(button.getAttribute("aria-controls"));
    const stage = card.querySelector(".duel");
    const movie = stage.querySelector("video");
    const toggle = stage.querySelector("[data-toggle]");
    const speed = stage.querySelector("select");
    const expand = stage.querySelector("[data-expand]");
    const slider = stage.querySelector("input");
    const clock = stage.querySelector(".clock");
    const bar = stage.querySelector(".transport");
    const marks = card.querySelector(".moments");
    const play = () => movie.play().catch(() => {});
    let pending = null;
    let frame;

    function playback() {
      if (movie.paused) play();
      else movie.pause();
    }
    function showTime() {
      // The source files end with a one-second freeze; keep the experiment clock still.
      const time = Math.min(movie.currentTime, Number(slider.max));
      slider.value = time;
      clock.textContent = '+' + time.toFixed(2) + ' s';
      slider.setAttribute("aria-valuetext", time.toFixed(2) + "초");
    }
    function refresh() {
      showTime();
      if (!movie.paused) frame = requestAnimationFrame(refresh);
    }
    let queued = 0;
    function seek(t) {
      cancelAnimationFrame(queued);
      const wasPlaying = !movie.paused;
      movie.pause();
      if (movie.readyState < 1) {
        pending = t;
        movie.load();
        return;
      }
      const apply = () => {
        movie.currentTime = t;
        showTime();
      };
      // Let WebKit finish suspending playback before requesting a frame.
      if (wasPlaying) queued = requestAnimationFrame(() => { queued = requestAnimationFrame(apply); });
      else apply();
    }
    function ready() {
      if (!Number.isFinite(movie.duration)) return;
      slider.max = Math.max(0, movie.duration - 1 - 1/25).toFixed(2);
      slider.disabled = false;
      movie.playbackRate = Number(speed.value);
      if (pending !== null) {
        seek(pending);
        pending = null;
      }
      showTime();
    }
    movie.addEventListener("loadedmetadata", ready);
    movie.addEventListener("seeked", showTime);
    movie.addEventListener("play", () => {
      toggle.textContent = "일시정지";
      cancelAnimationFrame(frame);
      refresh();
    });
    movie.addEventListener("pause", () => {
      cancelAnimationFrame(frame);
      toggle.textContent = "재생";
      showTime();
    });
    toggle.addEventListener("click", playback);
    movie.addEventListener("click", playback);
    speed.addEventListener("change", () => { movie.playbackRate = Number(speed.value); });
    slider.addEventListener("input", () => seek(Number(slider.value)));
    marks.querySelectorAll("button").forEach(marker => {
      marker.addEventListener("click", () => {
        // The first 25 fps frame at or after the event.
        seek(Math.ceil(Number(marker.dataset.time) * 25) / 25);
      });
    });
    if (document.fullscreenEnabled) {
      expand.addEventListener("click", async () => {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await stage.requestFullscreen();
      });
      document.addEventListener("fullscreenchange", () => {
        expand.setAttribute("aria-label", document.fullscreenElement === stage ? "전체 화면 닫기" : "전체 화면");
      });
    } else if (movie.webkitEnterFullscreen) {
      expand.addEventListener("click", () => movie.webkitEnterFullscreen());
    } else {
      expand.hidden = true;
    }
    slider.disabled = true;
    if (movie.readyState >= 1) ready();
    movie.controls = false;
    movie.preload = "auto";
    stage.classList.add("enhanced");
    bar.hidden = marks.hidden = false;
    movie.addEventListener("error", () => {
      stage.classList.remove("enhanced");
      movie.controls = true;
      bar.hidden = marks.hidden = true;
    });
    return {card, movie, button, play};
  });

  function selectCase(selected, manual) {
    for (const player of players) {
      const active = selected === player;
      if (!active) player.movie.pause();
      player.card.hidden = !active;
      player.button.setAttribute("aria-pressed", String(active));
    }
    if (manual) {
      selected.movie.currentTime = 0;
      selected.play();
    }
  }
  chooser.hidden = false;
  players.forEach(player => player.button.addEventListener("click", () => selectCase(player, true)));
  const initial = players.find(p => '#' + p.card.id === location.hash) || players[0];
  selectCase(initial, false);
  let started = false;
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const player = players.find(p => p.movie === entry.target);
      if (player.card.hidden) continue;
      if (!entry.isIntersecting && !document.fullscreenElement) player.movie.pause();
      if (!started && entry.intersectionRatio >= .5) {
        started = true;
        if (!reduce.matches && player.movie.paused && !player.movie.currentTime) player.play();
      }
    }
  }, {threshold:[0, .5]});
  players.forEach(p => observer.observe(p.movie));
})();

(() => {
  const controls = document.querySelector(".trace-player");
  const film = document.querySelector(".cover-art video");
  const poster = document.querySelector(".cover-art img");
  if (!controls || !film || !film.canPlayType("video/mp4")) return;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  let automatic = !reduce.matches;
  let inView = false;
  let failed = false;
  film.muted = true;
  film.loop = automatic;
  film.defaultPlaybackRate = .5;
  film.playbackRate = .5;
  film.hidden = false;
  poster.hidden = true;
  const timeline = controls.querySelector("input");
  const clock = controls.querySelector(".trace-time");
  const height = controls.querySelector(".trace-height b");
  const cursor = controls.querySelector("line");
  const samples = JSON.parse(controls.dataset.heights);
  const button = controls.querySelector("button");
  function draw(seconds) {
    const tick = Math.min(samples.length - 1, Math.round(seconds * 50));
    const label = '+' + (tick / 50).toFixed(2) + ' s';
    const meters = samples[tick].toFixed(2) + ' m';
    clock.textContent = label;
    height.textContent = meters;
    timeline.value = tick / 50;
    timeline.setAttribute("aria-valuetext", label + ", 골반 높이 " + meters);
    cursor.setAttribute("transform", "translate(" + (tick * 4) + " 0)");
  }
  function state(playing) {
    button.textContent = playing ? "Ⅱ" : "▶";
    button.setAttribute("aria-label", playing ? "표지 영상 일시정지" : "표지 영상 재생");
  }
  let want = null;
  let raf;
  function show() {
    poster.hidden = true;
    film.hidden = false;
    draw(film.currentTime);
  }
  function refresh() {
    draw(film.currentTime);
    if (!film.paused) raf = requestAnimationFrame(refresh);
  }
  film.addEventListener("playing", () => {
    show();
    state(true);
    cancelAnimationFrame(raf);
    refresh();
  });
  film.addEventListener("pause", () => {
    state(false);
    cancelAnimationFrame(raf);
  });
  film.addEventListener("ended", () => {
    film.hidden = true;
    poster.hidden = false;
    state(false);
    draw(.44);
  });
  film.addEventListener("loadedmetadata", () => {
    if (want !== null) film.currentTime = want;
    want = null;
  });
  film.addEventListener("seeked", show);
  film.addEventListener("error", () => {
    failed = true;
    controls.hidden = film.hidden = true;
    poster.hidden = document.querySelector(".cover-caption").hidden = false;
  });
  function playCover() {
    if (failed) return;
    film.playbackRate = .5;
    film.play().catch(() => {
      if (film.paused) state(false);
    });
  }
  function updateCover() {
    if (!inView || document.hidden) {
      film.pause();
    } else if (automatic && film.paused) {
      playCover();
    }
  }
  button.addEventListener("click", () => {
    automatic = film.paused && !reduce.matches;
    if (film.paused) playCover();
    else film.pause();
  });
  timeline.addEventListener("input", () => {
    const t = Number(timeline.value);
    automatic = false;
    film.pause();
    draw(t);
    if (film.readyState) film.currentTime = t;
    else {
      if (want === null) film.load();
      want = t;
    }
  });
  new IntersectionObserver(entries => {
    inView = entries[entries.length - 1].intersectionRatio >= .25;
    updateCover();
  }, {threshold: [0, .25]}).observe(film);
  document.addEventListener("visibilitychange", updateCover);
  reduce.addEventListener("change", () => {
    film.loop = !reduce.matches;
    if (reduce.matches) {
      automatic = false;
      film.pause();
    }
  });
  draw(.44);
  document.querySelector(".cover-caption").hidden = true;
  controls.hidden = false;
})();
