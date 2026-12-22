(function () {
  "use strict";

  const STORE_KEY = "jarvis.desktop.v1";
  const brain = window.JarvisBrain;

  const els = {
    log: document.getElementById("log"),
    form: document.getElementById("composer"),
    input: document.getElementById("input"),
    mic: document.getElementById("mic-btn"),
    wake: document.getElementById("wake-btn"),
    speak: document.getElementById("speak-btn"),
    install: document.getElementById("install-btn"),
    reactor: document.getElementById("reactor"),
    mode: document.getElementById("mode-label"),
    heard: document.getElementById("heard"),
    clock: document.getElementById("clock"),
    link: document.getElementById("link-state"),
    facts: document.getElementById("stat-facts"),
    notes: document.getElementById("stat-notes"),
    reminders: document.getElementById("stat-reminders"),
    model: document.getElementById("stat-model"),
  };

  let state = loadState();
  let speakOn = true;
  let wakeOn = false;
  let listening = false;
  let recognition = null;
  let deferredInstall = null;
  let ollamaModel = "";
  let busy = false;

  function loadState() {
    try {
      return brain.cloneState(JSON.parse(localStorage.getItem(STORE_KEY) || "null"));
    } catch (err) {
      return brain.emptyState();
    }
  }

  function saveState() {
    localStorage.setItem(STORE_KEY, JSON.stringify(state));
    refreshStats();
  }

  function refreshStats() {
    els.facts.textContent = state.facts.length + (state.facts.length === 1 ? " fact" : " facts");
    els.notes.textContent = String(state.notes.length);
    const open = state.reminders.filter((r) => !r.done).length;
    els.reminders.textContent = open + " open";
  }

  function setMode(label, klass) {
    els.mode.textContent = label;
    els.reactor.classList.remove("listening", "speaking");
    if (klass) els.reactor.classList.add(klass);
  }

  function addBubble(role, text) {
    const bubble = document.createElement("article");
    bubble.className = "bubble " + role;
    const who = document.createElement("span");
    who.className = "who";
    who.textContent = role === "user" ? "You" : "JARVIS";
    const body = document.createElement("div");
    body.textContent = text;
    bubble.appendChild(who);
    bubble.appendChild(body);
    els.log.appendChild(bubble);
    els.log.scrollTop = els.log.scrollHeight;
  }

  function pickVoice() {
    const voices = window.speechSynthesis ? speechSynthesis.getVoices() : [];
    const preferred = voices.find((v) => /en-GB/i.test(v.lang) && /male|george|ryan|thomas|daniel/i.test(v.name))
      || voices.find((v) => /en-GB/i.test(v.lang))
      || voices.find((v) => /^en/i.test(v.lang));
    return preferred || null;
  }

  function speak(text) {
    if (!speakOn || !window.speechSynthesis) {
      if (!listening) setMode(wakeOn ? "Listening for Jarvis" : "Standing by");
      return Promise.resolve();
    }
    speechSynthesis.cancel();
    return new Promise((resolve) => {
      const utter = new SpeechSynthesisUtterance(text);
      const voice = pickVoice();
      if (voice) utter.voice = voice;
      utter.rate = 0.96;
      utter.pitch = 0.9;
      setMode("Speaking", "speaking");
      const timer = setTimeout(resolve, Math.min(15000, 1200 + text.length * 70));
      const finish = () => {
        clearTimeout(timer);
        resolve();
      };
      utter.onend = finish;
      utter.onerror = finish;
      speechSynthesis.speak(utter);
    }).then(() => {
      if (!listening) setMode(wakeOn ? "Listening for Jarvis" : "Standing by");
    });
  }

  function safeUrl(url) {
    try {
      const parsed = new URL(url, window.location.href);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") return parsed.href;
    } catch (err) {
      return null;
    }
    return null;
  }

  async function handleAction(action) {
    if (!action) return null;
    if (action.type === "open") {
      const href = safeUrl(action.url);
      if (href) window.open(href, "_blank", "noopener,noreferrer");
      return null;
    }
    if (action.type === "sleep") {
      wakeOn = false;
      els.wake.setAttribute("aria-pressed", "false");
      stopRecognition();
      return null;
    }
    if (action.type === "weather") {
      return fetchWeather();
    }
    return null;
  }

  function fetchWeather() {
    if (!navigator.geolocation) {
      return Promise.resolve("This browser cannot share a location, so I cannot check the weather.");
    }
    return new Promise((resolve) => {
      navigator.geolocation.getCurrentPosition(
        async (pos) => {
          try {
            const url =
              "https://api.open-meteo.com/v1/forecast?latitude=" +
              encodeURIComponent(pos.coords.latitude) +
              "&longitude=" +
              encodeURIComponent(pos.coords.longitude) +
              "&current=temperature_2m,weather_code,wind_speed_10m&temperature_unit=fahrenheit&wind_speed_unit=mph";
            const res = await fetch(url);
            if (!res.ok) throw new Error("weather");
            const data = await res.json();
            const current = data.current || {};
            resolve(
              "It is " +
                Math.round(current.temperature_2m) +
                "°F outside, with wind around " +
                Math.round(current.wind_speed_10m) +
                " mph."
            );
          } catch (err) {
            resolve("I could not reach the weather service just now.");
          }
        },
        () => resolve("I need location permission to check the weather."),
        { timeout: 8000 }
      );
    });
  }

  async function askOllama(message) {
    if (!ollamaModel) return null;
    const history = Array.from(els.log.querySelectorAll(".bubble")).slice(-8).map((node) => ({
      role: node.classList.contains("user") ? "user" : "assistant",
      content: node.querySelector("div").textContent,
    }));
    const facts = state.facts.map((f) => f.key + " = " + f.value).join("; ");
    const res = await fetch("http://127.0.0.1:11434/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: ollamaModel,
        stream: false,
        messages: [
          {
            role: "system",
            content:
              "You are JARVIS, a calm, precise desktop assistant. Address the user as " +
              (state.userName || "sir") +
              ". Keep replies short. If you are unsure, say so. Taught facts: " +
              (facts || "none") +
              ".",
          },
        ].concat(history, [{ role: "user", content: message }]),
      }),
    });
    if (!res.ok) throw new Error("ollama");
    const data = await res.json();
    return data && data.message && data.message.content ? String(data.message.content).trim() : null;
  }

  async function detectOllama() {
    const localHost = location.hostname === "127.0.0.1" || location.hostname === "localhost";
    if (!localHost) {
      els.model.textContent = "Local rules";
      els.link.textContent = "Browser core";
      return;
    }
    try {
      const res = await fetch("http://127.0.0.1:11434/api/tags");
      if (!res.ok) return;
      const data = await res.json();
      const models = (data.models || []).map((m) => m.name).filter(Boolean);
      if (!models.length) return;
      ollamaModel = models.find((name) => /jarvis|llama|mistral|qwen|phi/i.test(name)) || models[0];
      els.model.textContent = "Ollama · " + ollamaModel;
      els.link.textContent = "Local model ready";
    } catch (err) {
      els.model.textContent = "Local rules";
      els.link.textContent = location.hostname === "127.0.0.1" || location.hostname === "localhost" ? "Local core" : "Browser core";
    }
  }

  async function handleUserText(raw) {
    const text = String(raw || "").trim();
    if (!text || busy) return;
    busy = true;
    addBubble("user", text);
    els.input.value = "";
    setMode("Thinking");

    const result = brain.respond(text, state, new Date());
    state = result.state;
    saveState();

    let reply = result.text;
    const actionReply = await handleAction(result.action);
    if (actionReply) reply = actionReply;

    if (result.unanswered) {
      try {
        const modelReply = await askOllama(text);
        if (modelReply) reply = modelReply;
        else {
          reply =
            "I do not have that on file. I can keep notes, set reminders, convert units, and do arithmetic. If you install Ollama on this PC, I can take open questions through a local model.";
        }
      } catch (err) {
        reply =
          "I could not reach the local model. I can still help with time, notes, reminders, math, and facts you teach me.";
      }
    }

    addBubble("jarvis", reply);
    els.heard.textContent = reply;
    busy = false;
    els.input.focus();
    await speak(reply);
  }

  function setupRecognition() {
    const Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Ctor) {
      els.mic.disabled = true;
      els.wake.disabled = true;
      els.mic.textContent = "Voice input unavailable";
      return;
    }
    recognition = new Ctor();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.continuous = false;

    recognition.onstart = () => {
      listening = true;
      setMode(wakeOn ? "Listening for Jarvis" : "Listening", "listening");
      els.heard.textContent = wakeOn ? "Listening for “Jarvis”…" : "Listening…";
    };
    recognition.onerror = () => {
      listening = false;
      setMode(wakeOn ? "Listening for Jarvis" : "Standing by");
    };
    recognition.onend = () => {
      listening = false;
      if (wakeOn && !busy) startRecognition();
      else if (!busy) setMode("Standing by");
    };
    recognition.onresult = (event) => {
      const said = event.results[0][0].transcript.trim();
      els.heard.textContent = said;
      if (wakeOn && !listeningForCommand && !/^((hey|ok|okay)\s+)?jarvis\b/i.test(said)) {
        return;
      }
      listeningForCommand = false;
      handleUserText(said);
    };
  }

  let listeningForCommand = false;

  function startRecognition() {
    if (!recognition || listening) return;
    try {
      recognition.start();
    } catch (err) {
      /* already started */
    }
  }

  function stopRecognition() {
    if (!recognition) return;
    try {
      recognition.stop();
    } catch (err) {
      /* already stopped */
    }
  }

  function checkReminders() {
    const result = brain.dueReminders(state, Date.now());
    if (!result.due.length) return;
    state = result.state;
    saveState();
    result.due.forEach((item) => {
      const text = "Reminder, " + (state.userName || "sir") + ": " + item.text + ".";
      addBubble("jarvis", text);
      speak(text);
      if (window.Notification && Notification.permission === "granted") {
        new Notification("JARVIS", { body: item.text });
      }
    });
  }

  function tickClock() {
    els.clock.textContent = new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
  }

  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    handleUserText(els.input.value);
  });

  els.mic.addEventListener("click", () => {
    listeningForCommand = true;
    wakeOn = false;
    els.wake.setAttribute("aria-pressed", "false");
    startRecognition();
  });

  els.wake.addEventListener("click", () => {
    wakeOn = !wakeOn;
    listeningForCommand = false;
    els.wake.setAttribute("aria-pressed", wakeOn ? "true" : "false");
    if (wakeOn) startRecognition();
    else stopRecognition();
    setMode(wakeOn ? "Listening for Jarvis" : "Standing by", wakeOn ? "listening" : "");
  });

  els.speak.addEventListener("click", () => {
    speakOn = !speakOn;
    els.speak.setAttribute("aria-pressed", speakOn ? "true" : "false");
    els.speak.textContent = speakOn ? "Voice on" : "Voice off";
    if (!speakOn && window.speechSynthesis) speechSynthesis.cancel();
  });

  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    deferredInstall = event;
    els.install.hidden = false;
  });

  els.install.addEventListener("click", async () => {
    if (!deferredInstall) return;
    deferredInstall.prompt();
    await deferredInstall.userChoice;
    deferredInstall = null;
    els.install.hidden = true;
  });

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  if (window.speechSynthesis) {
    speechSynthesis.onvoiceschanged = function () {};
  }

  if (window.Notification && Notification.permission === "default") {
    Notification.requestPermission().catch(() => {});
  }

  setupRecognition();
  refreshStats();
  tickClock();
  setInterval(tickClock, 1000);
  setInterval(checkReminders, 5000);
  detectOllama();

  const hello = brain.greeting(state, new Date());
  addBubble("jarvis", hello);
  els.heard.textContent = hello;
  els.input.focus();
})();
