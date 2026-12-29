(() => {
  const colorMeta = document.querySelector('meta[name="color-scheme"]');
  const themeToggle = document.getElementById("theme-toggle");
  const autoVoiceBtn = document.getElementById("auto-voice-btn");
  const settingsBtn = document.getElementById("settings-open-btn");
  const settingsDialog = document.getElementById("settings-dialog");
  const clearBtn = document.getElementById("clear-btn");
  const statusNote = document.getElementById("status-note");

  const emptyPage = document.getElementById("empty-page");
  const messagesEl = document.getElementById("messages");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const sendBtn = document.getElementById("send-btn");
  const stopBtn = document.getElementById("stop-btn");

  const checkpointSelect = document.getElementById("checkpoint-select");
  const applyCheckpointBtn = document.getElementById("apply-checkpoint-btn");
  const voiceSelect = document.getElementById("voice-select");
  const tempRange = document.getElementById("temp-range");
  const tempVal = document.getElementById("temp-val");
  const freqRange = document.getElementById("freq-range");
  const freqVal = document.getElementById("freq-val");
  const maxTokensRange = document.getElementById("max-tokens-range");
  const maxTokensVal = document.getElementById("max-tokens-val");
  const passwordRow = document.getElementById("password-row");
  const passwordInput = document.getElementById("password-input");

  let history = [];
  let autoVoice = false;
  let activeController = null;
  let currentAudio = null;

  function renderIcons() {
    if (window.lucide && typeof window.lucide.createIcons === "function") {
      window.lucide.createIcons();
    }
  }

  function currentTheme() {
    return colorMeta.content === "dark" ? "dark" : "light";
  }

  function drawDoodles() {
    if (!window.rough) return;
    const stroke = currentTheme() === "dark" ? "#dcd5c4" : "#403e45";
    const fill = currentTheme() === "dark" ? "#c9a64c" : "#f6d365";

    const pencilSvg = document.getElementById("doodle-pencil");
    pencilSvg.replaceChildren();
    const rp = rough.svg(pencilSvg);
    pencilSvg.appendChild(rp.rectangle(9, 13, 22, 8, { stroke, fill, fillStyle: "hachure", roughness: 1.5 }));
    pencilSvg.appendChild(rp.polygon([[31, 13], [38, 17], [31, 21]], { stroke, fill: "#e6b89c", roughness: 1.2 }));
    pencilSvg.appendChild(rp.rectangle(5, 13, 4, 8, { stroke, fill: "#e29aa2", roughness: 1.2 }));

    const ruleSvg = document.getElementById("header-rule");
    ruleSvg.replaceChildren();
    const w = Math.max(300, ruleSvg.clientWidth || 760);
    ruleSvg.setAttribute("viewBox", `0 0 ${w} 10`);
    const rr = rough.svg(ruleSvg);
    ruleSvg.appendChild(rr.line(0, 5, w, 5, { stroke, roughness: 1.4, strokeWidth: 1.8 }));

    const emptySvg = document.getElementById("empty-doodle");
    emptySvg.replaceChildren();
    const re = rough.svg(emptySvg);
    emptySvg.appendChild(re.ellipse(110, 44, 68, 56, { stroke, fill, fillStyle: "cross-hatch", hachureGap: 9, roughness: 1.8 }));
    emptySvg.appendChild(re.circle(97, 36, 7, { stroke, fill: stroke, fillStyle: "solid", roughness: 1.1 }));
    emptySvg.appendChild(re.circle(124, 36, 7, { stroke, fill: stroke, fillStyle: "solid", roughness: 1.1 }));
    emptySvg.appendChild(re.path("M 96 54 Q 110 66 126 52", { stroke, roughness: 1.4, strokeWidth: 2 }));
    emptySvg.appendChild(re.line(42, 62, 62, 52, { stroke, roughness: 1.3 }));
    emptySvg.appendChild(re.line(158, 30, 182, 20, { stroke, roughness: 1.3 }));
    emptySvg.appendChild(re.circle(192, 16, 8, { stroke, roughness: 1.4 }));
  }

  function safeRenderMarkdown(el, rawText) {
    if (window.marked) {
      const html = window.marked.parse(rawText, { breaks: true });
      const allowedTags = ["p", "br", "strong", "em", "code", "pre", "blockquote", "ul", "ol", "li", "a"];
      const allowedAttrs = ["href"];
      if ("setHTML" in Element.prototype) {
        el.setHTML(html, { sanitizer: { elements: allowedTags, attributes: allowedAttrs } });
      } else if (window.DOMPurify) {
        el.innerHTML = window.DOMPurify.sanitize(html, {
          ALLOWED_TAGS: [...allowedTags, "#text"],
          ALLOWED_ATTR: allowedAttrs,
          ALLOW_ARIA_ATTR: false,
          ALLOW_DATA_ATTR: false,
          KEEP_CONTENT: false,
        });
      } else {
        el.textContent = rawText;
      }
      return;
    }
    el.textContent = rawText;
  }

  function getAuthHeaders() {
    const h = { "Content-Type": "application/json" };
    const pw = passwordInput.value.trim();
    if (pw) h["X-RetardGPT-Key"] = pw;
    return h;
  }

  function toggleEmptyState() {
    emptyPage.classList.toggle("hidden", history.length > 0);
  }

  function scrollToBottom() {
    window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
  }

  async function speakText(text) {
    const cleaned = text.trim();
    if (!cleaned) return;
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: getAuthHeaders(),
        body: JSON.stringify({ text: cleaned, voice: voiceSelect.value, speed: 1.05 }),
      });
      if (!res.ok) return;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      currentAudio = new Audio(url);
      currentAudio.onended = () => URL.revokeObjectURL(url);
      await currentAudio.play();
    } catch (_) {}
  }

  function createMessageNode(role, text, idx) {
    const wrap = document.createElement("article");
    wrap.className = `msg ${role}`;
    wrap.dataset.index = String(idx);

    const who = document.createElement("span");
    who.className = "msg-who";
    who.textContent = role === "user" ? "you" : "retardGPT";
    wrap.appendChild(who);

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    safeRenderMarkdown(bubble, text);
    wrap.appendChild(bubble);

    if (role === "assistant") {
      const tools = document.createElement("div");
      tools.className = "msg-tools";

      const listenBtn = document.createElement("button");
      listenBtn.type = "button";
      listenBtn.className = "tiny-btn";
      listenBtn.innerHTML = '<i data-lucide="volume-2"></i><span>say</span>';
      listenBtn.addEventListener("click", () => speakText(history[idx]?.content || bubble.textContent));

      const rerollBtn = document.createElement("button");
      rerollBtn.type = "button";
      rerollBtn.className = "tiny-btn";
      rerollBtn.innerHTML = '<i data-lucide="rotate-ccw"></i><span>reroll</span>';
      rerollBtn.addEventListener("click", () => rerollFrom(idx));

      const statsSpan = document.createElement("span");
      statsSpan.className = "msg-stats";

      tools.appendChild(listenBtn);
      tools.appendChild(rerollBtn);
      tools.appendChild(statsSpan);
      wrap.appendChild(tools);
      wrap._statsSpan = statsSpan;
    }

    wrap._bubble = bubble;
    return wrap;
  }

  function setBusy(busy) {
    sendBtn.classList.toggle("hidden", busy);
    stopBtn.classList.toggle("hidden", !busy);
    chatInput.disabled = busy;
  }

  async function streamAssistantReply(targetIdx, botNode) {
    setBusy(true);
    activeController = new AbortController();
    const bubble = botNode._bubble;
    bubble.classList.add("streaming-cursor");
    let fullText = "";

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: getAuthHeaders(),
        signal: activeController.signal,
        body: JSON.stringify({
          messages: history.slice(0, targetIdx),
          temperature: Number(tempRange.value),
          freq_penalty: Number(freqRange.value),
          max_tokens: Number(maxTokensRange.value),
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(err.detail || "request failed");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const ev of events) {
          if (!ev.startsWith("data: ")) continue;
          const data = JSON.parse(ev.slice(6));
          if (data.type === "token") {
            fullText += data.text;
            safeRenderMarkdown(bubble, fullText);
            scrollToBottom();
          } else if (data.type === "done" && botNode._statsSpan) {
            botNode._statsSpan.textContent = `${data.tok_per_s} tok/s`;
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        fullText = fullText || `oops: ${err.message}`;
        safeRenderMarkdown(bubble, fullText);
      }
    } finally {
      bubble.classList.remove("streaming-cursor");
      setBusy(false);
      activeController = null;
      history[targetIdx] = { role: "assistant", content: fullText };
      renderIcons();
      if (autoVoice && fullText.trim()) {
        speakText(fullText);
      }
      chatInput.focus();
    }
  }

  async function sendMessage(text) {
    const cleaned = text.trim();
    if (!cleaned || activeController) return;

    const userIdx = history.length;
    history.push({ role: "user", content: cleaned });
    toggleEmptyState();
    messagesEl.appendChild(createMessageNode("user", cleaned, userIdx));

    const botIdx = history.length;
    history.push({ role: "assistant", content: "" });
    const botNode = createMessageNode("assistant", "", botIdx);
    messagesEl.appendChild(botNode);
    renderIcons();
    scrollToBottom();

    await streamAssistantReply(botIdx, botNode);
  }

  async function rerollFrom(idx) {
    if (activeController) return;
    history = history.slice(0, idx);
    while (messagesEl.children.length > idx) {
      messagesEl.removeChild(messagesEl.lastChild);
    }
    history.push({ role: "assistant", content: "" });
    const botNode = createMessageNode("assistant", "", idx);
    messagesEl.appendChild(botNode);
    renderIcons();
    await streamAssistantReply(idx, botNode);
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      statusNote.textContent = `202M params · ${data.run.split("/").pop()}/${data.weights}`;
      if (data.auth_required) {
        passwordRow.classList.remove("hidden");
      }
      checkpointSelect.replaceChildren();
      for (const ck of data.checkpoints || []) {
        const opt = document.createElement("option");
        opt.value = JSON.stringify({ run: ck.run, weights: ck.weights });
        opt.textContent = ck.label;
        if (ck.run === data.run && ck.weights === data.weights) {
          opt.selected = true;
        }
        checkpointSelect.appendChild(opt);
      }
    } catch (_) {
      statusNote.textContent = "notebook offline";
    }
  }

  themeToggle.addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    colorMeta.content = next;
    try {
      localStorage.setItem("color-scheme", next);
    } catch (_) {}
    drawDoodles();
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme" && (e.newValue === "light" || e.newValue === "dark")) {
      colorMeta.content = e.newValue;
      drawDoodles();
    }
  });

  autoVoiceBtn.addEventListener("click", () => {
    autoVoice = !autoVoice;
    autoVoiceBtn.setAttribute("aria-pressed", String(autoVoice));
  });

  settingsBtn.addEventListener("click", () => settingsDialog.showModal());

  clearBtn.addEventListener("click", () => {
    if (activeController) activeController.abort();
    history = [];
    messagesEl.replaceChildren();
    toggleEmptyState();
    chatInput.focus();
  });

  stopBtn.addEventListener("click", () => {
    if (activeController) activeController.abort();
  });

  applyCheckpointBtn.addEventListener("click", async () => {
    if (!checkpointSelect.value) return;
    const payload = JSON.parse(checkpointSelect.value);
    const res = await fetch("/api/checkpoint", {
      method: "POST",
      headers: getAuthHeaders(),
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      statusNote.textContent = `202M params · ${payload.run.split("/").pop()}/${payload.weights}`;
      settingsDialog.close();
    }
  });

  tempRange.addEventListener("input", () => (tempVal.textContent = tempRange.value));
  freqRange.addEventListener("input", () => (freqVal.textContent = freqRange.value));
  maxTokensRange.addEventListener("input", () => (maxTokensVal.textContent = maxTokensRange.value));

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => sendMessage(chip.dataset.prompt || ""));
  });

  chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      chatForm.requestSubmit();
    }
  });

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const val = chatInput.value;
    chatInput.value = "";
    sendMessage(val);
  });

  window.addEventListener("resize", drawDoodles);

  renderIcons();
  drawDoodles();
  loadHealth();
})();
