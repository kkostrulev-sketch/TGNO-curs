/* Клиентская логика UI «Тикет-Разбор».
 * Общается только с backend UI по same-origin /api/*; backend — по HTTP с инференсом и мониторингом.
 */
(() => {
  "use strict";

  const FIELD_META = [
    { key: "category", label: "Категория", cls: "card-cat" },
    { key: "priority", label: "Приоритет", cls: "card-prio" },
    { key: "sentiment", label: "Тональность", cls: "card-sent" },
    { key: "order_id", label: "Номер заказа", cls: "card-order" },
    { key: "product", label: "Товар", cls: "card-prod" },
    { key: "wants_refund", label: "Возврат денег", cls: "card-refund" },
  ];

  const SAMPLES = {
    double: "С меня дважды списали стоимость заказа #318704. Верните лишние деньги, пожалуйста.",
    fraud:
      "Кто-то привязал свою карту к моему профилю и оплатил с неё заказ на 7 000 рублей. Я этого не делала! Срочно отмените платёж и верните деньги, буду писать заявление в полицию. Для связи: +7 912 555-03-17.",
    negation:
      "Не хочу никакого возврата денег, я просто хочу обменять этот телевизор на модель побольше. Заказ № 508909. Надеюсь, вы не откажете.",
    return_question:
      "Подскажите, пожалуйста, можно ли вернуть смартфон, купленный неделю назад, если упаковка вскрыта? И вернут ли деньги полностью?",
  };

  const COMPARE_CONFIGS = [
    { key: "finetuned_zero", label: "Дообученная · zero-shot", variant: "finetuned", mode: "zero" },
    { key: "finetuned_few", label: "Дообученная · few-shot", variant: "finetuned", mode: "few" },
    { key: "base_zero", label: "Базовая · zero-shot", variant: "base", mode: "zero" },
    { key: "base_few", label: "Базовая · few-shot", variant: "base", mode: "few" },
  ];

  const $ = (id) => document.getElementById(id);
  const ta = $("text-input");
  const extractBtn = $("extract-btn");
  const compareBtn = $("compare-btn");

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  async function api(path, options = {}) {
    const cfg = { headers: { "Content-Type": "application/json" }, ...options };
    let resp;
    try {
      resp = await fetch(path, cfg);
    } catch (e) {
      throw new Error("Не удалось соединиться с сервером UI: " + e.message);
    }
    let data = null;
    try {
      data = await resp.json();
    } catch (e) {
      data = null;
    }
    if (!resp.ok) {
      const detail = data && data.detail;
      let msg = `HTTP ${resp.status}`;
      if (typeof detail === "string") msg = detail;
      else if (detail && detail.error) msg = `${detail.service || "сервис"}: ${detail.error}`;
      else if (detail && detail.upstream) {
        const up = detail.upstream.detail;
        if (typeof up === "string") msg = `${detail.service || "сервис"}: ${up}`;
        else if (up && up.error) msg = `${detail.service || "сервис"}: ${up.error}`;
        else msg = `${detail.service || "сервис"}: ${JSON.stringify(up ?? detail.upstream)}`;
      }
      const err = new Error(msg);
      err.status = resp.status;
      err.payload = data;
      throw err;
    }
    return data;
  }

  function checkedModel() {
    return document.querySelector('input[name="model"]:checked')?.value || "finetuned";
  }
  function checkedMode() {
    return document.querySelector('input[name="mode"]:checked')?.value || "zero";
  }
  function modeLabel(mode) {
    return mode === "few" ? "few-shot" : "zero-shot";
  }
  function variantLabel(variant) {
    return variant === "finetuned" ? "дообученная (LoRA)" : "базовая";
  }
  function formatMs(ms) {
    if (ms == null || Number.isNaN(Number(ms))) return "—";
    const v = Number(ms);
    return v >= 1000 ? `${(v / 1000).toFixed(2)} с` : `${Math.round(v)} мс`;
  }
  function formatPct(x) {
    if (x == null || Number.isNaN(Number(x))) return "—";
    return `${(Number(x) * 100).toFixed(1)}%`;
  }
  function setBusy(btn, busy, text) {
    btn.disabled = busy;
    if (text) btn.textContent = text;
  }
  function showError(msg) {
    const box = $("error-box");
    box.textContent = msg;
    box.hidden = false;
  }
  function clearError() {
    const box = $("error-box");
    box.hidden = true;
    box.textContent = "";
  }
  function updateBadge(id, state, text) {
    const el = $(id);
    el.className = "badge " + (state || "");
    el.innerHTML = `<span class="dot"></span>${escapeHtml(text)}`;
  }

  function updateCharCount() {
    $("char-count").textContent = String(ta.value.length);
  }

  function displayValue(value) {
    if (value === null || value === undefined) return { text: "null", cls: "null-value" };
    if (typeof value === "boolean") return { text: value ? "да" : "нет", cls: value ? "bool-true" : "bool-false" };
    return { text: String(value), cls: "" };
  }

  function renderFields(container, answer) {
    container.innerHTML = "";
    FIELD_META.forEach((meta) => {
      const raw = answer && Object.prototype.hasOwnProperty.call(answer, meta.key) ? answer[meta.key] : null;
      const shown = displayValue(raw);
      const card = document.createElement("div");
      card.className = `field ${meta.cls}`;
      const key = document.createElement("span");
      key.className = "field-key";
      key.textContent = meta.key;
      const label = document.createElement("span");
      label.className = "field-label";
      label.textContent = meta.label;
      const val = document.createElement("span");
      val.className = `field-value ${shown.cls}`;
      val.textContent = shown.text;
      card.append(key, label, val);
      container.appendChild(card);
    });
  }

  function renderResult(data) {
    $("result-empty").hidden = true;
    $("result-content").hidden = false;

    const pill = $("result-status");
    if (data.schema_valid) {
      pill.className = "pill ok";
      pill.textContent = "JSON и схема валидны";
    } else if (data.json_valid) {
      pill.className = "pill warn";
      pill.textContent = "JSON валиден, схема нарушена";
    } else {
      pill.className = "pill err";
      pill.textContent = "Ошибка разбора JSON";
    }

    $("meta-model").textContent = data.model || "—";
    $("meta-mode").textContent = `${variantLabel(data.model_variant)} · ${modeLabel(data.prompt_mode)}`;
    $("meta-request").textContent = data.request_id || "—";
    renderFields($("fields-grid"), data.answer || {});
    $("meta-latency").textContent = formatMs(data.latency_ms);
    $("meta-generation").textContent = formatMs(data.generation_ms);
    $("meta-tokens").textContent = `${data.prompt_tokens ?? "—"} / ${data.output_tokens ?? "—"}`;
    $("meta-valid").textContent = `${data.json_valid ? "✓" : "✗"} / ${data.schema_valid ? "✓" : "✗"}`;
    $("raw-output").textContent = data.raw_output || "(пусто)";
    $("meta-finish").textContent = `finish: ${data.finish_reason || "—"} · adapter: ${data.adapter_applied ? "да" : "нет"}`;

    const parseBox = $("parse-error");
    if (data.parse_error) {
      parseBox.textContent = "Замечание парсера: " + data.parse_error;
      parseBox.hidden = false;
    } else {
      parseBox.hidden = true;
    }
  }

  async function runExtract() {
    clearError();
    const text = ta.value.trim();
    if (text.length < 3) {
      showError("Введите текст обращения (минимум 3 символа) или выберите пример.");
      ta.focus();
      return;
    }
    setBusy(extractBtn, true, "Извлекаю поля…");
    try {
      const data = await api("/api/extract", {
        method: "POST",
        body: JSON.stringify({ text, model_variant: checkedModel(), prompt_mode: checkedMode() }),
      });
      renderResult(data);
      await Promise.allSettled([loadHistory(), loadMonitor(), loadHealth()]);
    } catch (e) {
      showError("Не удалось извлечь поля: " + e.message);
      if (e.payload) renderResultError(e.payload?.detail?.upstream || e.payload);
    } finally {
      setBusy(extractBtn, false, "Извлечь поля");
    }
  }

  function renderResultError(payload) {
    $("result-empty").hidden = true;
    $("result-content").hidden = false;
    const pill = $("result-status");
    pill.className = "pill err";
    pill.textContent = "Запрос не выполнен";
    $("fields-grid").innerHTML = "";
    $("raw-output").textContent = "(нет ответа)";
    $("meta-request").textContent = payload?.detail?.request_id || "—";
    $("parse-error").hidden = true;
  }

  async function runCompare() {
    clearError();
    const text = ta.value.trim();
    if (text.length < 3) {
      showError("Введите текст обращения (минимум 3 символа) или выберите пример.");
      ta.focus();
      return;
    }
    const card = $("compare-card");
    const table = $("compare-table");
    const head = table.querySelector("thead");
    const body = table.querySelector("tbody");
    const status = $("compare-status");
    card.hidden = false;
    head.innerHTML = `<tr>
      <th>Конфигурация</th><th>category</th><th>priority</th><th>sentiment</th>
      <th>order_id</th><th>product</th><th>wants_refund</th><th>Время</th><th>JSON</th>
    </tr>`;
    body.innerHTML = `<tr><td colspan="9" class="muted">Выполняется 0 / ${COMPARE_CONFIGS.length}…</td></tr>`;
    status.className = "pill neutral";
    status.textContent = `0 / ${COMPARE_CONFIGS.length}`;
    setBusy(compareBtn, true, "Сравнение…");

    const results = [];
    for (let i = 0; i < COMPARE_CONFIGS.length; i += 1) {
      const cfg = COMPARE_CONFIGS[i];
      status.textContent = `${i + 1} / ${COMPARE_CONFIGS.length}`;
      try {
        const data = await api("/api/extract", {
          method: "POST",
          body: JSON.stringify({ text, model_variant: cfg.variant, prompt_mode: cfg.mode }),
        });
        results.push({ cfg, data, error: null });
      } catch (e) {
        results.push({ cfg, data: null, error: e.message });
      }
      renderCompareRows(body, results, COMPARE_CONFIGS.length);
    }

    const okCount = results.filter((r) => r.data).length;
    status.className = "pill " + (okCount === COMPARE_CONFIGS.length ? "ok" : "warn");
    status.textContent = `${okCount} / ${COMPARE_CONFIGS.length} выполнено`;
    setBusy(compareBtn, false, "Сравнить 4 конфигурации");
    // Карточка «Результат» тоже показывает сырой JSON — для дообученной модели
    // zero-shot (первая конфигурация сравнения), чтобы ответ был виден без
    // повторного нажатия «Извлечь поля».
    const preview =
      results.find((r) => r.cfg.key === "finetuned_zero" && r.data) ||
      results.find((r) => r.data);
    if (preview) renderResult(preview.data);
    await Promise.allSettled([loadHistory(), loadMonitor(), loadHealth()]);
  }

  function renderCompareRows(body, results, total) {
    body.innerHTML = "";
    results.forEach(({ cfg, data, error }) => {
      const tr = document.createElement("tr");
      if (error) {
        tr.innerHTML = `<td class="cfg">${escapeHtml(cfg.label)}</td><td colspan="8" class="val null">Ошибка: ${escapeHtml(error)}</td>`;
        body.appendChild(tr);
        return;
      }
      const a = data.answer || {};
      const cells = [cfg.label];
      FIELD_META.forEach((meta) => {
        const shown = displayValue(a[meta.key]);
        cells.push(`<span class="val ${shown.cls}">${escapeHtml(shown.text)}</span>`);
      });
      cells.push(`<span class="num">${escapeHtml(formatMs(data.latency_ms))}</span>`);
      cells.push(data.json_valid ? (data.schema_valid ? "✓" : "JSON ✓ / схема ✗") : "✗");
      tr.innerHTML = `<td class="cfg">${escapeHtml(cells[0])}</td>` + cells.slice(1, 7).map((c) => `<td>${c}</td>`).join("") +
        `<td>${cells[7]}</td><td>${escapeHtml(cells[8])}</td>`;
      body.appendChild(tr);
    });
    for (let i = results.length; i < total; i += 1) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="cfg">${escapeHtml(COMPARE_CONFIGS[i].label)}</td><td colspan="8" class="muted">Ожидание…</td>`;
      body.appendChild(tr);
    }
  }

  function renderHistory(data) {
    const list = $("history-list");
    const items = (data && data.items) || [];
    if (!items.length) {
      list.innerHTML = '<p class="muted">Запросов пока нет — отправьте первое обращение.</p>';
      return;
    }
    list.innerHTML = "";
    items.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";
      const variantTag = item.model_variant === "finetuned" ? '<span class="tag">LoRA</span>' : '<span class="tag base">base</span>';
      const modeTag = `<span class="tag mode">${escapeHtml(modeLabel(item.prompt_mode))}</span>`;
      const errTag = item.error && !item.json_valid ? '<span class="tag err">ошибка</span>' : "";
      const time = item.created_at ? new Date(item.created_at).toLocaleTimeString("ru-RU") : "";
      const summaryBits = [];
      if (item.category) summaryBits.push(`<span><b>category:</b> ${escapeHtml(item.category)}</span>`);
      if (item.priority) summaryBits.push(`<span><b>priority:</b> ${escapeHtml(item.priority)}</span>`);
      if (item.sentiment) summaryBits.push(`<span><b>sentiment:</b> ${escapeHtml(item.sentiment)}</span>`);
      summaryBits.push(`<span>${escapeHtml(formatMs(item.latency_ms))}</span>`);
      summaryBits.push(`<span>${escapeHtml(time)}</span>`);
      btn.innerHTML = `
        <div class="history-top">${variantTag}${modeTag}${errTag}<span class="muted">${escapeHtml(item.source || "api")}</span></div>
        <div class="history-text">${escapeHtml(item.input_text || "")}</div>
        <div class="history-meta">${summaryBits.join("")}</div>`;
      btn.addEventListener("click", () => {
        ta.value = item.input_text || "";
        updateCharCount();
        const modelRadio = document.querySelector(`input[name="model"][value="${item.model_variant}"]`);
        const modeRadio = document.querySelector(`input[name="mode"][value="${item.prompt_mode}"]`);
        if (modelRadio) modelRadio.checked = true;
        if (modeRadio) modeRadio.checked = true;
        ta.focus();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      list.appendChild(btn);
    });
  }

  async function loadHistory() {
    try {
      const data = await api("/api/history?limit=8");
      renderHistory(data);
    } catch (e) {
      $("history-list").innerHTML = `<p class="muted">История недоступна: ${escapeHtml(e.message)}</p>`;
    }
  }

  function renderMonitor(summary) {
    $("mon-total").textContent = String(summary.total_requests ?? 0);
    $("mon-avg").textContent = formatMs(summary.avg_latency_ms);
    $("mon-p95").textContent = formatMs(summary.p95_latency_ms);
    $("mon-fail").textContent = `${formatPct(summary.failure_rate)} (${summary.failed_requests ?? 0})`;
    $("mon-tokens").textContent = `${summary.output_tokens_total ?? 0} (ср. ${Number(summary.output_tokens_mean ?? 0).toFixed(1)})`;
    $("mon-json").textContent = formatPct(summary.json_valid_rate);
    $("mon-schema").textContent = formatPct(summary.schema_valid_rate);
    $("mon-tps").textContent = Number(summary.tokens_per_second_mean ?? 0).toFixed(1);

    const tbody = $("monitor-table").querySelector("tbody");
    const byConfig = summary.by_config || {};
    const keys = Object.keys(byConfig);
    if (!keys.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">Нет данных</td></tr>';
      return;
    }
    tbody.innerHTML = keys
      .map((key) => {
        const b = byConfig[key];
        return `<tr>
          <td class="cfg">${escapeHtml(key)}</td>
          <td class="num">${b.requests}</td>
          <td class="num">${b.failures}</td>
          <td class="num">${escapeHtml(formatMs(b.avg_latency_ms))}</td>
          <td class="num">${b.output_tokens}</td>
        </tr>`;
      })
      .join("");
  }

  async function loadMonitor() {
    try {
      const summary = await api("/api/monitor/summary");
      renderMonitor(summary);
    } catch (e) {
      const tbody = $("monitor-table").querySelector("tbody");
      tbody.innerHTML = `<tr><td colspan="5" class="muted">Мониторинг недоступен: ${escapeHtml(e.message)}</td></tr>`;
    }
  }

  async function loadHealth() {
    try {
      const data = await api("/api/health");
      const inf = data.inference || {};
      const mon = data.monitor || {};
      if (inf.status === "ok") updateBadge("status-inference", "ok", "Инференс · ok");
      else if (inf.status === "degraded") updateBadge("status-inference", "warn", "Инференс · LLM недоступен");
      else updateBadge("status-inference", "err", "Инференс недоступен");

      if (inf.adapter_loaded) updateBadge("status-adapter", "ok", "LoRA-адаптер загружен");
      else if (inf.status) updateBadge("status-adapter", "warn", "LoRA не загружен");
      else updateBadge("status-adapter", "", "LoRA-адаптер");

      if (mon.status === "ok") updateBadge("status-monitor", "ok", "Мониторинг · ok");
      else if (mon.db_exists === false) updateBadge("status-monitor", "warn", "Мониторинг · нет журнала");
      else updateBadge("status-monitor", "err", "Мониторинг недоступен");
    } catch (e) {
      updateBadge("status-inference", "err", "UI API недоступен");
      updateBadge("status-adapter", "err", "LoRA-адаптер");
      updateBadge("status-monitor", "err", "Мониторинг недоступен");
    }
  }

  function bindEvents() {
    ta.addEventListener("input", updateCharCount);
    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-sample");
        if (SAMPLES[key]) {
          ta.value = SAMPLES[key];
          updateCharCount();
          ta.focus();
        }
      });
    });
    extractBtn.addEventListener("click", runExtract);
    compareBtn.addEventListener("click", runCompare);
    $("history-refresh").addEventListener("click", loadHistory);
    $("monitor-refresh").addEventListener("click", () => {
      loadMonitor();
      loadHealth();
    });
    ta.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") runExtract();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    updateCharCount();
    loadHealth();
    loadHistory();
    loadMonitor();
    setInterval(loadMonitor, 20000);
  });
})();
