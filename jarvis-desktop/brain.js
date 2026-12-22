/**
 * JARVIS local brain.
 * Handles conversation, memory, notes, reminders, math, and unit conversion
 * without a model. Unknown questions are returned as unanswered so the UI can
 * try a local Ollama model when one is running.
 */
(function (root) {
  "use strict";

  const UNITS = {
    mm: { dim: "length", to: 0.001 },
    millimeter: { dim: "length", to: 0.001 },
    millimeters: { dim: "length", to: 0.001 },
    cm: { dim: "length", to: 0.01 },
    centimeter: { dim: "length", to: 0.01 },
    centimeters: { dim: "length", to: 0.01 },
    m: { dim: "length", to: 1 },
    meter: { dim: "length", to: 1 },
    meters: { dim: "length", to: 1 },
    metre: { dim: "length", to: 1 },
    metres: { dim: "length", to: 1 },
    km: { dim: "length", to: 1000 },
    kilometer: { dim: "length", to: 1000 },
    kilometers: { dim: "length", to: 1000 },
    inch: { dim: "length", to: 0.0254 },
    inches: { dim: "length", to: 0.0254 },
    in: { dim: "length", to: 0.0254 },
    ft: { dim: "length", to: 0.3048 },
    foot: { dim: "length", to: 0.3048 },
    feet: { dim: "length", to: 0.3048 },
    yd: { dim: "length", to: 0.9144 },
    yard: { dim: "length", to: 0.9144 },
    yards: { dim: "length", to: 0.9144 },
    mile: { dim: "length", to: 1609.344 },
    miles: { dim: "length", to: 1609.344 },
    mi: { dim: "length", to: 1609.344 },
    mg: { dim: "mass", to: 0.000001 },
    g: { dim: "mass", to: 0.001 },
    gram: { dim: "mass", to: 0.001 },
    grams: { dim: "mass", to: 0.001 },
    kg: { dim: "mass", to: 1 },
    kilogram: { dim: "mass", to: 1 },
    kilograms: { dim: "mass", to: 1 },
    oz: { dim: "mass", to: 0.028349523125 },
    ounce: { dim: "mass", to: 0.028349523125 },
    ounces: { dim: "mass", to: 0.028349523125 },
    lb: { dim: "mass", to: 0.45359237 },
    lbs: { dim: "mass", to: 0.45359237 },
    pound: { dim: "mass", to: 0.45359237 },
    pounds: { dim: "mass", to: 0.45359237 },
    c: { dim: "temp", to: "c" },
    celsius: { dim: "temp", to: "c" },
    f: { dim: "temp", to: "f" },
    fahrenheit: { dim: "temp", to: "f" },
    k: { dim: "temp", to: "k" },
    kelvin: { dim: "temp", to: "k" },
    ml: { dim: "volume", to: 0.001 },
    l: { dim: "volume", to: 1 },
    liter: { dim: "volume", to: 1 },
    liters: { dim: "volume", to: 1 },
    litre: { dim: "volume", to: 1 },
    litres: { dim: "volume", to: 1 },
    cup: { dim: "volume", to: 0.2365882365 },
    cups: { dim: "volume", to: 0.2365882365 },
    "fl oz": { dim: "volume", to: 0.0295735295625 },
    gallon: { dim: "volume", to: 3.785411784 },
    gallons: { dim: "volume", to: 3.785411784 },
    mph: { dim: "speed", to: 0.44704 },
    kph: { dim: "speed", to: 0.2777777778 },
    "km/h": { dim: "speed", to: 0.2777777778 },
    "m/s": { dim: "speed", to: 1 },
  };

  function emptyState() {
    return {
      userName: "",
      facts: [],
      notes: [],
      reminders: [],
      lastIntent: "",
    };
  }

  function cloneState(state) {
    const base = emptyState();
    const src = state && typeof state === "object" ? state : {};
    return {
      userName: typeof src.userName === "string" ? src.userName : "",
      facts: Array.isArray(src.facts) ? src.facts.map((f) => ({ key: String(f.key || ""), value: String(f.value || "") })) : [],
      notes: Array.isArray(src.notes) ? src.notes.map((n) => String(n)) : [],
      reminders: Array.isArray(src.reminders)
        ? src.reminders.map((r) => ({
            id: String(r.id || ""),
            text: String(r.text || ""),
            due: Number(r.due) || 0,
            done: Boolean(r.done),
          }))
        : [],
      lastIntent: typeof src.lastIntent === "string" ? src.lastIntent : "",
    };
  }

  function address(state) {
    return state.userName ? state.userName : "sir";
  }

  function clean(text) {
    return String(text || "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function lower(text) {
    return clean(text).toLowerCase();
  }

  function stripWake(text) {
    return clean(text).replace(/^(hey |ok |okay )?jarvis[,:]?\s*/i, "");
  }

  function formatNumber(n) {
    if (!Number.isFinite(n)) return String(n);
    const rounded = Math.round(n * 1e8) / 1e8;
    return String(rounded);
  }

  function tokenizeMath(expr) {
    const tokens = [];
    const s = expr.replace(/,/g, "");
    let i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (ch === " ") {
        i += 1;
        continue;
      }
      if ("+-*/^()".includes(ch)) {
        tokens.push(ch);
        i += 1;
        continue;
      }
      if (/[0-9.]/.test(ch)) {
        let j = i + 1;
        while (j < s.length && /[0-9.]/.test(s[j])) j += 1;
        const raw = s.slice(i, j);
        if ((raw.match(/\./g) || []).length > 1) return null;
        tokens.push(raw);
        i = j;
        continue;
      }
      return null;
    }
    return tokens;
  }

  function evalMath(expr) {
    const tokens = tokenizeMath(expr);
    if (!tokens || !tokens.length) return null;
    let pos = 0;

    function peek() {
      return tokens[pos];
    }
    function take() {
      return tokens[pos++];
    }

    function parseExpr() {
      let value = parseTerm();
      if (value === null) return null;
      while (peek() === "+" || peek() === "-") {
        const op = take();
        const rhs = parseTerm();
        if (rhs === null) return null;
        value = op === "+" ? value + rhs : value - rhs;
      }
      return value;
    }

    function parseTerm() {
      let value = parsePower();
      if (value === null) return null;
      while (peek() === "*" || peek() === "/") {
        const op = take();
        const rhs = parsePower();
        if (rhs === null) return null;
        if (op === "/" && rhs === 0) return null;
        value = op === "*" ? value * rhs : value / rhs;
      }
      return value;
    }

    function parsePower() {
      let value = parseUnary();
      if (value === null) return null;
      if (peek() === "^") {
        take();
        const rhs = parsePower();
        if (rhs === null) return null;
        value = Math.pow(value, rhs);
      }
      return value;
    }

    function parseUnary() {
      if (peek() === "+") {
        take();
        return parseUnary();
      }
      if (peek() === "-") {
        take();
        const value = parseUnary();
        return value === null ? null : -value;
      }
      return parsePrimary();
    }

    function parsePrimary() {
      const tok = peek();
      if (tok === "(") {
        take();
        const value = parseExpr();
        if (peek() !== ")") return null;
        take();
        return value;
      }
      if (tok && /^[0-9.]+$/.test(tok)) {
        take();
        const n = Number(tok);
        return Number.isFinite(n) ? n : null;
      }
      return null;
    }

    const result = parseExpr();
    if (result === null || pos !== tokens.length || !Number.isFinite(result)) return null;
    return result;
  }

  function looksLikeMath(text) {
    const t = lower(text)
      .replace(/^(what(?:'s| is)|calculate|compute|solve)\s+/i, "")
      .replace(/\?+$/, "")
      .replace(/\bplus\b/g, "+")
      .replace(/\bminus\b/g, "-")
      .replace(/\btimes\b/g, "*")
      .replace(/\bmultiplied by\b/g, "*")
      .replace(/\bdivided by\b/g, "/")
      .replace(/\bx\b/g, "*")
      .replace(/\bto the power of\b/g, "^");
    if (!/^[\d\s+\-*/^().]+$/.test(t)) return null;
    if (!/[+\-*/^]/.test(t)) return null;
    return t;
  }

  function toCelsius(value, unit) {
    if (unit === "c") return value;
    if (unit === "f") return (value - 32) * (5 / 9);
    return value - 273.15;
  }

  function fromCelsius(value, unit) {
    if (unit === "c") return value;
    if (unit === "f") return value * (9 / 5) + 32;
    return value + 273.15;
  }

  function convert(amount, fromUnit, toUnit) {
    const from = UNITS[fromUnit];
    const to = UNITS[toUnit];
    if (!from || !to || from.dim !== to.dim) return null;
    if (from.dim === "temp") {
      return fromCelsius(toCelsius(amount, from.to), to.to);
    }
    return (amount * from.to) / to.to;
  }

  function parseDuration(text) {
    const m = lower(text).match(
      /(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)/
    );
    if (!m) return null;
    const n = Number(m[1]);
    const unit = m[2];
    if (unit.startsWith("sec")) return n * 1000;
    if (unit.startsWith("min")) return n * 60 * 1000;
    return n * 60 * 60 * 1000;
  }

  function greeting(state, now) {
    const hour = now.getHours();
    const part = hour < 12 ? "morning" : hour < 18 ? "afternoon" : "evening";
    return "Good " + part + ", " + address(state) + ". JARVIS online. How may I assist?";
  }

  function reply(state, text, extra) {
    return Object.assign({ state: state, text: text, unanswered: false, action: null }, extra || {});
  }

  function rememberFact(state, key, value) {
    const k = lower(key);
    const existing = state.facts.findIndex((f) => f.key === k);
    if (existing >= 0) state.facts[existing] = { key: k, value: clean(value) };
    else state.facts.push({ key: k, value: clean(value) });
  }

  function findFact(state, key) {
    const k = lower(key);
    return state.facts.find((f) => f.key === k || f.key.includes(k) || k.includes(f.key));
  }

  function respond(input, state, now) {
    const next = cloneState(state);
    const when = now instanceof Date ? now : new Date();
    let text = stripWake(input);
    const spoken = clean(text);
    const q = lower(text);

    if (!spoken) {
      return reply(next, "I am listening, " + address(next) + ".");
    }

    if (/^(hi|hello|hey|good (morning|afternoon|evening)|you there|jarvis)\b/.test(q) && q.split(" ").length <= 4) {
      next.lastIntent = "greet";
      return reply(next, greeting(next, when));
    }

    if (/^(who are you|what are you|introduce yourself)\b/.test(q)) {
      return reply(
        next,
        "I am JARVIS, your local assistant. I keep notes, reminders, and facts on this machine, speak when asked, and I will say so when I do not know something."
      );
    }

    if (/^(what can you do|help|commands)\b/.test(q)) {
      return reply(
        next,
        "I can tell the time, do arithmetic, convert units, keep notes and reminders, remember facts you teach me, check the weather if you allow location, and speak replies. If Ollama is running on this PC, I can also pass open questions to a local model. Try: \"what time is it\", \"remind me in 10 minutes to stretch\", or \"remember that my favorite color is blue\"."
      );
    }

    const nameSet = spoken.match(/^(?:my name is|call me|i am|i'm)\s+([A-Za-z][A-Za-z .'-]{0,40})$/i);
    if (nameSet) {
      next.userName = clean(nameSet[1]).replace(/[.]+$/, "");
      return reply(next, "Very good. I will address you as " + next.userName + ".");
    }

    if (/^(what(?:'s| is) my name|who am i)\b/.test(q)) {
      if (!next.userName) return reply(next, "You have not told me your name yet. Say \"my name is\" and then your name.");
      return reply(next, "You asked me to call you " + next.userName + ".");
    }

    if (/^(what time is it|what(?:'s| is) the time|current time|time)\??$/.test(q)) {
      return reply(next, "It is " + when.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) + ".");
    }

    if (/^(what(?:'s| is) (?:the )?date|what day is it|today(?:'s date)?)\??$/.test(q)) {
      return reply(
        next,
        "Today is " +
          when.toLocaleDateString([], { weekday: "long", year: "numeric", month: "long", day: "numeric" }) +
          "."
      );
    }

    const mathExpr = looksLikeMath(spoken);
    if (mathExpr) {
      const value = evalMath(mathExpr);
      if (value === null) return reply(next, "I could not evaluate that expression.");
      return reply(next, formatNumber(value) + ".");
    }

    const conv = q.match(
      /^(?:convert |what(?:'s| is) )?(-?\d+(?:\.\d+)?)\s*([a-z/ ]+?)\s+(?:in|to|into)\s+([a-z/ ]+?)\??$/
    );
    if (conv) {
      const amount = Number(conv[1]);
      const fromUnit = conv[2].trim();
      const toUnit = conv[3].trim();
      const value = convert(amount, fromUnit, toUnit);
      if (value === null) {
        return reply(next, "I cannot convert " + fromUnit + " to " + toUnit + ".");
      }
      return reply(next, formatNumber(amount) + " " + fromUnit + " is " + formatNumber(value) + " " + toUnit + ".");
    }

    const remember = spoken.match(/^(?:remember(?: that)?|note that)\s+(.+?)\s+(?:is|are|=)\s+(.+)$/i);
    if (remember) {
      rememberFact(next, remember[1], remember[2]);
      return reply(next, "Noted. " + clean(remember[1]) + " is " + clean(remember[2]) + ".");
    }

    const recall = spoken.match(/^(?:what(?:'s| is)|who(?:'s| is)|recall|do you remember)\s+(.+?)\??$/i);
    if (recall) {
      const fact = findFact(next, recall[1].replace(/^(my|the)\s+/i, ""));
      if (fact) return reply(next, "You told me " + fact.key + " is " + fact.value + ".");
    }

    if (/^(what do you remember|list (?:my )?facts|show (?:my )?memory)\b/.test(q)) {
      if (!next.facts.length) return reply(next, "I am not holding any taught facts yet.");
      return reply(
        next,
        "You have taught me: " + next.facts.map((f) => f.key + " is " + f.value).join("; ") + "."
      );
    }

    const note = spoken.match(/^(?:note|take a note|write down|add a note)(?: that)?[:\s]+(.+)$/i);
    if (note) {
      next.notes.push(clean(note[1]));
      return reply(next, "Note saved.");
    }

    if (/^(?:show|list|read) (?:my )?notes\b/.test(q)) {
      if (!next.notes.length) return reply(next, "You have no notes.");
      return reply(next, next.notes.map((n, i) => i + 1 + ". " + n).join("\n"));
    }

    if (/^(?:clear|delete) (?:my )?notes\b/.test(q)) {
      next.notes = [];
      return reply(next, "Notes cleared.");
    }

    const remind = spoken.match(/^(?:remind me|set a reminder|timer|set a timer)\s+(?:to\s+)?(.+)$/i);
    if (remind || /^(?:remind me|set a (?:timer|reminder))\b/.test(q)) {
      const body = remind ? remind[1] : spoken;
      const ms = parseDuration(body);
      if (!ms) return reply(next, "Tell me the delay, for example \"remind me in 10 minutes to stretch\".");
      const task = clean(body.replace(/\bin\s+\d+(?:\.\d+)?\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b/i, "")).replace(/^to\s+/i, "") || "your reminder";
      const item = {
        id: "r" + when.getTime().toString(36) + Math.floor(Math.random() * 1e4).toString(36),
        text: task,
        due: when.getTime() + ms,
        done: false,
      };
      next.reminders.push(item);
      const mins = ms / 60000;
      const whenLabel = mins >= 1 ? formatNumber(mins) + " minute" + (mins === 1 ? "" : "s") : formatNumber(ms / 1000) + " seconds";
      return reply(next, "Reminder set for " + whenLabel + " from now: " + task + ".", { action: { type: "reminder", reminder: item } });
    }

    if (/^(?:show|list) (?:my )?reminders\b/.test(q)) {
      const open = next.reminders.filter((r) => !r.done);
      if (!open.length) return reply(next, "You have no open reminders.");
      return reply(
        next,
        open
          .map((r) => r.text + " at " + new Date(r.due).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }))
          .join("\n")
      );
    }

    if (/^(?:what(?:'s| is) the weather|weather|how's the weather)\b/.test(q)) {
      return reply(next, "Checking local conditions.", { action: { type: "weather" } });
    }

    const search = spoken.match(/^(?:search(?: the web)? for|look up|google)\s+(.+)$/i);
    if (search) {
      const query = clean(search[1]);
      return reply(next, "Opening a search for " + query + ".", {
        action: { type: "open", url: "https://duckduckgo.com/?q=" + encodeURIComponent(query) },
      });
    }

    const openSite = spoken.match(/^(?:open|go to)\s+(https?:\/\/\S+|[a-z0-9.-]+\.[a-z]{2,}(?:\/\S*)?)$/i);
    if (openSite) {
      let url = openSite[1];
      if (!/^https?:\/\//i.test(url)) url = "https://" + url;
      if (!/^https:\/\//i.test(url) && !/^http:\/\//i.test(url)) {
        return reply(next, "I can only open http or https addresses.");
      }
      return reply(next, "Opening " + url + ".", { action: { type: "open", url: url } });
    }

    if (/^(thank you|thanks)\b/.test(q)) {
      return reply(next, "Always, " + address(next) + ".");
    }

    if (/^(goodbye|bye|good night|shut down|go to sleep)\b/.test(q)) {
      return reply(next, "Standing by, " + address(next) + ".", { action: { type: "sleep" } });
    }

    if (/^(status|systems|are you online)\b/.test(q)) {
      const open = next.reminders.filter((r) => !r.done).length;
      const factWord = next.facts.length === 1 ? "fact" : "facts";
      const noteWord = next.notes.length === 1 ? "note" : "notes";
      const reminderWord = open === 1 ? "reminder" : "reminders";
      return reply(next, "All local systems are available. Memory holds " + next.facts.length + " " + factWord + ", " + next.notes.length + " " + noteWord + ", and " + open + " open " + reminderWord + ".");
    }

    return reply(next, "I do not have a reliable answer for that on my own.", { unanswered: true });
  }

  function dueReminders(state, nowMs) {
    const next = cloneState(state);
    const due = [];
    next.reminders.forEach((r) => {
      if (!r.done && r.due <= nowMs) {
        r.done = true;
        due.push(r);
      }
    });
    return { state: next, due: due };
  }

  const api = {
    emptyState: emptyState,
    cloneState: cloneState,
    respond: respond,
    dueReminders: dueReminders,
    evalMath: evalMath,
    convert: convert,
    greeting: greeting,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.JarvisBrain = api;
})(typeof window !== "undefined" ? window : globalThis);
