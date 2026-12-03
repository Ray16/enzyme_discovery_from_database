"use strict";

// Security: All DOM nodes are constructed strictly via document.createElement,
// textContent, replaceChildren, and appendChild (no raw HTML injection sinks).

const EXAMPLES = {
  rxn05123: {
    mode: "rxn_id",
    rxn_id: "rxn05123",
    rxn_smiles: "",
  },
  glutarate_amp: {
    mode: "rxn_smiles",
    rxn_id: "",
    // Glutarate + Cadaverine + ATP -> N-(5-aminopentyl)glutaramate + AMP + PPi
    rxn_smiles:
      "O=C([O-])CCCC(=O)[O-].[NH3+]CCCCC[NH3+].Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O>>O=C([O-])CCCC(=O)NCCCCC[NH3+].Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])[O-])[C@@H](O)[C@H]1O.O=P([O-])([O-])OP(=O)([O-])O",
  },
  glutarate_adp: {
    mode: "rxn_smiles",
    rxn_id: "",
    // Glutarate + Cadaverine + ATP -> N-(5-aminopentyl)glutaramate + ADP + Pi
    rxn_smiles:
      "O=C([O-])CCCC(=O)[O-].[NH3+]CCCCC[NH3+].Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O>>O=C([O-])CCCC(=O)NCCCCC[NH3+].Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)([O-])OP(=O)([O-])[O-])[C@@H](O)[C@H]1O.O=P([O-])([O-])O",
  },
  alcohol_ox: {
    mode: "rxn_smiles",
    rxn_id: "",
    // Ethanol + NAD+ -> Acetaldehyde + NADH
    rxn_smiles:
      "CCO.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1>>CC=O.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1",
  },
};

const state = {
  includePlus: [],
  includeMinus: [],
  typesOffset: 0,
  typesLimit: 25,
  activeTid: "",
  rxnOffset: 0,
  rxnLimit: 25,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function showError(msg) {
  const banner = document.getElementById("error-banner");
  if (!msg) {
    banner.classList.add("hidden");
    banner.textContent = "";
    return;
  }
  banner.textContent = msg;
  banner.classList.remove("hidden");
}

async function apiGet(url) {
  showError("");
  const resp = await fetch(url, { headers: { Accept: "application/json" } });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

async function apiPost(url, payload) {
  showError("");
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

function renderSignatureBadges(signature) {
  const wrap = el("div", "type-meta");
  if (!signature || signature.startsWith("(")) {
    wrap.appendChild(el("span", "badge badge-neutral", signature || "(no FG change)"));
    return wrap;
  }
  for (const rawPart of signature.split(",")) {
    const part = rawPart.trim();
    if (!part) continue;
    const cls = part.startsWith("+")
      ? "badge badge-plus"
      : part.startsWith("-")
      ? "badge badge-minus"
      : "badge badge-neutral";
    wrap.appendChild(el("span", cls, part));
  }
  return wrap;
}

function renderCofactorBadges(cofStr) {
  const wrap = el("div", "type-meta");
  if (!cofStr) return wrap;
  for (const item of cofStr.split(";")) {
    const trimmed = item.trim();
    if (!trimmed) continue;
    wrap.appendChild(el("span", "badge badge-cof", trimmed));
  }
  return wrap;
}

function switchTab(tabName) {
  const isTypes = tabName === "types";
  document.getElementById("panel-types").classList.toggle("hidden", !isTypes);
  document.getElementById("panel-similar").classList.toggle("hidden", isTypes);

  const btnTypes = document.getElementById("tab-btn-types");
  const btnSim = document.getElementById("tab-btn-similar");
  btnTypes.classList.toggle("active", isTypes);
  btnTypes.setAttribute("aria-selected", String(isTypes));
  btnSim.classList.toggle("active", !isTypes);
  btnSim.setAttribute("aria-selected", String(!isTypes));
}

function setSeedMode(mode) {
  const radios = document.querySelectorAll('input[name="seed-mode"]');
  for (const r of radios) {
    r.checked = r.value === mode;
  }
  const isId = mode === "rxn_id";
  document.getElementById("seed-id-group").classList.toggle("hidden", !isId);
  document.getElementById("seed-smiles-group").classList.toggle("hidden", isId);
}

function renderTokenChips() {
  const container = document.getElementById("active-token-chips");
  container.replaceChildren();
  const addChip = (tok, sign) => {
    const chip = el("span", sign > 0 ? "badge badge-plus" : "badge badge-minus");
    chip.appendChild(document.createTextNode((sign > 0 ? "+" : "-") + tok + " "));
    const rm = el("button", "chip-remove", "×");
    rm.type = "button";
    rm.setAttribute("aria-label", "Remove token " + tok);
    rm.addEventListener("click", () => {
      if (sign > 0) {
        state.includePlus = state.includePlus.filter((t) => t !== tok);
      } else {
        state.includeMinus = state.includeMinus.filter((t) => t !== tok);
      }
      renderTokenChips();
    });
    chip.appendChild(rm);
    container.appendChild(chip);
  };
  for (const t of state.includePlus) addChip(t, 1);
  for (const t of state.includeMinus) addChip(t, -1);
}

async function loadStats() {
  try {
    const stats = await apiGet("/api/stats");
    const bar = document.getElementById("stats-bar");
    bar.textContent =
      stats.n_transformation_types.toLocaleString() +
      " transformation types · " +
      stats.n_reactions_classified.toLocaleString() +
      " classified reactions · " +
      stats.n_rxnfp_available.toLocaleString() +
      " RXNFP-aligned";

    const plusSel = document.getElementById("token-plus-select");
    const minusSel = document.getElementById("token-minus-select");
    plusSel.replaceChildren();
    minusSel.replaceChildren();
    for (const tok of stats.tokens) {
      plusSel.appendChild(el("option", "", tok));
      minusSel.appendChild(el("option", "", tok));
    }

    const cofSels = [
      document.getElementById("type-cofactor"),
      document.getElementById("rxn-filter-cofactor"),
    ];
    for (const sel of cofSels) {
      sel.replaceChildren();
      const anyOpt = el("option", "", "Any cofactor");
      anyOpt.value = "";
      sel.appendChild(anyOpt);
      for (const c of stats.cofactors) {
        const opt = el("option", "", c.tag + " (" + c.count + ")");
        opt.value = c.tag;
        sel.appendChild(opt);
      }
    }
  } catch (err) {
    showError(err.message);
  }
}

async function fetchTypes(resetOffset) {
  if (resetOffset) state.typesOffset = 0;
  const params = new URLSearchParams();
  const q = document.getElementById("type-query").value.trim();
  const cof = document.getElementById("type-cofactor").value;
  const dirAg = document.getElementById("type-dir-agnostic").checked;
  if (q) params.set("q", q);
  if (cof) params.set("cofactor_tag", cof);
  if (state.includePlus.length) params.set("include_plus", state.includePlus.join(","));
  if (state.includeMinus.length) params.set("include_minus", state.includeMinus.join(","));
  params.set("direction_agnostic", String(dirAg));
  params.set("limit", String(state.typesLimit));
  params.set("offset", String(state.typesOffset));

  try {
    const data = await apiGet("/api/types?" + params.toString());
    renderTypesList(data);
  } catch (err) {
    showError(err.message);
  }
}

function renderTypesList(data) {
  document.getElementById("types-heading").textContent =
    "Transformation Types (" + data.total.toLocaleString() + " matched)";
  const list = document.getElementById("types-list");
  list.replaceChildren();

  if (!data.items.length) {
    list.appendChild(el("p", "hint", "No transformation types matched the current filters."));
  } else {
    for (const item of data.items) {
      const row = el("div", "type-row");
      const main = el("div", "type-main");

      const titleLine = el("div", "type-title-line");
      titleLine.appendChild(el("span", "type-id", item.transformation_id));
      titleLine.appendChild(el("span", "type-label", item.human_label));
      if (item.top_ec3) {
        const ecText =
          "EC " +
          item.top_ec3 +
          (item.top_ec3_frac !== null && item.top_ec3_frac !== undefined
            ? " (" + Math.round(item.top_ec3_frac * 100) + "%)"
            : "");
        titleLine.appendChild(el("span", "badge badge-ec", ecText));
      }
      main.appendChild(titleLine);
      main.appendChild(renderSignatureBadges(item.signature));
      if (item.cofactor_summary) {
        main.appendChild(renderCofactorBadges(item.cofactor_summary));
      }

      const actions = el("div", "type-actions");
      actions.appendChild(el("span", "count-pill", item.n_reactions.toLocaleString() + " rxns"));
      const browseBtn = el("button", "btn-secondary", "Browse reactions");
      browseBtn.type = "button";
      browseBtn.addEventListener("click", () => openTypeReactions(item.transformation_id));
      actions.appendChild(browseBtn);

      row.appendChild(main);
      row.appendChild(actions);
      list.appendChild(row);
    }
  }

  const pag = document.getElementById("types-pagination");
  pag.replaceChildren();
  const start = data.total === 0 ? 0 : data.offset + 1;
  const end = Math.min(data.offset + data.limit, data.total);
  pag.appendChild(el("span", "", start + "–" + end + " of " + data.total));
  if (data.offset > 0) {
    const prev = el("button", "btn-ghost", "Prev");
    prev.type = "button";
    prev.addEventListener("click", () => {
      state.typesOffset = Math.max(0, state.typesOffset - state.typesLimit);
      fetchTypes(false);
    });
    pag.appendChild(prev);
  }
  if (data.offset + data.limit < data.total) {
    const next = el("button", "btn-ghost", "Next");
    next.type = "button";
    next.addEventListener("click", () => {
      state.typesOffset += state.typesLimit;
      fetchTypes(false);
    });
    pag.appendChild(next);
  }
}

async function openTypeReactions(tid) {
  state.activeTid = tid;
  state.rxnOffset = 0;
  document.getElementById("rxn-filter-text").value = "";
  document.getElementById("rxn-filter-ec").value = "";
  document.getElementById("rxn-filter-cofactor").value = "";
  await fetchTypeReactions();
  document.getElementById("type-reactions-card").scrollIntoView({ behavior: "smooth" });
}

async function fetchTypeReactions() {
  if (!state.activeTid) return;
  const params = new URLSearchParams();
  const text = document.getElementById("rxn-filter-text").value.trim();
  const ec = document.getElementById("rxn-filter-ec").value.trim();
  const cof = document.getElementById("rxn-filter-cofactor").value;
  if (text) params.set("text", text);
  if (ec) params.set("ec", ec);
  if (cof) params.set("cofactor_tag", cof);
  params.set("limit", String(state.rxnLimit));
  params.set("offset", String(state.rxnOffset));

  try {
    const data = await apiGet(
      "/api/types/" + encodeURIComponent(state.activeTid) + "/reactions?" + params.toString()
    );
    renderTypeReactions(data);
  } catch (err) {
    showError(err.message);
  }
}

function renderTypeReactions(data) {
  const card = document.getElementById("type-reactions-card");
  card.classList.remove("hidden");
  const t = data.transformation;
  document.getElementById("rxn-drawer-title").textContent =
    t.transformation_id + " — " + t.human_label + " (" + data.total + " reactions)";
  document.getElementById("rxn-drawer-sub").textContent = "Canonical signature: " + t.signature;

  const wrap = document.getElementById("type-reactions-list");
  wrap.replaceChildren();
  if (!data.reactions.length) {
    wrap.appendChild(el("p", "hint", "No reactions match the current sub-filters."));
  } else {
    const table = el("table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["Reaction ID", "EC", "Name / Definition", "Cofactors", "Dir", "Action"]) {
      hr.appendChild(el("th", "", h));
    }
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = el("tbody");
    for (const r of data.reactions) {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", r.rxn_id));
      tr.appendChild(el("td", "mono", r.ec || "—"));

      const defTd = el("td", "def-cell");
      defTd.appendChild(el("div", "type-label", r.name || "(unnamed)"));
      if (r.definition) {
        defTd.appendChild(el("div", "hint", r.definition));
      }
      tr.appendChild(defTd);

      const cofTd = el("td");
      cofTd.appendChild(renderCofactorBadges(r.cofactor_tags));
      tr.appendChild(cofTd);

      tr.appendChild(
        el("td", "", r.written_opposite_to_label ? "Flipped" : "Aligned")
      );

      const actTd = el("td");
      const simBtn = el("button", "btn-chip", "Find similar");
      simBtn.type = "button";
      simBtn.addEventListener("click", () => {
        switchTab("similar");
        setSeedMode("rxn_id");
        document.getElementById("seed-rxn-id").value = r.rxn_id;
        runSimilarSearch();
      });
      actTd.appendChild(simBtn);
      tr.appendChild(actTd);

      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
  }

  const pag = document.getElementById("rxn-pagination");
  pag.replaceChildren();
  const start = data.total === 0 ? 0 : data.offset + 1;
  const end = Math.min(data.offset + data.limit, data.total);
  pag.appendChild(el("span", "", start + "–" + end + " of " + data.total));
  if (data.offset > 0) {
    const prev = el("button", "btn-ghost", "Prev");
    prev.type = "button";
    prev.addEventListener("click", () => {
      state.rxnOffset = Math.max(0, state.rxnOffset - state.rxnLimit);
      fetchTypeReactions();
    });
    pag.appendChild(prev);
  }
  if (data.offset + data.limit < data.total) {
    const next = el("button", "btn-ghost", "Next");
    next.type = "button";
    next.addEventListener("click", () => {
      state.rxnOffset += state.rxnLimit;
      fetchTypeReactions();
    });
    pag.appendChild(next);
  }
}

async function runClassify() {
  const smi = document.getElementById("classify-smiles").value.trim();
  if (!smi) {
    showError("Please enter a reaction SMILES.");
    return;
  }
  try {
    const data = await apiPost("/api/classify", { rxn_smiles: smi, limit: 25, offset: 0 });
    const box = document.getElementById("classify-result");
    box.replaceChildren();
    box.classList.remove("hidden");
    const c = data.classification;

    if (c.status !== "ok") {
      box.appendChild(el("div", "type-label", "Not classified (status: " + c.status + ")"));
      return;
    }

    const head = el("div", "type-title-line");
    head.appendChild(
      el("span", "type-id", c.transformation_id || "Novel transformation")
    );
    head.appendChild(el("span", "type-label", c.human_label || c.signature));
    if (c.written_opposite_to_label) {
      head.appendChild(el("span", "badge badge-neutral", "Direction flipped to match DB"));
    }
    box.appendChild(head);
    box.appendChild(renderSignatureBadges(c.signature));

    const cofEntries = Object.entries(c.cofactor_tags || {});
    if (cofEntries.length) {
      const cofWrap = el("div", "type-meta");
      for (const [tag, val] of cofEntries) {
        cofWrap.appendChild(
          el("span", "badge badge-cof", tag + ":" + (val > 0 ? "+" + val : val))
        );
      }
      box.appendChild(cofWrap);
    }

    const actRow = el("div", "actions");
    if (c.transformation_id) {
      const browseBtn = el(
        "button",
        "btn-secondary",
        "Browse " + data.total_matches + " DB reactions in " + c.transformation_id
      );
      browseBtn.type = "button";
      browseBtn.addEventListener("click", () => openTypeReactions(c.transformation_id));
      actRow.appendChild(browseBtn);
    }
    const simBtn = el("button", "btn-primary", "Rank similar reactions");
    simBtn.type = "button";
    simBtn.addEventListener("click", () => {
      switchTab("similar");
      setSeedMode("rxn_smiles");
      document.getElementById("seed-rxn-smiles").value = smi;
      runSimilarSearch();
    });
    actRow.appendChild(simBtn);
    box.appendChild(actRow);
  } catch (err) {
    showError(err.message);
  }
}

async function runSimilarSearch() {
  const mode = document.querySelector('input[name="seed-mode"]:checked').value;
  const rxnId = mode === "rxn_id" ? document.getElementById("seed-rxn-id").value.trim() : "";
  const rxnSmiles =
    mode === "rxn_smiles" ? document.getElementById("seed-rxn-smiles").value.trim() : "";
  const metric = document.getElementById("sim-metric").value;
  const topK = parseInt(document.getElementById("sim-topk").value, 10);
  const sameCofactor = document.getElementById("sim-same-cofactor").checked;
  const broaden = document.getElementById("sim-broaden").checked;

  if (mode === "rxn_id" && !rxnId) {
    showError("Please enter a ModelSEED reaction ID (e.g. rxn05123).");
    return;
  }
  if (mode === "rxn_smiles" && !rxnSmiles) {
    showError("Please enter a custom reaction SMILES.");
    return;
  }

  try {
    const data = await apiPost("/api/similar", {
      rxn_id: rxnId,
      rxn_smiles: rxnSmiles,
      metric: metric,
      top_k: topK,
      same_cofactor: sameCofactor,
      broaden: broaden,
    });
    renderSimilarResults(data);
  } catch (err) {
    showError(err.message);
  }
}

function renderSimilarResults(data) {
  const sumCard = document.getElementById("similar-summary");
  sumCard.replaceChildren();
  sumCard.classList.remove("hidden");

  const s = data.seed;
  const grid = el("div", "summary-grid");
  const titleLine = el("div", "type-title-line");
  titleLine.appendChild(
    el("span", "type-id", s.transformation_id || "Novel transformation")
  );
  titleLine.appendChild(el("span", "type-label", s.human_label || s.signature));
  if (s.rxn_id) {
    titleLine.appendChild(el("span", "badge badge-neutral", "Seed: " + s.rxn_id));
  }
  if (s.ec) {
    titleLine.appendChild(el("span", "badge badge-ec", "EC " + s.ec));
  }
  titleLine.appendChild(
    el(
      "span",
      "badge badge-neutral",
      s.direction_aligned ? "Direction flipped → canonical" : "Direction already canonical"
    )
  );
  if (data.broadened) {
    titleLine.appendChild(el("span", "badge badge-ec", "Broadened fallback active"));
  }
  grid.appendChild(titleLine);
  grid.appendChild(renderSignatureBadges(s.signature));

  const metaLine = el("div", "type-meta");
  metaLine.appendChild(
    el(
      "span",
      "hint",
      "Candidate pool: " +
        data.candidate_pool_size.toLocaleString() +
        " reactions · Metric: " +
        data.metric.toUpperCase()
    )
  );
  if (s.cofactor_tags && s.cofactor_tags.length) {
    for (const tag of s.cofactor_tags) {
      metaLine.appendChild(el("span", "badge badge-cof", tag));
    }
  }
  grid.appendChild(metaLine);
  sumCard.appendChild(grid);

  const resCard = document.getElementById("similar-results");
  resCard.classList.remove("hidden");
  document.getElementById("similar-results-heading").textContent =
    "Top " + data.hits.length + " Similar Reactions (" + data.metric.toUpperCase() + ")";

  const wrap = document.getElementById("similar-table-wrap");
  wrap.replaceChildren();

  if (!data.hits.length) {
    wrap.appendChild(
      el(
        "p",
        "hint",
        "No matching candidates found. Try disabling 'Match cofactor tag' or enabling 'Broaden fallback'."
      )
    );
    return;
  }

  const table = el("table");
  const thead = el("thead");
  const hr = el("tr");
  for (const h of [
    "#",
    "Reaction ID",
    "Score",
    "DRFP / Hybrid",
    "EC",
    "Name / Definition",
    "Cofactors",
    "Scope",
  ]) {
    hr.appendChild(el("th", "", h));
  }
  thead.appendChild(hr);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const hit of data.hits) {
    const tr = el("tr");
    tr.appendChild(el("td", "", String(hit.rank)));

    const idTd = el("td", "mono");
    idTd.appendChild(el("div", "", hit.rxn_id));
    if (hit.transformation_id) {
      idTd.appendChild(el("div", "hint", hit.transformation_id));
    }
    tr.appendChild(idTd);

    const scTd = el("td", "score-cell");
    scTd.appendChild(el("div", "score-num", hit.score.toFixed(4)));
    const bar = document.createElement("progress");
    bar.className = "sim-bar";
    bar.max = 1;
    bar.value = Math.max(0, Math.min(1, hit.score));
    scTd.appendChild(bar);
    tr.appendChild(scTd);

    tr.appendChild(
      el("td", "mono", hit.drfp_tanimoto.toFixed(3) + " / " + hit.hybrid_cosine.toFixed(3))
    );
    tr.appendChild(el("td", "mono", hit.ec || "—"));

    const defTd = el("td", "def-cell");
    defTd.appendChild(el("div", "type-label", hit.name || "(unnamed)"));
    if (hit.definition) {
      defTd.appendChild(el("div", "hint", hit.definition));
    }
    tr.appendChild(defTd);

    const cofTd = el("td");
    cofTd.appendChild(renderCofactorBadges(hit.cofactor_tags));
    tr.appendChild(cofTd);

    const scopeTd = el("td");
    scopeTd.appendChild(
      el(
        "span",
        hit.match_scope === "same_type" ? "badge badge-plus" : "badge badge-ec",
        hit.match_scope
      )
    );
    tr.appendChild(scopeTd);

    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
}

function init() {
  document.getElementById("tab-btn-types").addEventListener("click", () => switchTab("types"));
  document.getElementById("tab-btn-similar").addEventListener("click", () => switchTab("similar"));

  document.getElementById("add-plus-btn").addEventListener("click", () => {
    const tok = document.getElementById("token-plus-select").value;
    if (tok && !state.includePlus.includes(tok)) {
      state.includePlus.push(tok);
      renderTokenChips();
    }
  });
  document.getElementById("add-minus-btn").addEventListener("click", () => {
    const tok = document.getElementById("token-minus-select").value;
    if (tok && !state.includeMinus.includes(tok)) {
      state.includeMinus.push(tok);
      renderTokenChips();
    }
  });

  document.getElementById("type-search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    fetchTypes(true);
  });
  document.getElementById("type-reset-btn").addEventListener("click", () => {
    document.getElementById("type-query").value = "";
    document.getElementById("type-cofactor").value = "";
    document.getElementById("type-dir-agnostic").checked = true;
    state.includePlus = [];
    state.includeMinus = [];
    renderTokenChips();
    fetchTypes(true);
  });

  document.getElementById("rxn-drawer-close").addEventListener("click", () => {
    document.getElementById("type-reactions-card").classList.add("hidden");
  });
  document.getElementById("rxn-filter-form").addEventListener("submit", (e) => {
    e.preventDefault();
    state.rxnOffset = 0;
    fetchTypeReactions();
  });

  document.getElementById("classify-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runClassify();
  });
  for (const btn of document.querySelectorAll(".example-classify")) {
    btn.addEventListener("click", () => {
      const ex = EXAMPLES[btn.dataset.example];
      if (ex) {
        document.getElementById("classify-smiles").value = ex.rxn_smiles;
        runClassify();
      }
    });
  }

  for (const r of document.querySelectorAll('input[name="seed-mode"]')) {
    r.addEventListener("change", () => setSeedMode(r.value));
  }
  for (const btn of document.querySelectorAll(".example-sim")) {
    btn.addEventListener("click", () => {
      const ex = EXAMPLES[btn.dataset.example];
      if (!ex) return;
      setSeedMode(ex.mode);
      if (ex.mode === "rxn_id") {
        document.getElementById("seed-rxn-id").value = ex.rxn_id;
      } else {
        document.getElementById("seed-rxn-smiles").value = ex.rxn_smiles;
        if (document.getElementById("sim-metric").value === "rxnfp") {
          document.getElementById("sim-metric").value = "hybrid";
        }
      }
      runSimilarSearch();
    });
  }
  document.getElementById("similar-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runSimilarSearch();
  });

  loadStats();
  fetchTypes(true);
}

document.addEventListener("DOMContentLoaded", init);
