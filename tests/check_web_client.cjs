// Dependency-free DOM and response regression checks; run with Node.js.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attributes = {};
    this.events = {};
    this.className = '';
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener(name, callback) { this.events[name] = callback; }
}

const nodes = new Map();
const document = {
  createElement: tag => new Element(tag),
  createTextNode: text => ({ text }),
  addEventListener() {},
  getElementById(id) {
    if (!nodes.has(id)) nodes.set(id, new Element('div'));
    return nodes.get(id);
  },
  querySelectorAll: () => [],
};
const context = vm.createContext({ document, console, fetch: null });
const source = process.argv[2];
vm.runInContext(fs.readFileSync(source, 'utf8'), context);

function snapshot(node) {
  const result = {};
  for (const [key, value] of Object.entries(node)) {
    if (['events', 'classList', 'children'].includes(key)) continue;
    result[key] = value;
  }
  result.events = Object.keys(node.events || {});
  result.children = (node.children || []).map(snapshot);
  return result;
}

const reaction = {
  rxn_id: 'rxn12345', ec: '1.2.3.4', name: '<unsafe>', definition: 'example',
  cofactor_tags: 'NADH:+1', written_opposite_to_label: true,
};
context.renderTypeReactions({
  transformation: { transformation_id: 'T00001', human_label: 'example', signature: '+aldehyde, -alcohol' },
  reactions: [reaction], total: 2, offset: 0, limit: 1,
});
const hit = {
  ...reaction, rank: 1, score: .8, drfp_tanimoto: .7, hybrid_cosine: .6,
  transformation_id: 'T00001', match_scope: 'same_type',
};
context.renderSimilarResults({
  seed: { transformation_id: 'T00001', human_label: 'example', signature: '+aldehyde', cofactor_tags: [] },
  metric: 'substrate', hits: [hit], broadened: true, candidate_pool_size: 2,
});
const rendered = Object.fromEntries([...nodes].map(([key, node]) => [key, snapshot(node)]));
assert.ok(JSON.stringify(rendered).includes('<unsafe>')); // textContent, without HTML parsing.
const rows = document.getElementById('similar-table-wrap').children[0].children[1].children;
assert.equal(rows.length, 1);
assert.equal(rows[0].children[2].children[0].textContent, '0.8000');
context.renderSimilarResults({ seed: { signature: '' }, metric: 'drfp', hits: [], candidate_pool_size: 0 });
assert.equal(document.getElementById('similar-table-wrap').children[0].tag, 'p');

(async () => {
  const requests = [];
  context.fetch = async (url, options) => {
    requests.push({ url, options });
    return { ok: true, json: async () => ({ result: 1 }) };
  };
  assert.equal((await context.apiGet('/get')).result, 1);
  assert.equal((await context.apiPost('/post', { example: 2 })).result, 1);
  assert.equal(requests[1].options.body, '{"example":2}');
  context.fetch = async () => ({ ok: false, json: async () => ({ error: 'specific error' }) });
  await assert.rejects(context.apiGet('/error'), /specific error/);
  context.fetch = async () => ({ ok: false, json: async () => ({}) });
  await assert.rejects(context.apiPost('/error', {}), /Request failed/);
  console.log(JSON.stringify({ rendered, requests }));
})().catch(error => { console.error(error); process.exitCode = 1; });
