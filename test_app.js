// Dependency-free settings regressions: node --test test_app.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const source = fs.readFileSync(path.join(__dirname, 'static/app.js'), 'utf8');

function settingsPage(models) {
    // Only the DOM surface used by settings; unrelated tabs are absent.
    const element = () => ({
        listeners: {}, style: {}, disabled: true, options: [],
        addEventListener(name, fn) { this.listeners[name] = fn; },
        setAttribute() {},
        set innerHTML(text) { this.options = [{ value: '', selected: false }]; },
        get innerHTML() { return this.textContent || ''; },
        appendChild(option) {
            if (option.selected) this.options.forEach(o => o.selected = false);
            this.options.push(option);
        },
        get value() { return (this.options.find(o => o.selected) || this.options[0] || {}).value || ''; },
    });
    const elements = Object.fromEntries([
        'configForm', 'libraryForm', 'djPromptInput', 'llmModeSelect',
        'llmModelSelect', 'embeddingModelSelect', 'embeddingModelContainer',
    ].map(id => [id, element()]));
    elements.llmModeSelect.options = [{ value: 'chat' }];
    const ready = [];
    let saved;
    const context = vm.createContext({
        document: {
            getElementById: id => elements[id] || null,
            createElement: tag => tag === 'option' ? {} : element(),
            querySelectorAll: () => [],
            querySelector: () => null,
            addEventListener: (name, fn) => ready.push(fn),
        },
        window: { location: { search: '' } }, navigator: {},
        URLSearchParams, console: { error() {} }, alert() {},
        FormData: class {
            *entries() {
                for (const [id, name] of [
                    ['llmModelSelect', 'llm.model'],
                    ['embeddingModelSelect', 'llm.embedding_model'],
                ]) {
                    if (!elements[id].disabled) yield [name, elements[id].value];
                }
            }
        },
        fetch: async (url, options) => {
            if (url === '/update_config') {
                saved = JSON.parse(options.body);
                return { json: async () => ({ status: 'success' }) };
            }
            if (url === '/get_config') return { json: async () => ({
                llm: { model: 'saved-chat', embedding_provider: 'embed', embedding_model: 'saved-embed' },
            }) };
            return { json: async () => models(url) };
        },
    });
    vm.runInContext(source, context);
    return {
        elements, context,
        async initialize() {
            ready.forEach(fn => fn());
            await new Promise(setImmediate);
        },
        async save() {
            await elements.configForm.listeners.submit({ preventDefault() {}, target: elements.configForm });
            return saved;
        },
    };
}

test('generation model and embedding settings save as defaults', async () => {
    const page = settingsPage(url => url.includes('embedding') ? ['saved-embed'] : ['saved-chat']);
    await page.initialize();
    assert.equal(page.elements.llmModelSelect.value, 'saved-chat');
    assert.equal(page.elements.llmModelSelect.disabled, false);
    assert.equal(page.elements.embeddingModelSelect.value, 'saved-embed');
    assert.deepEqual(await page.save(), { llm: { model: 'saved-chat', embedding_model: 'saved-embed' } });
});

test('saved generation model remains selected when discovery omits it', async () => {
    const page = settingsPage(() => ['saved-chat-new', 'saved-embed-new']);
    await page.initialize();
    assert.equal(page.elements.llmModelSelect.value, 'saved-chat');
    assert.equal(page.elements.llmModelSelect.disabled, false);
    assert.deepEqual(await page.save(), { llm: { model: 'saved-chat', embedding_model: 'saved-embed' } });
});

test('failed or empty discovery omits model fields from settings submissions', async () => {
    for (const models of [
        () => ({ error: 'offline' }),
        () => [],
        () => { throw new Error('network unavailable'); },
    ]) {
        const page = settingsPage(models);
        await page.initialize();
        assert.equal(page.elements.llmModelSelect.disabled, true);
        assert.equal(page.elements.llmModelSelect.value, 'saved-chat');
        assert.equal(page.elements.embeddingModelSelect.disabled, true);
        assert.deepEqual(await page.save(), {});
    }
});

test('loading model fields are not submitted', async () => {
    const page = settingsPage(() => new Promise(() => {}));
    const chat = vm.runInContext("fetchModels('chat')", page.context);
    const embed = vm.runInContext("fetchEmbeddingModels('chat')", page.context);
    // Let fetch resolve, leaving both model responses pending.
    await new Promise(setImmediate);
    assert.deepEqual(await page.save(), {});
    // No timers or open handles are created by the intentionally pending promises.
    void chat;
    void embed;
});

test('history latest strip labels manual, cron, and auto runs', () => {
    const page = settingsPage(() => []);
    const entries = [
        { source: 'web', playlist_name: 'Manual', timestamp: '2026-12-22T00:00:00Z', llm_model: 'qwen', prompt: 'manual prompt' },
        { source: 'cron', playlist_name: 'Daily Mix', timestamp: '2026-12-22T01:00:00Z', llm_model: 'qwen', prompt: 'cron prompt' },
        { source: 'auto', playlist_name: 'Auto', timestamp: '2026-12-22T02:00:00Z', llm_model: 'qwen', prompt: 'auto prompt' },
    ];
    const html = vm.runInContext(`historyLatestHtml(${JSON.stringify(entries)})`, page.context);
    assert.match(html, /latest manual/);
    assert.match(html, /latest cron/);
    assert.match(html, /latest auto/);
    assert.match(html, /web\/manual/);
    assert.match(html, /Daily Mix/);
});

test('follow main toggles independent picker disabled state', () => {
    const page = settingsPage(() => []);
    for (const id of ['selfImprovementFollowMain', 'selfImprovementProvider', 'selfImprovementModel']) {
        page.elements[id] = page.context.document.createElement('div');
    }
    const follow = page.elements.selfImprovementFollowMain;
    follow.checked = true;
    vm.runInContext('syncSelfImprovementFollowMain(true)', page.context);
    assert.equal(page.elements.selfImprovementProvider.disabled, true);
    assert.equal(page.elements.selfImprovementModel.disabled, true);
    follow.checked = false;
    vm.runInContext('syncSelfImprovementFollowMain(true)', page.context);
    assert.equal(page.elements.selfImprovementProvider.disabled, false);
    assert.equal(page.elements.selfImprovementModel.disabled, false);
});

test('PWA manifest icons match declared dimensions and page links', () => {
    const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, 'static/manifest.json'), 'utf8'));
    for (const icon of manifest.icons) {
        const png = fs.readFileSync(path.join(__dirname, icon.src.replace(/^\//, '')));
        const [width, height] = icon.sizes.split('x').map(Number);
        assert.equal(png.readUInt32BE(16), width);
        assert.equal(png.readUInt32BE(20), height);
    }
    const page = fs.readFileSync(path.join(__dirname, 'templates/index.html'), 'utf8');
    assert.match(page, /favicon\.ico/);
    assert.match(page, /apple-touch-icon\.png/);
    assert.match(page, /manifest\.json/);
});

test('advanced settings and compact history feedback hooks are present', () => {
    const template = fs.readFileSync(path.join(__dirname, 'templates/index.html'), 'utf8');
    assert.match(template, /<details class="config-section mb-3 advanced-config">/);
    assert.match(template, /<summary>advanced configuration<\/summary>/);
    assert.match(template, /aria-expanded="false" aria-controls="djOptionsCollapse"/);
    assert.match(source, /history-feedback-box/);
    assert.match(source, /track-secondary/);
});

test('self improvement overview renders latest run summary', () => {
    const page = settingsPage(() => []);
    const overview = {
        status: 'ok', run_at: '2026-12-23T00:00:00Z', model: 'provider/model',
        thinking: { requested: 'on' }, feedback_count: 2,
        guidance: { version: 3, hash: 'abcdef123456' },
        diff: { added: 1, updated: 2, retired: 0 },
    };
    const html = vm.runInContext(`selfImprovementOverviewHtml(${JSON.stringify(overview)})`, page.context);
    assert.match(html, /self-improvement-overview/);
    assert.match(html, /last self-improvement/);
    assert.match(html, /provider\/model/);
    assert.match(html, /guidance v3/);
    assert.match(html, /\+1 ~2 -0/);
    const empty = vm.runInContext("selfImprovementOverviewHtml({status: 'no_runs'})", page.context);
    assert.match(empty, /no self-improvement runs/);
});
