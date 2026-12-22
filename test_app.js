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
