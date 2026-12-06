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

test('provider settings restore and save the exact configured models', async () => {
    const page = settingsPage(url => url.includes('embedding') ? ['saved-embed'] : ['saved-chat']);
    await page.initialize();
    assert.equal(page.elements.embeddingModelSelect.value, 'saved-embed');
    assert.deepEqual(await page.save(), { llm: { model: 'saved-chat', embedding_model: 'saved-embed' } });
});

test('saved models missing from discovery remain selectable without fuzzy replacement', async () => {
    const page = settingsPage(() => ['saved-chat-new', 'saved-embed-new']);
    await page.initialize();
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
