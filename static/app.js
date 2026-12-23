// Configuration form handling
document.getElementById('configForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const config = {};
    
    for (let [key, value] of formData.entries()) {
        const [section, field] = key.split('.');
        if (!config[section]) config[section] = {};
        config[section][field] = value;
    }
    
    try {
        const response = await fetch('/update_config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config)
        });
        const result = await response.json();
        if (result.status === 'success') {
            alert('Configuration updated successfully!');
        } else {
            alert('Error updating configuration: ' + result.message);
        }
    } catch (error) {
        alert('Error updating configuration: ' + error);
    }
});

// LLM Configuration Management
let currentLlmProvider = 'stinkyserver';
let currentLlmModel = '';
let currentSelfProvider = 'stinkyserver';
let currentSelfModel = '';
let currentEmbeddingModel = '';
let embeddingProvider = 'stinkyembed';

function toggleApiConfig(providerId) {
    document.querySelectorAll('[data-provider-config]').forEach(panel => {
        panel.style.display = panel.getAttribute('data-provider-config') === providerId ? 'block' : 'none';
    });
}

function addModelOption(select, model, selected = false) {
    const option = document.createElement('option');
    option.value = model;
    option.textContent = model || 'Select a model';
    option.selected = selected;
    select.appendChild(option);
}

async function fetchModels(providerId, preserveModel, selectId = 'llmModelSelect') {
    const modelSelect = document.getElementById(selectId);
    if (!modelSelect) return;
    if (preserveModel === undefined) {
        preserveModel = currentLlmModel || modelSelect.value || '';
    }
    modelSelect.disabled = true;
    modelSelect.innerHTML = '<option value="">Loading models...</option>';
    try {
        const response = await fetch(`/get_models/${encodeURIComponent(providerId)}`);
        const result = await response.json();
        if (result.error) throw new Error(result.error);
        const models = Array.isArray(result) ? result : [];
        if (models.length) {
            modelSelect.innerHTML = '';
            const selected = preserveModel && models.includes(preserveModel) ? preserveModel : models[0];
            models.forEach(model => addModelOption(modelSelect, model, model === selected));
            // A saved model remains selectable even if discovery omits it.
            if (preserveModel && !models.includes(preserveModel)) {
                addModelOption(modelSelect, preserveModel, true);
            }
            if (selectId === 'llmModelSelect') currentLlmModel = modelSelect.value;
            modelSelect.disabled = false;
            return;
        }
    } catch (error) {
        console.error('Error fetching generation models:', error);
    }
    // Failed/empty discovery must not erase the saved default.
    modelSelect.innerHTML = '';
    addModelOption(modelSelect, preserveModel, true);
    modelSelect.disabled = true;
}

// Function to fetch and populate embedding models
async function fetchEmbeddingModels(apiType) {
    const embeddingSelect = document.getElementById('embeddingModelSelect');
    const embeddingContainer = document.getElementById('embeddingModelContainer');
    
    // Show/hide based on API type
    if (apiType) {
        embeddingContainer.style.display = 'block';
        embeddingSelect.disabled = true; // Failed discovery must not clear config.
        embeddingSelect.innerHTML = '<option value="">Loading models...</option>';
        
        // Update the name attribute based on API type
        // embeddings are saved as [llm] defaults; the provider is [llm] embedding_provider
        embeddingSelect.name = 'llm.embedding_model';
        embeddingSelect.setAttribute('data-section', 'llm');
        embeddingSelect.setAttribute('data-key', 'embedding_model');
        
        try {
            const response = await fetch(`/get_embedding_models/${embeddingProvider || apiType}`);
            const result = await response.json();
            
            if (result.error) {
                embeddingSelect.innerHTML = `<option value="">Error: ${escapeHtml(result.error)}</option>`;
                return;
            }
            
            if (Array.isArray(result) && result.length > 0) {
                embeddingSelect.innerHTML = '<option value="">Select a model...</option>';
                result.forEach(model => {
                    const option = document.createElement('option');
                    option.value = model;
                    option.textContent = model;
                    if (model === currentEmbeddingModel) {
                        option.selected = true;
                    }
                    embeddingSelect.appendChild(option);
                });
                
                // Keep the exact saved model if it isn't advertised.
                if (currentEmbeddingModel && !embeddingSelect.value) {
                    const option = document.createElement('option');
                    option.value = currentEmbeddingModel;
                    option.textContent = currentEmbeddingModel;
                    option.selected = true;
                    embeddingSelect.appendChild(option);
                }
                embeddingSelect.disabled = false;
            } else {
                embeddingSelect.innerHTML = '<option value="">No embedding models available</option>';
            }
        } catch (error) {
            embeddingSelect.innerHTML = '<option value="">Error loading embedding models</option>';
            console.error('Error fetching embedding models:', error);
        }
    } else {
        embeddingContainer.style.display = 'none';
    }
}


// Generation provider change handler for saved defaults
document.getElementById('llmModeSelect')?.addEventListener('change', async function(e) {
    const provider = e.target.value;
    currentLlmProvider = provider;
    currentLlmModel = '';
    toggleApiConfig(provider);
    await fetchModels(provider, '');
});

// LLM model change handler for config
document.getElementById('llmModelSelect')?.addEventListener('change', function(e) {
    currentLlmModel = e.target.value;
});

function syncSelfImprovementFollowMain(enable = false) {
    const follow = document.getElementById('selfImprovementFollowMain');
    if (!follow) return;
    ['selfImprovementProvider', 'selfImprovementModel'].forEach(id => {
        const select = document.getElementById(id);
        if (select && (follow.checked || enable)) select.disabled = follow.checked;
    });
}

async function fetchSelfImprovementModels(providerId, preserveModel) {
    await fetchModels(providerId, preserveModel, 'selfImprovementModel');
    const select = document.getElementById('selfImprovementModel');
    if (select) currentSelfModel = select.value;
    syncSelfImprovementFollowMain();
}

document.getElementById('selfImprovementProvider')?.addEventListener('change', async function(e) {
    currentSelfProvider = e.target.value;
    currentSelfModel = '';
    await fetchSelfImprovementModels(currentSelfProvider, '');
});

document.getElementById('selfImprovementModel')?.addEventListener('change', function(e) {
    currentSelfModel = e.target.value;
});

document.getElementById('selfImprovementFollowMain')?.addEventListener('change', async function(e) {
    syncSelfImprovementFollowMain(true);
    if (!e.target.checked) await fetchSelfImprovementModels(currentSelfProvider, currentSelfModel);
});

// Embedding model change handler for config
document.getElementById('embeddingModelSelect')?.addEventListener('change', function(e) {
    currentEmbeddingModel = e.target.value;
});

// Thinking toggle change handler
document.getElementById('thinkingToggle')?.addEventListener('change', async function(e) {
    const value = e.target.checked ? 'on' : 'off';
    try {
        const response = await fetch('/update_config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ llm: { thinking_enabled: value } })
        });
        const result = await response.json();
        if (result.status === 'success') {
            console.log('Thinking mode:', value);
        } else {
            e.target.checked = !e.target.checked;
            alert('Error updating configuration: ' + result.message);
        }
    } catch (error) {
        e.target.checked = !e.target.checked;
        console.error('Error updating thinking mode:', error);
    }
});


// --------------------------------------------------
// naviDJ tab: prompt history, structured progress, tracklist, cancel,
// saved generation defaults; per-run provider/model overrides are rejected.
// --------------------------------------------------

const DJ_PROMPT_HISTORY_KEY = 'naviDJ_promptHistory';
const DJ_PROMPT_HISTORY_MAX = 8;

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str == null ? '' : String(str);
    return div.innerHTML;
}

function loadPromptHistory() {
    try {
        const raw = localStorage.getItem(DJ_PROMPT_HISTORY_KEY);
        return raw ? JSON.parse(raw) : [];
    } catch (e) {
        return [];
    }
}

function savePromptToHistory(prompt) {
    if (!prompt || !prompt.trim()) return;
    const trimmed = prompt.trim();
    let history = loadPromptHistory().filter(p => p !== trimmed);
    history.unshift(trimmed);
    history = history.slice(0, DJ_PROMPT_HISTORY_MAX);
    try {
        localStorage.setItem(DJ_PROMPT_HISTORY_KEY, JSON.stringify(history));
    } catch (e) {
        // localStorage unavailable (private mode, quota, etc.) - not fatal
    }
    renderPromptHistory();
}

function renderPromptHistory() {
    const container = document.getElementById('djPromptHistory');
    if (!container) return;
    const history = loadPromptHistory();
    if (history.length === 0) {
        container.innerHTML = '';
        container.classList.add('d-none');
        return;
    }
    container.classList.remove('d-none');
    container.innerHTML = '<span class="prompt-history-label">recent:</span> ' +
        history.map((p, i) => `<button type="button" class="prompt-chip" data-idx="${i}">${escapeHtml(p.length > 40 ? p.slice(0, 40) + '…' : p)}</button>`).join(' ');
    container.querySelectorAll('.prompt-chip').forEach(btn => {
        btn.addEventListener('click', () => {
            const idx = parseInt(btn.getAttribute('data-idx'), 10);
            const h = loadPromptHistory();
            const promptInput = document.getElementById('djPromptInput');
            if (h[idx] !== undefined && promptInput) {
                promptInput.value = h[idx];
                promptInput.focus();
            }
        });
    });
}

// Ordered stages naviDJ.py emits via "STAGE: <name>" marker lines.
const DJ_STAGES = [
    'Fetching Library',
    'Gathering Metadata',
    'Semantic Pre-filtering',
    'Context Analysis',
    'Selecting Focus Metadata',
    'Filtering Candidates',
    'Generating Playlist',
    'Finalizing Playlist',
    'Uploading to Server',
    'Complete'
];

// Recognizable naviDJ.py stat lines, pulled out of the raw log into a clean
// summary panel. First match wins per line.
const DJ_STAT_PATTERNS = [
    { re: /^Using LLM backend: (\S+) \(model: (.+)\)$/, label: m => `Model: ${m[1]} / ${m[2]}` },
    { re: /^Library fetch complete: (\d+) songs/, label: m => `Library: ${m[1]} songs` },
    { re: /^Gathered metadata: (\d+) artists, (\d+) genres, (\d+) albums/, label: m => `Metadata: ${m[1]} artists, ${m[2]} genres, ${m[3]} albums` },
    { re: /^Implied era detected: (.+)$/, label: m => `Era bonus: ${m[1]}` },
    { re: /^Explicit artists identified: (.+)$/, label: m => `Explicit artists: ${m[1]}` },
    { re: /^Final candidate pool: (\d+) songs/, label: m => `Candidate pool: ${m[1]} songs` },
    { re: /^Variant dedup: (.+)$/, label: m => `Dedup: ${m[1]}` },
    { re: /^Final playlist generated: (\d+) tracks/, label: m => `Generated: ${m[1]} tracks` },
    { re: /^Artist cap \([^)]*\) enforced: (.+)$/, label: m => `Artist cap: ${m[1]}` },
    { re: /^Playlist '(.+)' successfully updated on server/, label: m => `Uploaded playlist: ${m[1]}` },
];

function setupDjForm() {
    const form = document.getElementById('djForm');
    if (!form) return;

    const submitBtn = document.getElementById('djSubmitBtn');
    const cancelBtn = document.getElementById('djCancelBtn');
    const promptInput = document.getElementById('djPromptInput');
    const progressPanel = document.getElementById('djProgressPanel');
    const stageCurrentEl = document.getElementById('djStageCurrent');
    const statsEl = document.getElementById('djStats');
    const resultPanel = document.getElementById('djResultPanel');
    const resultHeading = document.getElementById('djResultHeading');
    const trackListEl = document.getElementById('djTrackList');
    const rawLogToggle = document.getElementById('djRawLogToggle');
    const outputDiv = document.getElementById('djOutput');

    renderPromptHistory();

    if (rawLogToggle && outputDiv) {
        rawLogToggle.addEventListener('click', (e) => {
            e.preventDefault();
            const hidden = outputDiv.classList.toggle('d-none');
            rawLogToggle.innerHTML = hidden ? 'show raw log &#9656;' : 'hide raw log &#9662;';
        });
    }

    let currentTaskId = null;
    let statLines = [];
    let runStartTime = null;

    function resetRunUi() {
        statLines = [];
        runStartTime = Date.now();
        if (stageCurrentEl) {
            stageCurrentEl.className = 'stage-current';
            stageCurrentEl.innerHTML = '<span class="stage-dot"></span>starting…';
        }
        if (statsEl) statsEl.innerHTML = '';
        if (progressPanel) progressPanel.classList.remove('d-none');
        if (resultPanel) resultPanel.classList.add('d-none');
        if (trackListEl) trackListEl.innerHTML = '';
        if (outputDiv) {
            outputDiv.innerHTML = '';
            outputDiv.classList.add('d-none');
        }
        if (rawLogToggle) rawLogToggle.innerHTML = 'show raw log &#9656;';
    }

    // Single cycling status line instead of a static 10-item checklist -
    // shows only the current stage, "step X/N" for progress context.
    function markStage(stageName) {
        const idx = DJ_STAGES.indexOf(stageName);
        if (idx === -1 || !stageCurrentEl) return;
        if (stageName === 'Complete') {
            const elapsed = runStartTime ? ((Date.now() - runStartTime) / 1000).toFixed(1) : null;
            stageCurrentEl.className = 'stage-current stage-complete';
            stageCurrentEl.innerHTML = `<span class="stage-dot"></span>complete${elapsed ? ` — ${elapsed}s` : ''}`;
        } else {
            stageCurrentEl.className = 'stage-current';
            stageCurrentEl.innerHTML = `<span class="stage-dot"></span>${escapeHtml(stageName)} <span class="stage-step">(${idx + 1}/${DJ_STAGES.length})</span>`;
        }
    }

    function addStat(text, isError = false) {
        if (!statsEl) return;
        const className = isError ? 'stat-chip log-error' : 'stat-chip';
        statLines.push(`<span class="${className}">${escapeHtml(text)}</span>`);
        statsEl.innerHTML = statLines.join('');
    }

    function renderTracklist(payload) {
        if (!resultPanel || !trackListEl) return;
        const tracks = (payload && payload.tracks) || [];
        const name = (payload && payload.playlist_name) || 'playlist';
        resultPanel.classList.remove('d-none');
        if (resultHeading) resultHeading.textContent = `"${name}" — ${tracks.length} tracks`;
        trackListEl.innerHTML = tracks.map(t => {
            let line = `${escapeHtml(t.title || 'Unknown title')} — ${escapeHtml(t.artist || 'Unknown artist')}`;
            if (t.album) line += ` — ${escapeHtml(t.album)}`;
            if (t.year) line += ` (${escapeHtml(t.year)})`;
            return `<li>${line}</li>`;
        }).join('');
    }

    function setRunning(isRunning) {
        if (submitBtn) {
            submitBtn.disabled = isRunning;
            submitBtn.innerHTML = isRunning
                ? '<span class="spinner-border spinner-border-sm me-2"></span>generating...'
                : '<b>generate your mix</b>';
        }
        if (cancelBtn) {
            cancelBtn.classList.toggle('d-none', !isRunning);
            cancelBtn.disabled = false;
        }
    }

    if (cancelBtn) {
        cancelBtn.addEventListener('click', async () => {
            if (!currentTaskId) return;
            cancelBtn.disabled = true;
            try {
                await fetch(`/cancel_dj/${currentTaskId}`, { method: 'POST' });
            } catch (e) {
                // Stream's onerror handler will still clean up the UI even
                // if this request itself fails.
            }
        });
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const formData = new FormData(form);
        const data = {};
        for (let [key, value] of formData.entries()) {
            if (value === '') continue; // don't send blank optional overrides
            data[key] = value;
        }

        savePromptToHistory(promptInput ? promptInput.value : '');
        resetRunUi();
        setRunning(true);

        try {
            const response = await fetch('/run_dj', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });
            const result = await response.json();

            if (!result.task_id) {
                addStat(`Error: ${result.error || 'Failed to start run.'}`, true);
                setRunning(false);
                return;
            }

            currentTaskId = result.task_id;
            const eventSource = new EventSource(`/stream/${result.task_id}`);

            eventSource.onmessage = (event) => {
                const line = event.data;

                // PLAYLIST_JSON: hidden from the raw log, rendered as a tracklist.
                const plMatch = line.match(/^PLAYLIST_JSON:\s*(.+)$/);
                if (plMatch) {
                    try {
                        renderTracklist(JSON.parse(plMatch[1]));
                    } catch (err) {
                        console.error('Failed to parse PLAYLIST_JSON', err);
                    }
                    return; // don't echo to raw log
                }

                // STAGE: marker lines drive the progress list.
                const stageMatch = line.match(/^STAGE:\s*(.+)$/);
                if (stageMatch) {
                    markStage(stageMatch[1].trim());
                }

                // Known stat lines get pulled into the summary panel.
                for (const pattern of DJ_STAT_PATTERNS) {
                    const m = line.match(pattern.re);
                    if (m) {
                        addStat(pattern.label(m));
                        break;
                    }
                }

                const isError = /^error:/i.test(line.trim());
                if (isError) addStat(line, true);

                if (outputDiv) {
                    const rendered = isError ? `<span class="log-error">${escapeHtml(line)}</span>` : escapeHtml(line);
                    const isProgressBar = (line.includes('|') && /\d+%\|/.test(line)) || line.includes('song/s');
                    if (isProgressBar) {
                        const lines = outputDiv.innerHTML.split('<br>');
                        if (lines.length > 1) {
                            lines[lines.length - 1] = rendered;
                            outputDiv.innerHTML = lines.join('<br>');
                        } else {
                            outputDiv.innerHTML = rendered + '<br>';
                        }
                    } else {
                        outputDiv.innerHTML += rendered + '<br>';
                    }
                    outputDiv.scrollTop = outputDiv.scrollHeight;
                }
            };

            eventSource.onerror = () => {
                eventSource.close();
                currentTaskId = null;
                setRunning(false);
            };
        } catch (error) {
            addStat(`Error: ${String(error)}`, true);
            setRunning(false);
        }
    });
}

// Helper function to handle script execution and output streaming
// (used for the library porter tab; the DJ tab has its own richer handler,
// see setupDjForm() below)
function handleScriptExecution(formId, outputId, endpoint) {
    document.getElementById(formId).addEventListener('submit', async (e) => {
        e.preventDefault();
        const form = e.target;
        const submitBtn = form.querySelector('button[type="submit"]');
        const outputDiv = document.getElementById(outputId);

        // Check Spotify authentication for library porter before clearing previous output
        if (formId === 'libraryForm') {
            if (!spotifyAuthStatus || !spotifyAuthStatus.authenticated) {
                const shouldContinue = confirm('You are not authenticated with Spotify. The library porter may not work correctly. Do you want to continue anyway?');
                if (!shouldContinue) {
                    return;
                }
            }
        }

        outputDiv.innerHTML = '';
        // Show output only when script is run
        outputDiv.classList.remove('d-none');

        const formData = new FormData(form);
        const data = {};
        for (let [key, value] of formData.entries()) {
            data[key] = value;
        }
        // Convert toggle switches to 'y'/'n'
        if (formId === 'libraryForm') {
            const toggleMap = [
                ['sync_starred', 'toggleSyncStarred'],
                ['sync_playlists', 'toggleSyncPlaylists'],
                ['import_liked', 'toggleImportLiked'],
                ['import_playlists', 'toggleImportPlaylists']
            ];
            toggleMap.forEach(([key, id]) => {
                const el = document.getElementById(id);
                if (el) {
                    data[key] = el.checked ? 'y' : 'n';
                }
            });
        }
        // Append selected playlists from chooser as comma-separated names
        if (formId === 'libraryForm') {
            const list = document.getElementById('playlistList');
            if (list) {
                const checked = Array.from(list.querySelectorAll('input[type="checkbox"][data-pl-name]:checked'))
                    .map(cb => cb.getAttribute('data-pl-name'));
                if (checked.length > 0) {
                    data['playlists'] = checked.join(',');
                }
            }
        }

        // Double-submit guard
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.dataset.originalText = submitBtn.dataset.originalText || submitBtn.innerHTML;
            submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>running...';
        }
        const finishRun = () => {
            if (submitBtn) {
                submitBtn.disabled = false;
                if (submitBtn.dataset.originalText) submitBtn.innerHTML = submitBtn.dataset.originalText;
            }
        };

        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });
            const result = await response.json();

            if (result.task_id) {
                const eventSource = new EventSource(`/stream/${result.task_id}`);

                eventSource.onmessage = (event) => {
                    let line = event.data;

                    // Show output if hidden (in case of async race)
                    outputDiv.classList.remove('d-none');

                    const isError = /^error:/i.test(line.trim());
                    // Detect progress bar lines (tqdm or similar)
                    const isProgressBar = (line.includes('|') && /\d+%\|/.test(line)) || line.includes('song/s') || line.includes('Building playlist:');
                    const escapedLine = escapeHtml(line);
                    const rendered = isError ? `<span class="log-error">${escapedLine}</span>` : escapedLine;

                    if (isProgressBar) {
                        // Overwrite the last line
                        const lines = outputDiv.innerHTML.split('<br>');
                        if (lines.length > 1) {
                            lines[lines.length - 1] = rendered;
                            outputDiv.innerHTML = lines.join('<br>');
                        } else {
                            outputDiv.innerHTML = rendered + '<br>';
                        }
                    } else {
                        // Normal output: append as new line
                        outputDiv.innerHTML += rendered + '<br>';
                    }
                    outputDiv.scrollTop = outputDiv.scrollHeight;
                };

                eventSource.onerror = () => {
                    eventSource.close();
                    finishRun();
                };
            } else {
                finishRun();
                if (result.error) {
                    outputDiv.classList.remove('d-none');
                    outputDiv.innerHTML += `<span class="log-error">Error: ${escapeHtml(result.error)}</span><br>`;
                }
            }
        } catch (error) {
            outputDiv.classList.remove('d-none');
            outputDiv.innerHTML += `<span class="log-error">Error: ${escapeHtml(error)}</span><br>`;
            finishRun();
        }
    });
}

// Set up form handlers
setupDjForm();
handleScriptExecution('libraryForm', 'libraryOutput', '/run_library');

// Make Enter in the DJ prompt textarea submit the form
document.getElementById('djPromptInput').addEventListener('keydown', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        document.getElementById('djForm').requestSubmit();
    }
});

// Bootstrap tab handling
var triggerTabList = [].slice.call(document.querySelectorAll('a[data-bs-toggle="tab"]'))
triggerTabList.forEach(function (triggerEl) {
    var tabTrigger = new bootstrap.Tab(triggerEl)
    triggerEl.addEventListener('click', function (event) {
        event.preventDefault()
        tabTrigger.show()
    })
}) 

// Config dropdown triangle rotation
const configSection = document.getElementById('configSection');
const configTriangle = document.getElementById('configTriangle');
const configHeader = document.querySelector('[data-bs-target="#configSection"]');
if (configSection && configTriangle) {
    const setConfigExpanded = expanded => {
        configTriangle.style.transform = expanded ? 'rotate(90deg)' : 'rotate(0deg)';
        if (configHeader) configHeader.setAttribute('aria-expanded', String(expanded));
    };
    configSection.addEventListener('show.bs.collapse', () => setConfigExpanded(true));
    configSection.addEventListener('hide.bs.collapse', () => setConfigExpanded(false));
    // Set initial state
    setConfigExpanded(configSection.classList.contains('show'));
    configHeader?.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            configHeader.click();
        }
    });
}

// DJ options dropdown triangle rotation and collapse logic
const djOptionsCollapse = document.getElementById('djOptionsCollapse');
const djOptionsTriangle = document.getElementById('djOptionsTriangle');
const djOptionsHeader = document.getElementById('djOptionsHeader');
if (djOptionsCollapse && djOptionsTriangle && djOptionsHeader) {
    const setDjOptionsExpanded = expanded => {
        djOptionsTriangle.style.transform = expanded ? 'rotate(90deg)' : 'rotate(0deg)';
        djOptionsHeader.setAttribute('aria-expanded', String(expanded));
    };
    djOptionsCollapse.addEventListener('show.bs.collapse', () => setDjOptionsExpanded(true));
    djOptionsCollapse.addEventListener('hide.bs.collapse', () => setDjOptionsExpanded(false));
    // Set initial state
    setDjOptionsExpanded(djOptionsCollapse.classList.contains('show'));
    // By default, collapse on small screens
    if (window.matchMedia('(max-width: 767px)').matches) {
        const bsCollapse = bootstrap.Collapse.getOrCreateInstance(djOptionsCollapse, { toggle: false });
        djOptionsCollapse.classList.remove('show');
        bsCollapse.hide();
        setDjOptionsExpanded(false);
    }
    djOptionsHeader.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            djOptionsHeader.click();
        }
    });
}

// Spotify Authentication Management
let spotifyAuthStatus = null;
let playlistsLoaded = false;

async function maybeLoadOwnedPlaylists() {
    const chooser = document.getElementById('playlistChooser');
    const list = document.getElementById('playlistList');
    const search = document.getElementById('playlistSearch');
    const selectAll = document.getElementById('selectAllPlaylists');
    const manual = document.getElementById('playlistManualInput');
    if (!chooser || !list) return;
    if (!spotifyAuthStatus || !spotifyAuthStatus.authenticated) {
        chooser.style.display = 'none';
        if (manual) manual.style.display = '';
        return;
    }
    if (playlistsLoaded && list.children.length > 0) {
        chooser.style.display = 'block';
        if (manual) manual.style.display = 'none';
        return;
    }
    try {
        const resp = await fetch('/spotify/playlists');
        const data = await resp.json();
        if (Array.isArray(data)) {
            list.innerHTML = '';
            data.forEach(pl => {
                const id = `pl_${pl.id}`;
                const name = String(pl.name || '');
                const row = document.createElement('div');
                row.className = 'form-check';
                row.dataset.filterText = name.toLowerCase();

                const checkbox = document.createElement('input');
                checkbox.className = 'form-check-input';
                checkbox.type = 'checkbox';
                checkbox.id = id;
                checkbox.dataset.plName = name;

                const label = document.createElement('label');
                label.className = 'form-check-label';
                label.htmlFor = id;
                label.append(document.createTextNode(`${name} `));

                const count = document.createElement('span');
                count.className = 'text-muted';
                count.textContent = `(${pl.tracks_total || 0})`;
                label.append(count);

                row.append(checkbox, label);
                list.appendChild(row);
            });
            chooser.style.display = 'block';
            if (manual) manual.style.display = 'none';
            playlistsLoaded = true;

            // Search filter
            if (search) {
                search.addEventListener('input', () => {
                    const q = search.value.toLowerCase().trim();
                    Array.from(list.children).forEach(row => {
                        const t = row.dataset.filterText || '';
                        row.style.display = t.includes(q) ? '' : 'none';
                    });
                });
            }
            // Select all
            if (selectAll) {
                selectAll.addEventListener('change', () => {
                    const visibleBoxes = Array.from(list.querySelectorAll('input[type="checkbox"]'))
                        .filter(cb => cb.closest('.form-check').style.display !== 'none');
                    visibleBoxes.forEach(cb => cb.checked = selectAll.checked);
                });
            }
        }
    } catch (e) {
        // Silently ignore; chooser stays hidden
        if (manual) manual.style.display = '';
    }
}

// Function to check Spotify authentication status
async function checkSpotifyAuth() {
    const authStatus = document.getElementById('spotifyAuthStatus');
    const authText = document.getElementById('spotifyAuthText');
    const authSpinner = document.getElementById('spotifyAuthSpinner');
    const loginBtn = document.getElementById('spotifyLoginBtn');
    const logoutBtn = document.getElementById('spotifyLogoutBtn');
    const userInfo = document.getElementById('spotifyUserInfo');
    const userName = document.getElementById('spotifyUserName');

    // Show spinner
    authSpinner.classList.remove('d-none');
    authText.textContent = 'checking authentication...';

    try {
        const response = await fetch('/spotify/auth_status');
        const result = await response.json();
        spotifyAuthStatus = result;

        if (result.authenticated) {
            authText.textContent = 'authenticated with spotify';
            authText.className = 'text-success';
            loginBtn.classList.add('d-none');
            logoutBtn.classList.remove('d-none');
            userInfo.classList.remove('d-none');
            userName.textContent = result.user || 'Unknown User';
        } else {
            authText.textContent = result.error || 'not authenticated';
            authText.className = 'text-warning';
            loginBtn.classList.remove('d-none');
            logoutBtn.classList.add('d-none');
            userInfo.classList.add('d-none');
        }
    } catch (error) {
        authText.textContent = 'error checking authentication';
        authText.className = 'text-danger';
        loginBtn.classList.remove('d-none');
        logoutBtn.classList.add('d-none');
        userInfo.classList.add('d-none');
    } finally {
        authSpinner.classList.add('d-none');
    }
}

// Spotify login handler
document.getElementById('spotifyLoginBtn')?.addEventListener('click', async function() {
    const loginBtn = document.getElementById('spotifyLoginBtn');
    const originalText = loginBtn.innerHTML;
    
    loginBtn.disabled = true;
    loginBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>connecting...';
    
    try {
        const response = await fetch('/spotify/login');
        const result = await response.json();
        
        if (result.auth_url) {
            // Redirect to Spotify authorization in the same window
            window.location.href = result.auth_url;
        } else {
            alert('Error: ' + (result.error || 'Failed to get authorization URL'));
            loginBtn.disabled = false;
            loginBtn.innerHTML = originalText;
        }
    } catch (error) {
        alert('Error connecting to Spotify: ' + error);
        loginBtn.disabled = false;
        loginBtn.innerHTML = originalText;
    }
});

// Spotify logout handler
document.getElementById('spotifyLogoutBtn')?.addEventListener('click', async function() {
    const logoutBtn = document.getElementById('spotifyLogoutBtn');
    const originalText = logoutBtn.innerHTML;
    
    logoutBtn.disabled = true;
    logoutBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>logging out...';
    
    try {
        const response = await fetch('/spotify/logout', { method: 'POST' });
        const result = await response.json();
        
        if (result.status === 'success') {
            playlistsLoaded = false;
            await checkSpotifyAuth();
            await maybeLoadOwnedPlaylists();
        } else {
            alert('Error logging out: ' + (result.error || 'Unknown error'));
        }
    } catch (error) {
        alert('Error logging out: ' + error);
    } finally {
        logoutBtn.disabled = false;
        logoutBtn.innerHTML = originalText;
    }
});

// Check Spotify auth status when library tab is shown
document.querySelector('a[href="#libraryTab"]')?.addEventListener('click', function() {
    // Small delay to ensure tab is visible
    setTimeout(async () => {
        await checkSpotifyAuth();
        await maybeLoadOwnedPlaylists();
    }, 100);
});

// --------------------------------------------------
// history tab: naviDJ runs from every caller, each expandable with
// tracklist, decision log, and a web-only feedback box.
// --------------------------------------------------

const HISTORY_SOURCE_LABELS = { web: 'web/manual', cli: 'cli', cron: 'cron', auto: 'auto' };

function historySourceLabel(entry) {
    const source = entry.source || 'web';
    return HISTORY_SOURCE_LABELS[source] || source;
}

function historyLatestHtml(entries) {
    const groups = [
        ['manual', entry => ['web', 'cli'].includes(entry.source || 'web')],
        ['cron', entry => entry.source === 'cron'],
        ['auto', entry => entry.source === 'auto'],
    ];
    return groups.map(([label, matches]) => {
        const entry = entries.find(matches);
        if (!entry) return '';
        const prompt = (entry.prompt || '').slice(0, 100);
        return `<div class="history-meta history-latest"><b>latest ${label}:</b> [${escapeHtml(historySourceLabel(entry))}] ${escapeHtml(entry.playlist_name || 'playlist')} · ${escapeHtml(new Date(entry.timestamp).toLocaleString())} · ${escapeHtml(entry.llm_model || '')} · ${escapeHtml(prompt)}</div>`;
    }).join('');
}

function renderHistoryTracklist(tracks) {
    return (tracks || []).map(t => {
        const primary = `${escapeHtml(t.title || 'Unknown title')} — ${escapeHtml(t.artist || 'Unknown artist')}`;
        const metadata = [];
        if (t.album) metadata.push(t.album);
        if (t.year) metadata.push(`(${t.year})`);
        const secondary = metadata.map(escapeHtml).join(' ');
        return `<li><span class="track-primary">${primary}</span>${secondary ? ` <span class="track-secondary">— ${secondary}</span>` : ''}</li>`;
    }).join('');
}

function renderHistoryEntry(entry, isLatest = false) {
    const panel = document.createElement('div');
    panel.className = 'dj-panel history-entry';

    const failed = entry.success === false
        ? ' <span class="log-error">failed</span>' : '';
    const source = historySourceLabel(entry);
    const prompt = entry.prompt || '';
    const promptHtml = prompt.length <= 140
        ? `<div>${escapeHtml(prompt)}</div>`
        : `<details><summary>${escapeHtml(prompt.slice(0, 140) + '…')}</summary><div>${escapeHtml(prompt)}</div></details>`;
    const logHtml = (entry.log || []).map(escapeHtml).join('<br>');
    const hasFeedback = !!(entry.feedback && entry.feedback.text);
    const feedbackOpen = isLatest ? ' open' : '';

    panel.innerHTML = `
        <h6>${escapeHtml(entry.playlist_name || 'playlist')} — ${escapeHtml(entry.track_count)} tracks${failed}</h6>
        <div class="history-meta"><span class="badge text-bg-secondary">${escapeHtml(source)}</span> · ${escapeHtml(new Date(entry.timestamp).toLocaleString())} · ${escapeHtml(entry.llm_provider || entry.llm_mode || '')} / ${escapeHtml(entry.llm_model || '')}</div>
        <div><span class="form-label">prompt</span>${promptHtml}</div>
        <details><summary>tracklist (${escapeHtml(entry.track_count)})</summary>
            <ol class="track-list">${renderHistoryTracklist(entry.tracks)}</ol>
        </details>
        <details><summary>decision log</summary>
            <div class="output-container history-log">${logHtml}</div>
        </details>
        <details class="history-feedback-box"${feedbackOpen}>
            <summary>your feedback${hasFeedback ? ' · saved' : ''}</summary>
            <textarea class="form-control history-feedback mt-2" rows="3" aria-label="feedback for ${escapeHtml(entry.playlist_name || 'playlist')}"></textarea>
            <div class="mt-2 d-flex gap-2 align-items-center">
                <button type="button" class="btn btn-primary btn-sm history-feedback-save">save feedback</button>
                <span class="history-feedback-status"></span>
            </div>
        </details>`;

    const textarea = panel.querySelector('.history-feedback');
    const saveBtn = panel.querySelector('.history-feedback-save');
    const status = panel.querySelector('.history-feedback-status');
    textarea.value = entry.feedback ? entry.feedback.text : '';
    if (entry.feedback) {
        status.textContent = `saved ${new Date(entry.feedback.at).toLocaleString()}`;
    }

    saveBtn.addEventListener('click', async () => {
        const text = textarea.value.trim();
        status.classList.remove('log-error');
        if (!text) {
            status.classList.add('log-error');
            status.textContent = 'feedback cannot be empty';
            return;
        }
        saveBtn.disabled = true;
        status.textContent = 'saving...';
        try {
            const resp = await fetch(`/playlist_history/${encodeURIComponent(entry.id)}/feedback`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text })
            });
            const result = await resp.json();
            if (resp.ok) {
                status.textContent = 'saved just now';
            } else {
                status.classList.add('log-error');
                status.textContent = result.error || 'failed to save';
            }
        } catch (err) {
            status.classList.add('log-error');
            status.textContent = String(err);
        } finally {
            saveBtn.disabled = false;
        }
    });

    return panel;
}

function selfImprovementOverviewHtml(overview) {
    let content;
    if (!overview || overview.status === 'no_runs') {
        content = '<div class="history-meta">no self-improvement runs recorded yet.</div>';
    } else if (overview.status === 'error') {
        content = `<div class="log-error">${escapeHtml(overview.error || 'could not load self-improvement overview')}</div>`;
    } else {
        const thinking = overview.thinking || {};
        const guidance = overview.guidance || {};
        const diff = overview.diff || {};
        const when = overview.run_at ? new Date(overview.run_at).toLocaleString() : 'unknown time';
        const hash = guidance.hash ? String(guidance.hash).slice(0, 12) : '';
        const status = String(overview.status || 'unknown').replace(/_/g, ' ');
        const parts = [
            escapeHtml(status),
            escapeHtml(when),
            escapeHtml(overview.model || ''),
            `thinking ${escapeHtml(thinking.requested || '')}`,
            `${escapeHtml(overview.feedback_count || 0)} feedback`,
            `guidance v${escapeHtml(guidance.version || 0)}${hash ? ' · ' + escapeHtml(hash) : ''}`,
            `+${escapeHtml(diff.added || 0)} ~${escapeHtml(diff.updated || 0)} -${escapeHtml(diff.retired || 0)}`,
        ];
        content = `<div class="history-meta">${parts.join(' · ')}</div>`;
    }
    return `<div class="self-improvement-overview"><div class="self-improvement-title">last self-improvement</div>${content}</div>`;
}

async function loadSelfImprovementOverview() {
    const container = document.getElementById('selfImprovementOverview');
    if (!container) return;
    try {
        const response = await fetch('/self_improvement/last_run');
        const overview = await response.json();
        container.innerHTML = selfImprovementOverviewHtml(overview);
    } catch (err) {
        container.innerHTML = `<div class="log-error">${escapeHtml('error loading self-improvement overview: ' + err)}</div>`;
    }
}

async function loadPlaylistHistory() {
    const container = document.getElementById('historyList');
    if (!container) return;
    await loadSelfImprovementOverview();
    try {
        const resp = await fetch('/playlist_history');
        const entries = await resp.json();
        container.innerHTML = '';
        if (!Array.isArray(entries) || entries.length === 0) {
            container.innerHTML = '<div class="history-meta">no playlist runs yet — generate a mix and it will show up here.</div>';
            return;
        }
        container.innerHTML = historyLatestHtml(entries);
        entries.forEach((entry, index) => container.appendChild(renderHistoryEntry(entry, index === 0)));
    } catch (err) {
        container.innerHTML = `<div class="log-error">${escapeHtml('error loading history: ' + err)}</div>`;
    }
}

// Refetch on every activation so newly completed runs appear.
document.querySelector('a[href="#historyTab"]')?.addEventListener('click', function() {
    setTimeout(loadPlaylistHistory, 100);
});

if (typeof setInterval === 'function') {
    setInterval(() => {
        const tab = document.getElementById('historyTab');
        if (tab && tab.classList.contains('show')) loadSelfImprovementOverview();
    }, 30000);
}

// Check auth status on page load if we're on the library tab
document.addEventListener('DOMContentLoaded', function() {
    // Initialize LLM configuration on page load
    async function initializeLlmConfig() {
        const llmModeSelect = document.getElementById('llmModeSelect');
        if (llmModeSelect) {
            const llmModelSelect = document.getElementById('llmModelSelect');
            currentLlmProvider = llmModeSelect.value || currentLlmProvider;
            currentLlmModel = llmModelSelect ? llmModelSelect.value : '';
            const selfProviderSelect = document.getElementById('selfImprovementProvider');
            const selfModelSelect = document.getElementById('selfImprovementModel');
            const selfFollow = document.getElementById('selfImprovementFollowMain');
            if (selfProviderSelect) currentSelfProvider = selfProviderSelect.value || currentSelfProvider;
            if (selfModelSelect) currentSelfModel = selfModelSelect.value || '';
            syncSelfImprovementFollowMain();
            toggleApiConfig(currentLlmProvider);

            try {
                const response = await fetch('/get_config');
                const config = await response.json();
                if (config.llm && config.llm.provider) {
                    currentLlmProvider = config.llm.provider;
                    llmModeSelect.value = currentLlmProvider;
                    toggleApiConfig(currentLlmProvider);
                }
                if (config.llm && config.llm.model) {
                    currentLlmModel = config.llm.model;
                }
                if (config.llm && config.llm.embedding_provider) {
                    embeddingProvider = config.llm.embedding_provider;
                }
                const thinkingToggle = document.getElementById('thinkingToggle');
                if (thinkingToggle && config.llm && config.llm.thinking_enabled) {
                    thinkingToggle.checked = config.llm.thinking_enabled.toLowerCase() === 'on';
                }
                if (config.llm && config.llm.embedding_model) {
                    currentEmbeddingModel = config.llm.embedding_model;
                } else if (embeddingProvider === 'ollama' && config.ollama) {
                    currentEmbeddingModel = config.ollama.embedding_model || '';
                } else if (embeddingProvider === 'openai' && config.openai) {
                    currentEmbeddingModel = config.openai.embedding_model || '';
                }
                if (config.llm && selfProviderSelect) {
                    if (config.llm.self_improvement_provider) {
                        currentSelfProvider = config.llm.self_improvement_provider;
                        selfProviderSelect.value = currentSelfProvider;
                    }
                    if (config.llm.self_improvement_model !== undefined) {
                        currentSelfModel = config.llm.self_improvement_model || '';
                    }
                    if (selfFollow && config.llm.self_improvement_follow_main !== undefined) {
                        selfFollow.checked = config.llm.self_improvement_follow_main === 'on' || config.llm.self_improvement_follow_main === true;
                    }
                    const selfThinking = document.getElementById('selfImprovementThinking');
                    if (selfThinking && config.llm.self_improvement_thinking !== undefined) {
                        selfThinking.value = config.llm.self_improvement_thinking;
                    }
                    syncSelfImprovementFollowMain(true);
                }
                await fetchModels(currentLlmProvider);
                if (selfProviderSelect && !(selfFollow && selfFollow.checked)) {
                    await fetchSelfImprovementModels(currentSelfProvider, currentSelfModel);
                }
                await fetchEmbeddingModels(currentLlmProvider);
            } catch (error) {
                console.error('Error initializing LLM config:', error);
                syncSelfImprovementFollowMain(true);
                await fetchModels(currentLlmProvider);
                if (selfProviderSelect && !(selfFollow && selfFollow.checked)) {
                    await fetchSelfImprovementModels(currentSelfProvider, currentSelfModel);
                }
                await fetchEmbeddingModels(currentLlmProvider);
            }
        }
    }
    
    // Initialize LLM configuration
    initializeLlmConfig();
    
    // Check for auth success/error messages in URL
    const urlParams = new URLSearchParams(window.location.search);
    const spotifyAuth = urlParams.get('spotify_auth');
    if (spotifyAuth === 'success') {
        // Switch to library tab if not already there
        const libraryTabLink = document.querySelector('a[href="#libraryTab"]');
        const libraryTab = document.getElementById('libraryTab');
        if (libraryTabLink && libraryTab) {
            // Activate the library tab
            const tab = new bootstrap.Tab(libraryTabLink);
            tab.show();
        }
        
        setTimeout(checkSpotifyAuth, 500);
        // Clear the URL parameter
        const newUrl = window.location.pathname;
        window.history.replaceState({}, document.title, newUrl);
    } else if (spotifyAuth === 'error') {
        alert('Spotify authentication failed. Please try again.');
        // Clear the URL parameter
        const newUrl = window.location.pathname;
        window.history.replaceState({}, document.title, newUrl);
    }
    
    // Check auth status if we're on the library tab
    const libraryTab = document.getElementById('libraryTab');
    if (libraryTab && libraryTab.classList.contains('show')) {
        (async () => {
            await checkSpotifyAuth();
            await maybeLoadOwnedPlaylists();
        })();
    }
});

// Lossless upload tab
(function () {
    const form = document.getElementById('uploadForm');
    if (!form) return;
    const $ = id => document.getElementById(id);
    const input = $('musicFiles'), dropzone = $('uploadDropzone'), button = $('uploadSubmit');
    const selection = $('uploadSelection'), summary = $('uploadSelectionSummary'), fileList = $('uploadFileList');
    const progressPanel = $('uploadProgressPanel'), stage = $('uploadStage');
    const progress = $('uploadProgress'), bar = $('uploadProgressBar'), stats = $('uploadStats');
    const resultPanel = $('uploadResultPanel'), results = $('uploadResults'), notes = $('uploadNotes');
    const rawToggle = $('uploadRawLogToggle'), output = $('uploadOutput');
    const REASONS = { skipped: 'already in the library' };

    const formatBytes = bytes => {
        const units = ['B', 'KB', 'MB', 'GB'];
        let i = 0;
        while (bytes >= 1024 && i < units.length - 1) { bytes /= 1024; i++; }
        return `${bytes.toFixed(i ? 1 : 0)} ${units[i]}`;
    };
    const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

    function setStage(message, state = '') {
        stage.className = 'stage-current' + (state ? ` stage-${state}` : '');
        stage.innerHTML = `<span class="stage-dot"></span>${escapeHtml(message)}`;
    }

    function renderSelection() {
        const files = Array.from(input.files);
        selection.classList.toggle('d-none', !files.length);
        dropzone.classList.remove('needs-files');
        fileList.innerHTML = '';
        files.forEach(file => {
            const li = document.createElement('li');
            li.innerHTML = `<span class="file-name">${escapeHtml(file.name)}</span>` +
                `<span class="file-size">${formatBytes(file.size)}</span>`;
            fileList.appendChild(li);
        });
        const total = files.reduce((sum, file) => sum + file.size, 0);
        summary.textContent = `${plural(files.length, 'file')} selected · ${formatBytes(total)}`;
    }

    function addResult(status, name, reason) {
        resultPanel.classList.remove('d-none');
        const li = document.createElement('li');
        const detail = reason || REASONS[status];
        li.innerHTML = `<span class="status-badge status-${status}">${status}</span>` +
            `<span><span class="file-name">${escapeHtml(name)}</span>` +
            (detail ? ` <span class="file-reason">${escapeHtml(detail)}</span>` : '') + '</span>';
        results.appendChild(li);
    }

    function addNote(message) {
        resultPanel.classList.remove('d-none');
        notes.classList.remove('d-none');
        const div = document.createElement('div');
        div.textContent = message;
        notes.appendChild(div);
    }

    function log(line) {
        output.textContent += line + '\n';
        output.scrollTop = output.scrollHeight;
    }

    function fail(message) {
        progress.classList.add('d-none');
        setStage(message, 'error');
        log(message);
        button.disabled = false;
    }

    input.addEventListener('change', renderSelection);
    $('uploadClear').addEventListener('click', event => {
        event.preventDefault();
        input.value = '';
        renderSelection();
    });
    ['dragenter', 'dragover'].forEach(name => dropzone.addEventListener(name, event => {
        event.preventDefault();
        dropzone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach(name => dropzone.addEventListener(name, event => {
        event.preventDefault();
        dropzone.classList.remove('dragover');
    }));
    dropzone.addEventListener('drop', event => {
        if (event.dataTransfer?.files?.length) {
            input.files = event.dataTransfer.files;
            renderSelection();
        }
    });
    rawToggle.addEventListener('click', event => {
        event.preventDefault();
        const hidden = output.classList.toggle('d-none');
        rawToggle.innerHTML = hidden ? 'show raw log &#9656;' : 'hide raw log &#9662;';
    });

    function listen(taskId, total) {
        let processed = 0;
        setStage(`validating and importing · 0 of ${total}`);
        const stream = new EventSource(`/stream/${encodeURIComponent(taskId)}`);
        stream.onmessage = event => {
            const line = event.data;
            if (line.startsWith('IMPORT_JSON:')) {
                stream.close();
                button.disabled = false;
                input.value = '';
                renderSelection();
                let counts = null;
                try { counts = JSON.parse(line.slice('IMPORT_JSON:'.length)); } catch { /* shown below */ }
                if (!counts) return setStage('finished, but the summary could not be read. see the raw log.', 'error');
                stats.innerHTML = ['imported', 'skipped', 'failed']
                    .map(key => `<span class="stat-chip stat-${key}">${counts[key]} ${key}</span>`).join('');
                stats.classList.remove('d-none');
                setStage(counts.failed ? 'import finished with errors' : 'import finished',
                    counts.failed ? 'error' : 'complete');
                return;
            }
            log(line);
            const match = line.match(/^(imported|skipped|failed): (\S+)(?: \((.*)\))?$/);
            if (match) {
                processed += 1;
                addResult(match[1], match[2].replace(/^\d{4}-/, ''), match[3]);
                setStage(`validating and importing · ${processed} of ${total}`);
            } else if (/^(Navidrome scan|Warning|Retained|Import interrupted|Imported, but)/.test(line)) {
                addNote(line);
            }
        };
        stream.onerror = () => {
            stream.close();
            button.disabled = false;
            setStage('connection lost. the server may still be importing; check the server before retrying.', 'error');
        };
    }

    form.addEventListener('submit', event => {
        event.preventDefault();
        if (button.disabled) return;
        const files = Array.from(input.files);
        if (!files.length) {
            dropzone.classList.add('needs-files');
            return;
        }
        button.disabled = true;
        output.textContent = '';
        results.innerHTML = '';
        notes.innerHTML = '';
        notes.classList.add('d-none');
        resultPanel.classList.add('d-none');
        stats.classList.add('d-none');
        progressPanel.classList.remove('d-none');
        progress.classList.remove('d-none');
        bar.style.width = '0%';
        setStage(`uploading ${plural(files.length, 'file')}`);

        const xhr = new XMLHttpRequest();
        xhr.open('POST', '/upload_music');
        xhr.responseType = 'json';
        xhr.upload.onprogress = e => {
            if (!e.lengthComputable) return;
            const percent = Math.round((e.loaded / e.total) * 100);
            bar.style.width = `${percent}%`;
            setStage(`uploading ${plural(files.length, 'file')} · ${percent}%`);
        };
        xhr.onerror = () => fail('upload failed. check the connection and try again.');
        xhr.onload = () => {
            const data = xhr.response || {};
            if (xhr.status !== 202) return fail(data.message || `upload failed (HTTP ${xhr.status}).`);
            progress.classList.add('d-none');
            listen(data.task_id, files.length);
        };
        xhr.send(new FormData(form));
    });
})();

if ('serviceWorker' in navigator && window.location.protocol === 'https:') {
  window.addEventListener('load', function() {
    navigator.serviceWorker.register('/static/service-worker.js').then(function(registration) {
      // Registration successful
    }, function(err) {
      // Registration failed
      console.warn('ServiceWorker registration failed: ', err);
    });
  });
}
