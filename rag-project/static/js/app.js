(() => {
    "use strict";

    const state = {
        currentResult: window.__INITIAL_RESULT__ || null,
        currentDocument: window.__INITIAL_DOCUMENT__ || null,
        currentPipeline: null,
        currentExtractionMs: null,
        vectorStats: window.__VECTOR_STATS__ || { total_documents: 0, total_chunks: 0 },
        indexedDocuments: window.__INDEXED_DOCUMENTS__ || [],
        modelInventory: window.__MODEL_INVENTORY__ || null,
        executionMode: (window.__RAG_DEFAULTS__ && window.__RAG_DEFAULTS__.default_mode) || "offline",
        selectedEmbeddingModel: (window.__RAG_DEFAULTS__ && window.__RAG_DEFAULTS__.embedding_model) || "BAAI/bge-small-en-v1.5",
        selectedLlmModel: "",
        voiceGender: "men", // "men" | "women"
        voiceTone: "professional", // "professional" | "natural"
        selectedVoiceModel: "",
        characters: window.__CHARACTERS__ || [],
        selectedCharacterId: window.__DEFAULT_CHARACTER_ID__ || "ramakant",
        characterRig: window.__INITIAL_RIG__ || null,
        lastRagAnswer: "",
        answerWordSpans: [],
        currentAudioUrl: null,
        activeAudioPlayer: null,
        viewMode: "chunks", // "chunks" | "json" | "cleaned" | "embeddings" | "pages"
        wrapLines: true,
        isBusy: false,
    };

    const el = {
        sidebar: document.getElementById("sidebar"),
        sidebarToggle: document.getElementById("sidebar-toggle"),
        sidebarBackdrop: document.getElementById("sidebar-backdrop"),
        sidebarTabFiles: document.getElementById("sidebar-tab-files"),
        sidebarTabIndex: document.getElementById("sidebar-tab-index"),
        sidebarPanelFiles: document.getElementById("sidebar-panel-files"),
        sidebarPanelIndex: document.getElementById("sidebar-panel-index"),
        sidebarIndexCount: document.getElementById("sidebar-index-count"),
        fileList: document.getElementById("file-list"),
        indexedList: document.getElementById("indexed-list"),
        fileFilter: document.getElementById("file-filter"),
        navFileCount: document.getElementById("nav-file-count"),
        navRuntimeBadge: document.getElementById("nav-runtime-badge"),
        navDbDocs: document.getElementById("nav-db-docs"),
        navDbChunks: document.getElementById("nav-db-chunks"),
        modeOfflineBtn: document.getElementById("mode-offline-btn"),
        modeOnlineBtn: document.getElementById("mode-online-btn"),
        voiceGenderMenBtn: document.getElementById("voice-gender-men-btn"),
        voiceGenderWomenBtn: document.getElementById("voice-gender-women-btn"),
        voiceToneSelect: document.getElementById("voice-tone-select"),
        voiceModelSelect: document.getElementById("voice-model-select"),
        voiceAutoSpeak: document.getElementById("voice-auto-speak"),
        voicePreviewBtn: document.getElementById("voice-preview-btn"),
        characterStageCard: document.getElementById("character-stage-card"),
        characterViewport: document.getElementById("character-viewport"),
        characterCanvas: document.getElementById("character-canvas"),
        characterCaptions: document.getElementById("character-captions"),
        characterDisplayName: document.getElementById("character-display-name"),
        characterRoleLabel: document.getElementById("character-role-label"),
        characterLivePill: document.getElementById("character-live-pill"),
        characterSelect: document.getElementById("character-select"),
        characterPhotoInput: document.getElementById("character-photo-input"),
        characterUploadBtn: document.getElementById("character-upload-btn"),
        scanAllBtn: document.getElementById("scan-all-btn"),
        refreshIndexBtn: document.getElementById("refresh-index-btn"),
        scanSummary: document.getElementById("scan-summary"),
        uploadForm: document.getElementById("upload-form"),
        pdfInput: document.getElementById("pdf-input"),
        chooseFileBtn: document.getElementById("choose-file-btn"),
        chunkSizeInput: document.getElementById("chunk-size-input"),
        chunkOverlapInput: document.getElementById("chunk-overlap-input"),
        autoIndexCheckbox: document.getElementById("auto-index-checkbox"),
        rerunPipelineBtn: document.getElementById("rerun-pipeline-btn"),
        previewChunksBtn: document.getElementById("preview-chunks-btn"),
        statusBanner: document.getElementById("status-banner"),
        stepExtract: document.getElementById("step-extract"),
        stepExtractTime: document.getElementById("step-extract-time"),
        stepExtractDetail: document.getElementById("step-extract-detail"),
        stepChunk: document.getElementById("step-chunk"),
        stepChunkTime: document.getElementById("step-chunk-time"),
        stepChunkDetail: document.getElementById("step-chunk-detail"),
        stepEmbed: document.getElementById("step-embed"),
        stepEmbedTime: document.getElementById("step-embed-time"),
        stepEmbedDetail: document.getElementById("step-embed-detail"),
        stepStore: document.getElementById("step-store"),
        stepStoreTime: document.getElementById("step-store-time"),
        stepStoreDetail: document.getElementById("step-store-detail"),
        metaFilename: document.getElementById("meta-filename"),
        metaDocId: document.getElementById("meta-doc-id"),
        metaStatus: document.getElementById("meta-status"),
        metaTotalTime: document.getElementById("meta-total-time"),
        metaPages: document.getElementById("meta-pages"),
        metaChars: document.getElementById("meta-chars"),
        metaChunks: document.getElementById("meta-chunks"),
        metaAvgChunk: document.getElementById("meta-avg-chunk"),
        metaEmbedDim: document.getElementById("meta-embed-dim"),
        metaEmbedCount: document.getElementById("meta-embed-count"),
        metaDbTotal: document.getElementById("meta-db-total"),
        metaDbDocs: document.getElementById("meta-db-docs"),
        viewerSubtitle: document.getElementById("viewer-subtitle"),
        viewerEmpty: document.getElementById("viewer-empty"),
        rawTextOutput: document.getElementById("raw-text-output"),
        pageListOutput: document.getElementById("page-list-output"),
        embeddingsOutput: document.getElementById("embeddings-output"),
        chunkFilterBar: document.getElementById("chunk-filter-bar"),
        chunkFilterInput: document.getElementById("chunk-filter-input"),
        chunkFilterCount: document.getElementById("chunk-filter-count"),
        modeChunksBtn: document.getElementById("mode-chunks"),
        modeJsonBtn: document.getElementById("mode-json"),
        modeCleanedBtn: document.getElementById("mode-cleaned"),
        modeEmbeddingsBtn: document.getElementById("mode-embeddings"),
        modePagesBtn: document.getElementById("mode-pages"),
        wrapToggleBtn: document.getElementById("wrap-toggle-btn"),
        copyTextBtn: document.getElementById("copy-text-btn"),
        vectorSearchForm: document.getElementById("vector-search-form"),
        vectorQueryInput: document.getElementById("vector-query-input"),
        searchDocFilter: document.getElementById("search-doc-filter"),
        searchTopkSelect: document.getElementById("search-topk-select"),
        searchGenerateAnswer: document.getElementById("search-generate-answer"),
        vectorSearchBtn: document.getElementById("vector-search-btn"),
        searchLatencyBadge: document.getElementById("search-latency-badge"),
        ragAnswerPanel: document.getElementById("rag-answer-panel"),
        ragasEvaluationPanel: document.getElementById("ragas-evaluation-panel"),
        searchResultsContainer: document.getElementById("search-results-container"),
    };

    function formatBytes(bytes) {
        if (!Number.isFinite(bytes) || bytes <= 0) {
            return "0 B";
        }
        const units = ["B", "KB", "MB", "GB"];
        const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
        const value = bytes / Math.pow(1024, idx);
        return `${value.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
    }

    function formatNumber(num) {
        return Number(num || 0).toLocaleString();
    }

    function formatMs(ms) {
        if (!Number.isFinite(ms)) return "0 ms";
        return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(1)} ms`;
    }

    function showStatus(message, variant = "info") {
        el.statusBanner.textContent = message;
        el.statusBanner.className = `status-banner ${variant}`;
        el.statusBanner.classList.remove("hidden");
    }

    function setBusy(busy) {
        state.isBusy = busy;
        el.chooseFileBtn.disabled = busy;
        el.scanAllBtn.disabled = busy;
        el.vectorSearchBtn.disabled = busy;
        const hasCurrent = Boolean(state.currentResult && state.currentResult.filename);
        el.rerunPipelineBtn.disabled = busy || !hasCurrent;
        el.previewChunksBtn.disabled = busy || !hasCurrent;
    }

    function closeMobileSidebar() {
        el.sidebar.classList.remove("open");
        el.sidebarBackdrop.classList.add("hidden");
        el.sidebarToggle.setAttribute("aria-expanded", "false");
    }

    function openMobileSidebar() {
        el.sidebar.classList.add("open");
        el.sidebarBackdrop.classList.remove("hidden");
        el.sidebarToggle.setAttribute("aria-expanded", "true");
    }

    function updateActiveFileHighlight(filename) {
        el.fileList.querySelectorAll(".file-item").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.filename === filename);
        });
    }

    function setStepState(card, badgeEl, detailEl, stepState, badgeText, detailText) {
        card.dataset.state = stepState;
        badgeEl.textContent = badgeText;
        if (detailText !== undefined) {
            detailEl.textContent = detailText;
        }
    }

    function setRunningSteps(autoIndex) {
        setStepState(el.stepExtract, el.stepExtractTime, el.stepExtractDetail, "running", "Running...", "Extracting document pages...");
        setStepState(el.stepChunk, el.stepChunkTime, el.stepChunkDetail, "running", "Pending...", "Cleaning & chunking text...");
        if (autoIndex) {
            setStepState(el.stepEmbed, el.stepEmbedTime, el.stepEmbedDetail, "running", "Pending...", "Generating ONNX embeddings...");
            setStepState(el.stepStore, el.stepStoreTime, el.stepStoreDetail, "running", "Pending...", "Upserting into FAISS + SQLite...");
        } else {
            setStepState(el.stepEmbed, el.stepEmbedTime, el.stepEmbedDetail, "skipped", "Skipped", "Preview mode only");
            setStepState(el.stepStore, el.stepStoreTime, el.stepStoreDetail, "skipped", "Skipped", "Preview mode only");
        }
    }

    function updateStepperFromPayload() {
        const res = state.currentResult;
        const pipe = state.currentPipeline;
        if (!res) {
            setStepState(el.stepExtract, el.stepExtractTime, el.stepExtractDetail, "idle", "Idle", "PyMuPDF · OCR · Office · Media");
            setStepState(el.stepChunk, el.stepChunkTime, el.stepChunkDetail, "idle", "Idle", "Normalize · Dedup · Sentence Split");
            setStepState(el.stepEmbed, el.stepEmbedTime, el.stepEmbedDetail, "idle", "Idle");
            setStepState(el.stepStore, el.stepStoreTime, el.stepStoreDetail, "idle", "Idle", "FAISS IndexFlatIP + SQLite");
            return;
        }

        if (res.status !== "success") {
            setStepState(el.stepExtract, el.stepExtractTime, el.stepExtractDetail, "error", "Failed", res.error_message || "Extraction error");
            setStepState(el.stepChunk, el.stepChunkTime, el.stepChunkDetail, "idle", "Stopped");
            setStepState(el.stepEmbed, el.stepEmbedTime, el.stepEmbedDetail, "idle", "Stopped");
            setStepState(el.stepStore, el.stepStoreTime, el.stepStoreDetail, "idle", "Stopped");
            return;
        }

        setStepState(
            el.stepExtract,
            el.stepExtractTime,
            el.stepExtractDetail,
            "completed",
            state.currentExtractionMs !== null ? formatMs(state.currentExtractionMs) : "Done",
            `${formatNumber(res.page_count)} page(s) · ${formatNumber(res.char_count)} chars`
        );

        if (!pipe) {
            setStepState(el.stepChunk, el.stepChunkTime, el.stepChunkDetail, "idle", "Idle", "Click Re-run Pipeline to chunk");
            setStepState(el.stepEmbed, el.stepEmbedTime, el.stepEmbedDetail, "idle", "Idle");
            setStepState(el.stepStore, el.stepStoreTime, el.stepStoreDetail, "idle", "Idle");
            return;
        }

        const chunkMs = (pipe.cleaning?.elapsed_ms || 0) + (pipe.chunking?.elapsed_ms || 0);
        setStepState(
            el.stepChunk,
            el.stepChunkTime,
            el.stepChunkDetail,
            "completed",
            formatMs(chunkMs),
            `${formatNumber(pipe.chunking?.chunk_count)} chunks · ${formatNumber(pipe.cleaning?.cleaned_chars)} cleaned chars`
        );

        if (pipe.embedding?.status === "completed") {
            setStepState(
                el.stepEmbed,
                el.stepEmbedTime,
                el.stepEmbedDetail,
                "completed",
                formatMs(pipe.embedding.elapsed_ms),
                `${pipe.embedding.vectors_generated} vectors · ${pipe.embedding.dimension}d`
            );
        } else {
            setStepState(el.stepEmbed, el.stepEmbedTime, el.stepEmbedDetail, "skipped", "Skipped", "Preview only (not embedded)");
        }

        if (pipe.storage?.status === "completed") {
            setStepState(
                el.stepStore,
                el.stepStoreTime,
                el.stepStoreDetail,
                "completed",
                formatMs(pipe.storage.elapsed_ms),
                `Stored ${pipe.storage.chunks_stored} chunks in FAISS`
            );
        } else {
            setStepState(el.stepStore, el.stepStoreTime, el.stepStoreDetail, "skipped", "Skipped", "Preview only (not stored)");
        }
    }

    function updateVectorStatsUI(stats, docs) {
        state.vectorStats = stats || state.vectorStats;
        state.indexedDocuments = docs || state.indexedDocuments;

        const docCount = Number(state.vectorStats.total_documents || 0);
        const chunkCount = Number(state.vectorStats.total_chunks || 0);

        el.navDbDocs.textContent = `${formatNumber(docCount)} Indexed Doc${docCount === 1 ? "" : "s"}`;
        el.navDbChunks.textContent = `${formatNumber(chunkCount)} Vector${chunkCount === 1 ? "" : "s"}`;
        el.sidebarIndexCount.textContent = String(state.indexedDocuments.length);
        el.metaDbTotal.textContent = formatNumber(chunkCount);
        el.metaDbDocs.textContent = `${formatNumber(docCount)} doc(s) indexed`;

        renderIndexedDocumentsList();
        renderSearchDocFilterOptions();
    }

    function renderIndexedDocumentsList() {
        el.indexedList.innerHTML = "";
        if (!state.indexedDocuments.length) {
            const li = document.createElement("li");
            li.className = "file-list-empty";
            li.textContent = "No documents indexed in vector store yet.";
            el.indexedList.appendChild(li);
            return;
        }
        const frag = document.createDocumentFragment();
        state.indexedDocuments.forEach((doc) => {
            const li = document.createElement("li");
            li.className = "indexed-item";
            li.dataset.docId = doc.document_id;

            const main = document.createElement("div");
            main.className = "indexed-item-main";

            const title = document.createElement("span");
            title.className = "indexed-item-title";
            title.title = doc.file_name;
            title.textContent = doc.file_name;

            const meta = document.createElement("span");
            meta.className = "indexed-item-meta";
            meta.textContent = `${doc.document_id} · ${(doc.file_type || "").toUpperCase()} · ${doc.chunk_count} chunks`;

            main.appendChild(title);
            main.appendChild(meta);

            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "icon-delete-btn";
            delBtn.dataset.deleteDoc = doc.document_id;
            delBtn.title = `Remove ${doc.document_id} from Vector DB`;
            delBtn.textContent = "×";

            li.appendChild(main);
            li.appendChild(delBtn);
            frag.appendChild(li);
        });
        el.indexedList.appendChild(frag);
    }

    function renderSearchDocFilterOptions() {
        const previous = el.searchDocFilter.value;
        el.searchDocFilter.innerHTML = '<option value="">All Documents</option>';
        state.indexedDocuments.forEach((doc) => {
            const opt = document.createElement("option");
            opt.value = doc.document_id;
            opt.textContent = `${doc.document_id} · ${doc.file_name}`;
            el.searchDocFilter.appendChild(opt);
        });
        if (previous && state.indexedDocuments.some((d) => d.document_id === previous)) {
            el.searchDocFilter.value = previous;
        }
    }

    function renderFileList(files) {
        el.navFileCount.textContent = `${files.length} File${files.length === 1 ? "" : "s"} in data/`;
        el.fileList.innerHTML = "";

        if (!files.length) {
            const emptyLi = document.createElement("li");
            emptyLi.className = "file-list-empty";
            emptyLi.textContent = "No supported files found in data/.";
            el.fileList.appendChild(emptyLi);
            return;
        }

        const fragment = document.createDocumentFragment();
        const activeName = state.currentResult ? state.currentResult.filename : null;

        files.forEach((file) => {
            const li = document.createElement("li");
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "file-item";
            if (activeName && file.name === activeName) {
                btn.classList.add("active");
            }
            btn.dataset.filename = file.name;

            const nameSpan = document.createElement("span");
            nameSpan.className = "file-item-name";
            nameSpan.title = file.name;
            nameSpan.textContent = file.name;

            const sizeSpan = document.createElement("span");
            sizeSpan.className = "file-item-size";
            sizeSpan.textContent = formatBytes(file.size_bytes);

            btn.appendChild(nameSpan);
            btn.appendChild(sizeSpan);
            li.appendChild(btn);
            fragment.appendChild(li);
        });

        el.fileList.appendChild(fragment);
        applyFileFilter();
    }

    function applyFileFilter() {
        const query = el.fileFilter.value.trim().toLowerCase();
        el.fileList.querySelectorAll("li").forEach((li) => {
            const btn = li.querySelector(".file-item");
            if (!btn) return;
            const name = (btn.dataset.filename || "").toLowerCase();
            li.classList.toggle("hidden", Boolean(query) && !name.includes(query));
        });
    }

    function getActiveCopyPayload() {
        const res = state.currentResult;
        const pipe = state.currentPipeline;
        if (!res) return "";
        if (state.viewMode === "json" && state.currentDocument) {
            return JSON.stringify(state.currentDocument, null, 4);
        }
        if (state.viewMode === "cleaned" && pipe?.cleaning) {
            return pipe.cleaning.cleaned_text || "";
        }
        if (state.viewMode === "chunks" && pipe?.chunking) {
            return JSON.stringify(pipe.chunking.chunks || [], null, 2);
        }
        if (state.viewMode === "embeddings" && pipe?.embedding) {
            return JSON.stringify({ embedding: pipe.embedding, storage: pipe.storage }, null, 2);
        }
        return res.raw_text || "";
    }

    function renderChunksView(chunks) {
        const query = el.chunkFilterInput.value.trim().toLowerCase();
        const filtered = chunks.filter((c) => {
            if (!query) return true;
            const pageLabel = `page ${(c.page_numbers || []).join(" ")}`;
            return (
                (c.text || "").toLowerCase().includes(query) ||
                (c.chunk_id || "").toLowerCase().includes(query) ||
                (c.metadata?.section_heading || "").toLowerCase().includes(query) ||
                pageLabel.includes(query)
            );
        });

        el.chunkFilterCount.textContent = `${filtered.length} / ${chunks.length} chunks`;
        el.pageListOutput.innerHTML = "";

        if (!filtered.length) {
            const empty = document.createElement("div");
            empty.className = "viewer-empty";
            empty.innerHTML = "<p>No chunks match your filter.</p><span>Clear the chunk filter or adjust chunk size settings above.</span>";
            el.pageListOutput.appendChild(empty);
            return;
        }

        const fragment = document.createDocumentFragment();
        filtered.forEach((chunk) => {
            const block = document.createElement("article");
            block.className = "page-block";

            const header = document.createElement("div");
            header.className = "page-block-header";

            const leftGroup = document.createElement("div");
            leftGroup.className = "chunk-meta-badges";

            const idPill = document.createElement("span");
            idPill.className = "mini-pill mini-pill-accent";
            idPill.textContent = chunk.chunk_id;
            leftGroup.appendChild(idPill);

            const pagePill = document.createElement("span");
            pagePill.className = "mini-pill";
            pagePill.textContent = `Page ${(chunk.page_numbers || []).join(", ")}`;
            leftGroup.appendChild(pagePill);

            if (chunk.metadata?.section_heading) {
                const headingPill = document.createElement("span");
                headingPill.className = "mini-pill";
                headingPill.textContent = chunk.metadata.section_heading;
                leftGroup.appendChild(headingPill);
            }

            const rightLabel = document.createElement("span");
            rightLabel.textContent = `${formatNumber(chunk.char_count)} chars · ${formatNumber(chunk.word_count)} words`;

            header.appendChild(leftGroup);
            header.appendChild(rightLabel);

            const pre = document.createElement("pre");
            pre.className = `page-block-text${state.wrapLines ? " wrap-enabled" : ""}`;
            pre.dir = "auto";
            pre.textContent = chunk.text;

            block.appendChild(header);
            block.appendChild(pre);
            fragment.appendChild(block);
        });
        el.pageListOutput.appendChild(fragment);
    }

    function renderEmbeddingsView(pipe) {
        el.embeddingsOutput.innerHTML = "";
        if (!pipe) {
            const empty = document.createElement("div");
            empty.className = "viewer-empty";
            empty.innerHTML = "<p>No embedding data yet.</p><span>Run the pipeline with 'Embed & Store in Vector DB' enabled.</span>";
            el.embeddingsOutput.appendChild(empty);
            return;
        }

        const emb = pipe.embedding || {};
        const sto = pipe.storage || {};
        const stats = sto.stats || state.vectorStats;

        const grid = document.createElement("div");
        grid.className = "embed-summary-grid";
        const items = [
            ["Embedding Model", emb.model_name || "—"],
            ["Vector Dimension", emb.dimension ? `${emb.dimension}-dim` : "Skipped"],
            ["Vectors Generated", formatNumber(emb.vectors_generated || 0)],
            ["Normalization", emb.normalized ? "L2 Normalized (Cosine)" : "Raw"],
            ["Chunks Stored", `${formatNumber(sto.chunks_stored || 0)} (${sto.status || "skipped"})`],
            ["Vector DB Store", stats.vector_store_dir || "local vector_store/"],
        ];
        items.forEach(([label, val]) => {
            const box = document.createElement("div");
            box.className = "embed-summary-item";
            const s = document.createElement("span");
            s.textContent = label;
            const st = document.createElement("strong");
            st.textContent = val;
            box.appendChild(s);
            box.appendChild(st);
            grid.appendChild(box);
        });
        el.embeddingsOutput.appendChild(grid);

        const samples = emb.sample_vectors || [];
        if (samples.length) {
            const heading = document.createElement("h3");
            heading.style.margin = "0.35rem 0 0";
            heading.style.fontSize = "0.9rem";
            heading.textContent = `Sample Vector Previews (first 8 dimensions of ${samples.length} chunk(s))`;
            el.embeddingsOutput.appendChild(heading);

            samples.forEach((sample) => {
                const row = document.createElement("div");
                row.className = "vector-row";
                row.textContent = `${sample.chunk_id}  ->  [${sample.preview.join(", ")}, ...]`;
                el.embeddingsOutput.appendChild(row);
            });
        }
    }

    function renderWorkspace() {
        const res = state.currentResult;
        const pipe = state.currentPipeline;

        updateStepperFromPayload();

        const hasCurrent = Boolean(res && res.filename);
        el.rerunPipelineBtn.disabled = state.isBusy || !hasCurrent;
        el.previewChunksBtn.disabled = state.isBusy || !hasCurrent;

        if (!res) {
            el.metaFilename.textContent = "—";
            el.metaDocId.textContent = "ID: —";
            el.metaStatus.textContent = "Ready";
            el.metaStatus.className = "stat-value";
            el.metaTotalTime.textContent = "—";
            el.metaPages.textContent = "0";
            el.metaChars.textContent = "0 chars";
            el.metaChunks.textContent = "0";
            el.metaAvgChunk.textContent = "Avg: 0 chars";
            el.metaEmbedDim.textContent = "—";
            el.metaEmbedCount.textContent = "0 vectors";
            el.viewerEmpty.classList.remove("hidden");
            el.rawTextOutput.classList.add("hidden");
            el.pageListOutput.classList.add("hidden");
            el.embeddingsOutput.classList.add("hidden");
            el.chunkFilterBar.classList.add("hidden");
            el.copyTextBtn.disabled = true;
            return;
        }

        el.metaFilename.textContent = res.filename;
        el.metaFilename.title = res.filename;
        el.metaDocId.textContent = `ID: ${state.currentDocument?.document_id || "doc_001"}`;

        const statusMap = { success: "Indexed", encrypted: "Encrypted", corrupted: "Corrupted", error: "Error" };
        const statusText =
            res.status === "success" && pipe && pipe.storage?.status !== "completed"
                ? "Previewed"
                : statusMap[res.status] || res.status;
        el.metaStatus.textContent = statusText;
        el.metaStatus.className = `stat-value status-${res.status}`;

        const totalMs =
            (state.currentExtractionMs || 0) +
            (pipe?.cleaning?.elapsed_ms || 0) +
            (pipe?.chunking?.elapsed_ms || 0) +
            (pipe?.embedding?.elapsed_ms || 0) +
            (pipe?.storage?.elapsed_ms || 0);
        el.metaTotalTime.textContent = totalMs > 0 ? `Total: ${formatMs(totalMs)}` : "—";

        el.metaPages.textContent = `${formatNumber(res.page_count)} pg`;
        if (pipe?.cleaning) {
            el.metaChars.textContent = `${formatNumber(pipe.cleaning.cleaned_chars)} cleaned (${pipe.cleaning.reduction_pct}% noise removed)`;
        } else {
            el.metaChars.textContent = `${formatNumber(res.char_count)} chars`;
        }

        if (pipe?.chunking) {
            el.metaChunks.textContent = formatNumber(pipe.chunking.chunk_count);
            el.metaAvgChunk.textContent = `Avg: ${pipe.chunking.avg_chunk_chars} chars`;
        } else {
            el.metaChunks.textContent = "0";
            el.metaAvgChunk.textContent = "Run pipeline to chunk";
        }

        if (pipe?.embedding?.dimension) {
            el.metaEmbedDim.textContent = `${pipe.embedding.dimension}d`;
            el.metaEmbedCount.textContent = `${formatNumber(pipe.embedding.vectors_generated)} vectors`;
        } else {
            el.metaEmbedDim.textContent = "—";
            el.metaEmbedCount.textContent = "Not embedded";
        }

        updateActiveFileHighlight(res.filename);

        if (res.status !== "success") {
            el.viewerSubtitle.textContent = res.error_message || "Extraction did not succeed.";
            el.viewerEmpty.classList.remove("hidden");
            el.viewerEmpty.querySelector("p").textContent = `Unable to process (${statusMap[res.status] || "Error"})`;
            el.viewerEmpty.querySelector("span").textContent = res.error_message || "The file could not be extracted.";
            el.rawTextOutput.classList.add("hidden");
            el.pageListOutput.classList.add("hidden");
            el.embeddingsOutput.classList.add("hidden");
            el.chunkFilterBar.classList.add("hidden");
            el.copyTextBtn.disabled = true;
            return;
        }

        el.viewerSubtitle.textContent = `${res.filename} · ${formatBytes(res.file_size_bytes)} · ${state.currentDocument?.document_id || ""}`;
        el.viewerEmpty.classList.add("hidden");
        el.copyTextBtn.disabled = false;

        el.rawTextOutput.classList.add("hidden");
        el.pageListOutput.classList.add("hidden");
        el.embeddingsOutput.classList.add("hidden");
        el.chunkFilterBar.classList.add("hidden");

        if (state.viewMode === "chunks") {
            if (pipe?.chunking) {
                el.chunkFilterBar.classList.remove("hidden");
                el.pageListOutput.classList.remove("hidden");
                renderChunksView(pipe.chunking.chunks || []);
            } else {
                el.rawTextOutput.classList.remove("hidden");
                el.rawTextOutput.classList.toggle("wrap-enabled", state.wrapLines);
                el.rawTextOutput.textContent = JSON.stringify(state.currentDocument, null, 4);
            }
        } else if (state.viewMode === "json") {
            el.rawTextOutput.classList.remove("hidden");
            el.rawTextOutput.classList.toggle("wrap-enabled", state.wrapLines);
            el.rawTextOutput.textContent = JSON.stringify(state.currentDocument, null, 4);
        } else if (state.viewMode === "cleaned") {
            el.rawTextOutput.classList.remove("hidden");
            el.rawTextOutput.classList.toggle("wrap-enabled", state.wrapLines);
            el.rawTextOutput.textContent =
                pipe?.cleaning?.cleaned_text || res.raw_text || "[No cleaned text available]";
        } else if (state.viewMode === "embeddings") {
            el.embeddingsOutput.classList.remove("hidden");
            renderEmbeddingsView(pipe);
        } else {
            el.pageListOutput.classList.remove("hidden");
            el.pageListOutput.innerHTML = "";
            const fragment = document.createDocumentFragment();
            (res.pages || []).forEach((page) => {
                const block = document.createElement("article");
                block.className = "page-block";
                const header = document.createElement("div");
                header.className = "page-block-header";
                const pageLabel = document.createElement("span");
                pageLabel.textContent = `Section ${page.page_number}`;
                const charLabel = document.createElement("span");
                charLabel.textContent = `${formatNumber(page.char_count)} chars`;
                header.appendChild(pageLabel);
                header.appendChild(charLabel);
                const pre = document.createElement("pre");
                pre.className = `page-block-text${state.wrapLines ? " wrap-enabled" : ""}`;
                pre.dir = "auto";
                pre.textContent = page.text || "[No extractable text in this section]";
                block.appendChild(header);
                block.appendChild(pre);
                fragment.appendChild(block);
            });
            el.pageListOutput.appendChild(fragment);
        }
    }

    function renderRuntimeInventory() {
        const inv = state.modelInventory;
        if (!inv) return;

        const isOnline = state.executionMode === "online";
        if (el.modeOfflineBtn && el.modeOnlineBtn) {
            el.modeOfflineBtn.classList.toggle("active", !isOnline);
            el.modeOnlineBtn.classList.toggle("active", isOnline);
        }

        if (el.navRuntimeBadge) {
            el.navRuntimeBadge.textContent = isOnline ? "Online · Cloud Gemini" : "Offline · Local";
            el.navRuntimeBadge.classList.toggle("runtime-pill-online", isOnline);
            el.navRuntimeBadge.classList.toggle("runtime-pill-offline", !isOnline);
        }

        const embedChoices = isOnline
            ? (inv.models?.online_embeddings || [])
            : (inv.models?.offline_embeddings || []);
        const llmChoices = isOnline
            ? (inv.models?.online_llms || [])
            : (inv.models?.offline_llms || []);

        const defaultEmb = inv.defaults?.[state.executionMode]?.embedding_model || "";
        const defaultLlm = inv.defaults?.[state.executionMode]?.llm_model || "";

        const validEmb = state.selectedEmbeddingModel && embedChoices.some((m) => m.id === state.selectedEmbeddingModel);
        state.selectedEmbeddingModel = validEmb
            ? state.selectedEmbeddingModel
            : (defaultEmb || (embedChoices[0] ? embedChoices[0].id : ""));

        const validLlm = state.selectedLlmModel && llmChoices.some((m) => m.id === state.selectedLlmModel);
        state.selectedLlmModel = validLlm ? state.selectedLlmModel : defaultLlm;

        if (el.stepEmbedDetail) {
            el.stepEmbedDetail.textContent = state.selectedEmbeddingModel || "BAAI/bge-small-en-v1.5";
        }

        renderVoiceOptions();
    }

    function renderVoiceOptions() {
        if (el.voiceGenderMenBtn && el.voiceGenderWomenBtn) {
            el.voiceGenderMenBtn.classList.toggle("active", state.voiceGender === "men");
            el.voiceGenderWomenBtn.classList.toggle("active", state.voiceGender === "women");
        }
        if (el.voiceToneSelect) {
            el.voiceToneSelect.value = state.voiceTone;
        }
        if (!el.voiceModelSelect) return;

        const invVoices = state.modelInventory?.voices || {};
        const pool = state.executionMode === "online"
            ? (invVoices.online || [])
            : (invVoices.offline || []);

        const genderFiltered = pool.filter((v) => v.gender === state.voiceGender);
        const optionsPool = genderFiltered.length ? genderFiltered : pool;

        const stillValid = optionsPool.some((v) => v.id === state.selectedVoiceModel);
        let targetVoice = state.selectedVoiceModel;
        if (!stillValid) {
            const toneMatch = optionsPool.find((v) => v.tone === state.voiceTone);
            const fallbackDefault = invVoices.defaults?.[state.executionMode]?.[state.voiceGender];
            targetVoice = (toneMatch && toneMatch.id) || (optionsPool[0] && optionsPool[0].id) || fallbackDefault || "";
            state.selectedVoiceModel = targetVoice;
        }

        el.voiceModelSelect.innerHTML = "";
        optionsPool.forEach((v) => {
            const opt = document.createElement("option");
            opt.value = v.id;
            const meta = [v.provider.toUpperCase(), v.size_human].filter(Boolean).join(" · ");
            opt.textContent = meta ? `${v.name} (${meta})` : v.name;
            if (v.id === targetVoice) opt.selected = true;
            el.voiceModelSelect.appendChild(opt);
        });
        if (!optionsPool.length) {
            const fallbackOpt = document.createElement("option");
            fallbackOpt.value = "";
            fallbackOpt.textContent = "Browser Built-in Speech Fallback";
            el.voiceModelSelect.appendChild(fallbackOpt);
        }
    }

    async function setExecutionMode(mode) {
        if (state.executionMode === mode) return;
        state.executionMode = mode;
        state.selectedEmbeddingModel = "";
        state.selectedLlmModel = "";
        renderRuntimeInventory();
        await refreshIndexedDocuments();
    }

    async function executePipeline({ file = null, filename = null, autoIndex = true }) {
        if (state.isBusy) return;
        setBusy(true);
        setRunningSteps(autoIndex);
        const label = file ? file.name : filename;
        showStatus(
            `${autoIndex ? "Running full RAG pipeline" : "Previewing clean & chunk"} on '${label}' [${state.executionMode} · ${state.selectedEmbeddingModel}]...`,
            "info"
        );

        const chunkSize = Number(el.chunkSizeInput.value || 800);
        const chunkOverlap = Number(el.chunkOverlapInput.value || 120);

        try {
            let response;
            if (file) {
                const formData = new FormData();
                formData.append("file", file);
                formData.append("chunk_size", String(chunkSize));
                formData.append("chunk_overlap", String(chunkOverlap));
                formData.append("auto_index", String(autoIndex));
                formData.append("mode", state.executionMode);
                formData.append("embedding_model", state.selectedEmbeddingModel);
                response = await fetch("/api/pipeline/run", { method: "POST", body: formData });
            } else {
                response = await fetch("/api/pipeline/run", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        filename,
                        chunk_size: chunkSize,
                        chunk_overlap: chunkOverlap,
                        auto_index: autoIndex,
                        mode: state.executionMode,
                        embedding_model: state.selectedEmbeddingModel,
                    }),
                });
            }

            const payload = await response.json();
            if (!response.ok) {
                showStatus(payload.error || "Pipeline execution failed.", "error");
                return;
            }

            if (Array.isArray(payload.files)) {
                renderFileList(payload.files);
            }
            state.currentResult = payload.result;
            state.currentDocument = payload.document || null;
            state.currentPipeline = payload.pipeline || null;
            state.currentExtractionMs = payload.extraction_ms ?? null;

            if (payload.pipeline?.storage?.stats || payload.indexed_documents) {
                updateVectorStatsUI(
                    payload.pipeline?.storage?.stats || state.vectorStats,
                    payload.indexed_documents || state.indexedDocuments
                );
            }

            renderWorkspace();

            if (payload.result.status === "success") {
                const chunksN = payload.pipeline?.chunking?.chunk_count || 0;
                const storedN = payload.pipeline?.storage?.chunks_stored || 0;
                showStatus(
                    autoIndex
                        ? `Pipeline complete for '${payload.result.filename}': ${chunksN} chunk(s) created, embedded, and stored (${storedN} in FAISS).`
                        : `Preview ready for '${payload.result.filename}': ${chunksN} chunk(s) generated (not indexed).`,
                    "success"
                );
            } else {
                showStatus(payload.result.error_message || "Extraction failed.", "error");
            }
        } catch (err) {
            showStatus(`Pipeline error: ${err.message}`, "error");
        } finally {
            el.pdfInput.value = "";
            setBusy(false);
        }
    }

    async function runBatchScan() {
        if (state.isBusy) return;
        setBusy(true);
        el.scanSummary.textContent = "Scanning all supported files in data/...";
        el.scanSummary.classList.remove("hidden");

        try {
            const response = await fetch("/scan", { method: "POST" });
            const payload = await response.json();
            if (!response.ok) {
                el.scanSummary.textContent = payload.error || "Batch scan failed.";
                return;
            }
            el.scanSummary.textContent =
                `Scanned ${payload.total_files} file(s): ${payload.succeeded} succeeded, ${payload.failed} failed.`;
        } catch (err) {
            el.scanSummary.textContent = `Scan error: ${err.message}`;
        } finally {
            setBusy(false);
        }
    }

    function _namespaceQueryString() {
        const params = new URLSearchParams();
        params.set("mode", state.executionMode || "offline");
        if (state.selectedEmbeddingModel) {
            params.set("embedding_model", state.selectedEmbeddingModel);
        }
        return params.toString();
    }

    async function refreshIndexedDocuments() {
        try {
            const resp = await fetch(`/api/pipeline/documents?${_namespaceQueryString()}`);
            const payload = await resp.json();
            if (resp.ok) {
                updateVectorStatsUI(payload.stats, payload.documents);
            }
        } catch {
            // Ignore transient refresh failure
        }
    }

    async function deleteIndexedDocument(docId) {
        if (!docId || state.isBusy) return;
        try {
            const resp = await fetch(
                `/api/pipeline/documents/${encodeURIComponent(docId)}?${_namespaceQueryString()}`,
                { method: "DELETE" }
            );
            const payload = await resp.json();
            if (resp.ok) {
                updateVectorStatsUI(payload.stats, payload.documents);
                showStatus(`Removed '${docId}' (${payload.removed_vectors} vectors) from Vector DB.`, "info");
            }
        } catch (err) {
            showStatus(`Delete failed: ${err.message}`, "error");
        }
    }

    function base64ToBlob(b64, mimeType) {
        const binary = atob(b64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i += 1) {
            bytes[i] = binary.charCodeAt(i);
        }
        return new Blob([bytes], { type: mimeType || "audio/wav" });
    }

    function setCharacterSpeakingUI(isSpeaking, isThinking = false) {
        if (el.characterViewport) {
            el.characterViewport.classList.toggle("speaking", Boolean(isSpeaking));
            el.characterViewport.classList.toggle("thinking", Boolean(isThinking));
        }
        if (el.characterLivePill) {
            if (isSpeaking) {
                el.characterLivePill.textContent = "Speaking...";
                el.characterLivePill.className = "status-chip status-chip-ok";
            } else if (isThinking) {
                el.characterLivePill.textContent = "Thinking...";
                el.characterLivePill.className = "status-chip status-chip-warn";
            } else {
                el.characterLivePill.textContent = "Ready";
                el.characterLivePill.className = "status-chip status-chip-muted";
            }
        }
        if (!isSpeaking && el.characterCaptions) {
            el.characterCaptions.classList.add("hidden");
            el.characterCaptions.textContent = "";
        }
    }

    function updateAnswerFlowProgress(progress, energy = 0) {
        const words = state.answerWordSpans;
        if (words && words.length) {
            const p = Math.min(1, Math.max(0, progress || 0));
            const activeIdx = p >= 0.995
                ? words.length - 1
                : Math.min(words.length - 1, Math.floor(p * words.length));
            for (let i = 0; i < words.length; i += 1) {
                const span = words[i];
                if (p >= 0.995) {
                    span.className = "answer-word word-spoken";
                } else if (i < activeIdx) {
                    span.className = "answer-word word-spoken";
                } else if (i === activeIdx) {
                    span.className = "answer-word word-active";
                } else {
                    span.className = "answer-word word-pending";
                }
            }
            if (el.characterCaptions) {
                const winStart = Math.max(0, activeIdx - 3);
                const winEnd = Math.min(words.length, activeIdx + 5);
                const snippet = words.slice(winStart, winEnd).map((s) => s.textContent).join(" ").trim();
                if (snippet) {
                    el.characterCaptions.textContent = snippet;
                    el.characterCaptions.classList.remove("hidden");
                }
            }
        }
        const waveBars = document.querySelectorAll("#voice-wave-meter span");
        if (waveBars.length) {
            const level = Math.min(1, Math.max(0.08, energy || 0));
            waveBars.forEach((bar, idx) => {
                const scale = 0.25 + level * (0.55 + 0.45 * Math.sin(idx * 1.7 + progress * 40));
                bar.style.transform = `scaleY(${Math.max(0.2, Math.min(1.15, scale)).toFixed(2)})`;
            });
        }
    }

    const characterAnimator = (el.characterCanvas && window.CharacterAnimator)
        ? new window.CharacterAnimator(el.characterCanvas, {
            onStateChange: ({ speaking, thinking }) => {
                setCharacterSpeakingUI(speaking, thinking);
                if (!speaking && state.answerWordSpans && state.answerWordSpans.length) {
                    updateAnswerFlowProgress(1, 0);
                }
            },
            onProgress: ({ progress, energy }) => {
                updateAnswerFlowProgress(progress, energy);
            },
        })
        : null;

    function initActiveCharacter(rigOverride = null) {
        const activeChar = state.characters.find((c) => c.id === state.selectedCharacterId)
            || state.characters[0]
            || null;
        if (el.characterDisplayName && activeChar) {
            el.characterDisplayName.textContent = activeChar.name;
        }
        if (el.characterRoleLabel && activeChar) {
            el.characterRoleLabel.textContent = activeChar.role || "AI Document Advisor";
        }
        if (rigOverride) {
            state.characterRig = rigOverride;
        }
        if (characterAnimator && state.characterRig) {
            characterAnimator.setCharacter(
                state.characterRig,
                activeChar?.image_url || state.characterRig.character?.image_url
            );
        }
    }

    async function selectCharacterById(charId) {
        if (!charId) return;
        state.selectedCharacterId = charId;
        const profile = state.characters.find((c) => c.id === charId);
        if (profile && profile.default_gender) {
            state.voiceGender = profile.default_gender;
            state.selectedVoiceModel = "";
            renderVoiceOptions();
            renderRuntimeInventory();
        }
        try {
            const resp = await fetch(`/api/characters/${encodeURIComponent(charId)}/rig`);
            const data = await resp.json();
            if (resp.ok && data.rig) {
                initActiveCharacter(data.rig);
            }
        } catch {
            initActiveCharacter();
        }
    }

    async function uploadCustomCharacterPhoto(file) {
        if (!file) return;
        const suggested = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
        const formData = new FormData();
        formData.append("file", file);
        formData.append("name", suggested || "Custom Character");
        formData.append("gender", state.voiceGender);
        formData.append("tone", state.voiceTone);
        showStatus(`Generating facial mesh rig for '${file.name}'...`, "info");
        try {
            const resp = await fetch("/api/characters/upload", { method: "POST", body: formData });
            const payload = await resp.json();
            if (!resp.ok) {
                showStatus(payload.error || "Character upload failed.", "error");
                return;
            }
            if (Array.isArray(payload.characters)) {
                state.characters = payload.characters;
                if (el.characterSelect) {
                    el.characterSelect.innerHTML = "";
                    state.characters.forEach((c) => {
                        const opt = document.createElement("option");
                        opt.value = c.id;
                        opt.textContent = c.name;
                        el.characterSelect.appendChild(opt);
                    });
                }
            }
            state.selectedCharacterId = payload.character.id;
            if (el.characterSelect) el.characterSelect.value = state.selectedCharacterId;
            initActiveCharacter(payload.rig);
            showStatus(`Character '${payload.character.name}' is ready with facial & lip sync.`, "success");
        } catch (err) {
            showStatus(`Character upload failed: ${err.message}`, "error");
        } finally {
            if (el.characterPhotoInput) el.characterPhotoInput.value = "";
        }
    }

    function stopVoicePlayback() {
        if (characterAnimator) {
            characterAnimator.stopSpeech();
        }
        setCharacterSpeakingUI(false);
        if (state.activeAudioPlayer) {
            state.activeAudioPlayer.pause();
            state.activeAudioPlayer.currentTime = 0;
        }
        const audioEl = document.getElementById("rag-answer-audio");
        if (audioEl) {
            audioEl.pause();
            audioEl.currentTime = 0;
        }
        if (window.speechSynthesis) {
            window.speechSynthesis.cancel();
        }
        [document.getElementById("speak-answer-btn"), el.voicePreviewBtn].forEach((btn) => {
            if (btn) {
                btn.dataset.speaking = "0";
                btn.textContent = btn.dataset.defaultLabel || btn.textContent;
            }
        });
    }

    function speakWithBrowserFallback(text, buttonEl, statusEl) {
        if (!window.speechSynthesis) {
            if (statusEl) statusEl.textContent = "Audio playback unavailable in this browser.";
            return;
        }
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        const voices = window.speechSynthesis.getVoices() || [];
        const matchFemale = /female|woman|samantha|victoria|karen|zira|ava|jenny|aria/i;
        const matchMale = /male|man|daniel|alex|david|guy|andrew|ryan/i;
        const preferred = voices.find((v) =>
            v.lang.startsWith("en")
            && (state.voiceGender === "men" ? matchMale.test(v.name) : matchFemale.test(v.name))
        );
        if (preferred) utter.voice = preferred;
        utter.rate = state.voiceTone === "natural" ? 0.98 : 1.02;
        if (buttonEl) {
            if (!buttonEl.dataset.defaultLabel) buttonEl.dataset.defaultLabel = buttonEl.textContent;
            buttonEl.dataset.speaking = "1";
            buttonEl.textContent = "Stop Voice";
        }
        if (statusEl) {
            statusEl.textContent = `Browser Voice (${state.voiceGender === "men" ? "Men" : "Women"} · ${state.voiceTone})`;
        }
        if (characterAnimator) {
            characterAnimator.attachSpeech(null, [], 60);
        }
        utter.onend = () => {
            if (characterAnimator) {
                characterAnimator.stopSpeech();
            }
            if (buttonEl) {
                buttonEl.dataset.speaking = "0";
                buttonEl.textContent = buttonEl.dataset.defaultLabel || "Speak Answer";
            }
        };
        window.speechSynthesis.speak(utter);
    }

    async function speakText(text, { audioEl = null, buttonEl = null, statusEl = null } = {}) {
        const clean = (text || "").trim();
        if (!clean) return;

        if (buttonEl && buttonEl.dataset.speaking === "1") {
            stopVoicePlayback();
            return;
        }

        if (buttonEl) {
            if (!buttonEl.dataset.defaultLabel) {
                buttonEl.dataset.defaultLabel = buttonEl.textContent.trim();
            }
            buttonEl.disabled = true;
            buttonEl.textContent = "Generating Audio...";
        }
        if (statusEl) {
            statusEl.textContent = `Synthesizing ${state.voiceGender === "men" ? "Men" : "Women"} (${state.voiceTone}) voice...`;
        }

        try {
            const resp = await fetch("/api/voice/synthesize?format=json", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    text: clean,
                    mode: state.executionMode,
                    gender: state.voiceGender,
                    tone: state.voiceTone,
                    voice_model: state.selectedVoiceModel || null,
                    response_format: "json",
                }),
            });
            if (!resp.ok) {
                throw new Error("Server voice unavailable");
            }
            const data = await resp.json();
            const provider = data.provider || "tts";
            const modelUsed = data.voice_model || state.selectedVoiceModel;
            const blob = base64ToBlob(data.audio_base64, data.mime_type);
            if (state.currentAudioUrl) {
                URL.revokeObjectURL(state.currentAudioUrl);
            }
            const url = URL.createObjectURL(blob);
            state.currentAudioUrl = url;

            const player = audioEl || new Audio();
            state.activeAudioPlayer = player;
            player.src = url;
            if (player.classList) {
                player.classList.remove("hidden");
            }
            const resetBtn = () => {
                if (characterAnimator) {
                    characterAnimator.stopSpeech();
                }
                if (buttonEl) {
                    buttonEl.dataset.speaking = "0";
                    buttonEl.textContent = buttonEl.dataset.defaultLabel || "Speak Answer";
                }
            };
            player.onended = resetBtn;
            player.onpause = () => {
                if (player.ended) resetBtn();
            };

            if (characterAnimator) {
                characterAnimator.attachSpeech(player, data.visemes || [], data.fps || 60);
            }
            await player.play().catch(() => {});
            if (buttonEl) {
                buttonEl.dataset.speaking = "1";
                buttonEl.textContent = "Stop Voice";
            }
            if (statusEl) {
                const genderLabel = state.voiceGender === "men" ? "Men" : "Women";
                statusEl.textContent = `${genderLabel} · ${state.voiceTone} · ${provider} (${modelUsed})`;
            }
        } catch {
            speakWithBrowserFallback(clean, buttonEl, statusEl);
        } finally {
            if (buttonEl) {
                buttonEl.disabled = false;
            }
        }
    }

    function renderAnswerWordTokens(container, text) {
        container.innerHTML = "";
        state.answerWordSpans = [];
        const tokens = (text || "").split(/(\s+)/);
        const frag = document.createDocumentFragment();
        tokens.forEach((tok) => {
            if (!tok) return;
            if (/^\s+$/.test(tok)) {
                frag.appendChild(document.createTextNode(tok));
                return;
            }
            const span = document.createElement("span");
            span.className = "answer-word word-spoken";
            span.textContent = tok;
            state.answerWordSpans.push(span);
            frag.appendChild(span);
        });
        container.appendChild(frag);
    }

    function renderRagasEvaluationMatrix(ragas) {
        if (!el.ragasEvaluationPanel) return;
        if (!ragas) {
            el.ragasEvaluationPanel.classList.add("hidden");
            el.ragasEvaluationPanel.innerHTML = "";
            return;
        }
        el.ragasEvaluationPanel.classList.remove("hidden");
        const pct = Number(ragas.accuracy_pct ?? 0);
        const tierClass = pct >= 82 ? "ragas-high" : (pct >= 62 ? "ragas-mid" : "ragas-low");
        const fmtMetric = (val) => (val === null || val === undefined ? "N/A" : `${(Number(val) * 100).toFixed(1)}%`);
        const metricWidth = (val) => (val === null || val === undefined ? 0 : Math.max(0, Math.min(100, Number(val) * 100)));

        const metrics = [
            {
                label: "Faithfulness",
                value: fmtMetric(ragas.faithfulness),
                pct: metricWidth(ragas.faithfulness),
                sub: ragas.has_answer ? `${ragas.grounded_claims}/${ragas.total_claims} claims verified` : "LLM answer disabled",
            },
            {
                label: "Answer Relevance",
                value: fmtMetric(ragas.answer_relevance),
                pct: metricWidth(ragas.answer_relevance),
                sub: ragas.has_answer ? "Query intent alignment" : "Retrieval only",
            },
            {
                label: "Context Precision",
                value: fmtMetric(ragas.context_precision),
                pct: metricWidth(ragas.context_precision),
                sub: "Rank-weighted match",
            },
            {
                label: "Context Relevance",
                value: fmtMetric(ragas.context_relevance),
                pct: metricWidth(ragas.context_relevance),
                sub: "Signal-to-noise ratio",
            },
        ];

        const claimsHtml = Array.isArray(ragas.claims) && ragas.claims.length
            ? `<div class="ragas-claims-list">${ragas.claims.map((c) => {
                const statusCls = c.supported ? "claim-ok" : "claim-warn";
                const src = c.source_file ? ` · ${c.source_file}${c.page_number ? `, p.${c.page_number}` : ""}` : "";
                const badgeText = `${c.supported ? "Verified" : "Unverified"} (${Math.round((c.confidence || 0) * 100)}%${src})`;
                return `<div class="ragas-claim-row ${statusCls}"><span class="claim-badge">${badgeText}</span><span class="claim-text"></span></div>`;
            }).join("")}</div>`
            : "";

        el.ragasEvaluationPanel.innerHTML = `
            <div class="ragas-header">
                <div class="ragas-title-block">
                    <strong class="ragas-title">RAGAS Evaluation Matrix</strong>
                    <span class="ragas-sub">Real-time Retrieval &amp; Answer Accuracy Audit · ${ragas.eval_ms ?? 0} ms</span>
                </div>
                <div class="ragas-accuracy-badge ${tierClass}">
                    <span class="ragas-accuracy-label">Answer Accuracy</span>
                    <strong class="ragas-accuracy-score">${pct.toFixed(1)}%</strong>
                    <span class="ragas-grade-tag">${ragas.grade || ""}</span>
                </div>
            </div>
            <div class="ragas-metrics-grid">
                ${metrics.map((m) => `
                    <div class="ragas-metric-card">
                        <div class="ragas-metric-top">
                            <span class="ragas-metric-name">${m.label}</span>
                            <strong class="ragas-metric-val">${m.value}</strong>
                        </div>
                        <div class="ragas-bar-track"><div class="ragas-bar-fill ${tierClass}" style="width: ${m.pct.toFixed(1)}%"></div></div>
                        <span class="ragas-metric-sub">${m.sub}</span>
                    </div>
                `).join("")}
            </div>
            ${claimsHtml}
        `;

        if (Array.isArray(ragas.claims) && ragas.claims.length) {
            const textEls = el.ragasEvaluationPanel.querySelectorAll(".claim-text");
            ragas.claims.forEach((c, idx) => {
                if (textEls[idx]) textEls[idx].textContent = c.statement;
            });
        }
    }

    function renderRagAnswerPanel(payload, originalQuery = "") {
        if (!el.ragAnswerPanel) return;
        stopVoicePlayback();
        state.lastRagAnswer = payload?.answer || "";
        state.answerWordSpans = [];
        if (!payload || (!payload.answer && !payload.answer_error)) {
            el.ragAnswerPanel.classList.add("hidden");
            el.ragAnswerPanel.innerHTML = "";
            return;
        }
        el.ragAnswerPanel.classList.remove("hidden");
        const modeBadge = (payload.mode || "offline") === "online" ? "Cloud Gemini" : "Local Ollama";
        const modelText = payload.llm_model ? `${modeBadge} · ${payload.llm_model}` : modeBadge;
        const genderLabel = state.voiceGender === "men" ? "Men" : "Women";
        const activeChar = state.characters.find((c) => c.id === state.selectedCharacterId);
        const speakerLabel = activeChar?.name || "Ramakant";

        if (payload.answer) {
            el.ragAnswerPanel.className = "rag-answer-panel";
            el.ragAnswerPanel.innerHTML = `
                <div class="rag-answer-header">
                    <div class="rag-answer-title-group">
                        <span class="rag-answer-title">${speakerLabel}'s Answer Flow</span>
                        <div id="voice-wave-meter" class="voice-wave-meter" aria-hidden="true">
                            <span></span><span></span><span></span><span></span><span></span>
                        </div>
                    </div>
                    <div class="rag-answer-actions">
                        <span class="mini-pill mini-pill-accent">${modelText}</span>
                        ${payload.ragas ? `<span class="mini-pill ragas-pill-inline" id="rag-accuracy-pill">Accuracy: ${Number(payload.ragas.accuracy_pct).toFixed(1)}%</span>` : ""}
                        <span class="mini-pill" id="rag-voice-status">${genderLabel} · ${state.voiceTone}</span>
                        <button type="button" id="speak-answer-btn" class="btn btn-primary btn-sm" data-speaking="0">
                            Speak Answer
                        </button>
                    </div>
                </div>
                <div class="rag-answer-body" dir="auto"></div>
                <audio id="rag-answer-audio" class="rag-audio-player hidden" controls></audio>
                <div class="answer-followup-bar" id="answer-followup-bar">
                    <span class="followup-label">Follow-up flow:</span>
                    <button type="button" class="followup-chip" data-followup="Summarize the previous answer in 3 concise bullet points.">Summarize Briefly</button>
                    <button type="button" class="followup-chip" data-followup="Explain the key conditions and exclusions in simple language.">Explain Details</button>
                    <button type="button" class="followup-chip" data-followup="What exact evidence or page numbers support that?">Verify Citations</button>
                </div>
            `;
            const bodyEl = el.ragAnswerPanel.querySelector(".rag-answer-body");
            renderAnswerWordTokens(bodyEl, payload.answer);

            const speakBtn = document.getElementById("speak-answer-btn");
            const audioEl = document.getElementById("rag-answer-audio");
            const voiceStatusEl = document.getElementById("rag-voice-status");
            if (speakBtn) {
                speakBtn.addEventListener("click", () => {
                    speakText(state.lastRagAnswer, {
                        audioEl,
                        buttonEl: speakBtn,
                        statusEl: voiceStatusEl,
                    });
                });
            }
            el.ragAnswerPanel.querySelectorAll(".followup-chip").forEach((chip) => {
                chip.addEventListener("click", () => {
                    const basePrompt = originalQuery
                        ? `Regarding "${originalQuery}": ${chip.dataset.followup}`
                        : chip.dataset.followup;
                    el.vectorQueryInput.value = basePrompt;
                    el.vectorSearchForm.requestSubmit();
                });
            });
            if (el.voiceAutoSpeak && el.voiceAutoSpeak.checked) {
                speakText(state.lastRagAnswer, {
                    audioEl,
                    buttonEl: speakBtn,
                    statusEl: voiceStatusEl,
                });
            }
        } else {
            el.ragAnswerPanel.className = "rag-answer-panel rag-answer-warning";
            el.ragAnswerPanel.innerHTML = `
                <div class="rag-answer-header">
                    <span class="rag-answer-title">Retrieval Only (LLM Answer Unavailable)</span>
                    <span class="mini-pill">${modelText}</span>
                </div>
                <div class="rag-answer-body"></div>
            `;
            el.ragAnswerPanel.querySelector(".rag-answer-body").textContent = payload.answer_error;
        }
    }

    async function runVectorSearch(event) {
        event.preventDefault();
        const query = el.vectorQueryInput.value.trim();
        if (!query || state.isBusy) return;

        el.searchLatencyBadge.textContent = "Thinking...";
        el.vectorSearchBtn.disabled = true;
        if (characterAnimator) {
            characterAnimator.setThinking(true);
        }

        const docFilter = el.searchDocFilter.value;
        const topK = Number(el.searchTopkSelect.value || 5);
        const generateAnswer = Boolean(
            el.searchGenerateAnswer && el.searchGenerateAnswer.checked && state.selectedLlmModel
        );

        try {
            const resp = await fetch("/api/pipeline/search", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    query,
                    top_k: topK,
                    filters: docFilter ? { document_id: docFilter } : {},
                    mode: state.executionMode,
                    embedding_model: state.selectedEmbeddingModel,
                    llm_model: state.selectedLlmModel || null,
                    generate_answer: generateAnswer,
                }),
            });
            const payload = await resp.json();
            if (!resp.ok) {
                if (characterAnimator) characterAnimator.setThinking(false);
                renderRagAnswerPanel(null);
                renderRagasEvaluationMatrix(null);
                el.searchLatencyBadge.textContent = "Error";
                el.searchResultsContainer.innerHTML = `<div class="viewer-empty"><p>Search error</p><span>${payload.error || "Query failed."}</span></div>`;
                return;
            }

            el.searchLatencyBadge.textContent = `LlamaIndex · ${payload.results.length} hits · ${formatMs(payload.elapsed_ms)}`;
            if (characterAnimator) characterAnimator.setThinking(false);
            renderRagAnswerPanel(payload, query);
            renderRagasEvaluationMatrix(payload.ragas || null);
            renderSearchResults(payload.results);
        } catch (err) {
            if (characterAnimator) characterAnimator.setThinking(false);
            renderRagAnswerPanel(null);
            renderRagasEvaluationMatrix(null);
            el.searchLatencyBadge.textContent = "Error";
            el.searchResultsContainer.innerHTML = `<div class="viewer-empty"><p>Search error</p><span>${err.message}</span></div>`;
        } finally {
            el.vectorSearchBtn.disabled = false;
        }
    }

    function renderSearchResults(results) {
        el.searchResultsContainer.innerHTML = "";
        if (!results.length) {
            const empty = document.createElement("div");
            empty.className = "viewer-empty";
            empty.innerHTML = "<p>No matching chunks found.</p><span>Try a broader query or ingest a document into the active embedding model.</span>";
            el.searchResultsContainer.appendChild(empty);
            return;
        }

        const fragment = document.createDocumentFragment();
        results.forEach((hit, idx) => {
            const card = document.createElement("article");
            card.className = "search-hit-card";

            const header = document.createElement("div");
            header.className = "search-hit-header";

            const left = document.createElement("div");
            left.className = "chunk-meta-badges";

            const rankPill = document.createElement("span");
            rankPill.className = "mini-pill mini-pill-accent";
            rankPill.textContent = `#${idx + 1} · ${hit.document_id}`;
            left.appendChild(rankPill);

            const filePill = document.createElement("span");
            filePill.className = "mini-pill";
            filePill.textContent = hit.file_name || hit.metadata?.file_name || hit.chunk_id;
            left.appendChild(filePill);

            const pageLabel = hit.page_number
                ? `Page ${hit.page_number}`
                : `Page ${(hit.page_numbers || [1]).join(", ")}`;
            const pagePill = document.createElement("span");
            pagePill.className = "mini-pill";
            pagePill.textContent = pageLabel;
            left.appendChild(pagePill);

            if (hit.metadata?.section_heading) {
                const secPill = document.createElement("span");
                secPill.className = "mini-pill";
                secPill.textContent = hit.metadata.section_heading;
                left.appendChild(secPill);
            }

            const scorePill = document.createElement("span");
            scorePill.className = "score-pill";
            scorePill.textContent = `Score: ${Number(hit.score).toFixed(4)}`;

            header.appendChild(left);
            header.appendChild(scorePill);

            const body = document.createElement("pre");
            body.className = "page-block-text wrap-enabled";
            body.dir = "auto";
            body.textContent = hit.text;

            card.appendChild(header);
            card.appendChild(body);
            fragment.appendChild(card);
        });
        el.searchResultsContainer.appendChild(fragment);
    }

    function setViewMode(mode) {
        state.viewMode = mode;
        el.modeChunksBtn.classList.toggle("active", mode === "chunks");
        el.modeJsonBtn.classList.toggle("active", mode === "json");
        el.modeCleanedBtn.classList.toggle("active", mode === "cleaned");
        el.modeEmbeddingsBtn.classList.toggle("active", mode === "embeddings");
        el.modePagesBtn.classList.toggle("active", mode === "pages");
        renderWorkspace();
    }

    // Sidebar tab switching
    el.sidebarTabFiles.addEventListener("click", () => {
        el.sidebarTabFiles.classList.add("active");
        el.sidebarTabIndex.classList.remove("active");
        el.sidebarPanelFiles.classList.remove("hidden");
        el.sidebarPanelIndex.classList.add("hidden");
    });

    el.sidebarTabIndex.addEventListener("click", () => {
        el.sidebarTabIndex.classList.add("active");
        el.sidebarTabFiles.classList.remove("active");
        el.sidebarPanelIndex.classList.remove("hidden");
        el.sidebarPanelFiles.classList.add("hidden");
        refreshIndexedDocuments();
    });

    // Event bindings
    el.chooseFileBtn.addEventListener("click", () => el.pdfInput.click());
    el.pdfInput.addEventListener("change", (event) => {
        const file = event.target.files && event.target.files[0];
        if (file) {
            executePipeline({ file, autoIndex: el.autoIndexCheckbox.checked });
        }
    });

    ["dragenter", "dragover"].forEach((evtName) => {
        el.uploadForm.addEventListener(evtName, (event) => {
            event.preventDefault();
            event.stopPropagation();
            el.uploadForm.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach((evtName) => {
        el.uploadForm.addEventListener(evtName, (event) => {
            event.preventDefault();
            event.stopPropagation();
            el.uploadForm.classList.remove("drag-over");
        });
    });

    el.uploadForm.addEventListener("drop", (event) => {
        const files = event.dataTransfer && event.dataTransfer.files;
        if (files && files[0]) {
            executePipeline({ file: files[0], autoIndex: el.autoIndexCheckbox.checked });
        }
    });

    el.fileList.addEventListener("click", (event) => {
        const btn = event.target.closest(".file-item");
        if (btn && btn.dataset.filename) {
            closeMobileSidebar();
            executePipeline({
                filename: btn.dataset.filename,
                autoIndex: el.autoIndexCheckbox.checked,
            });
        }
    });

    el.indexedList.addEventListener("click", (event) => {
        const delBtn = event.target.closest("[data-delete-doc]");
        if (delBtn && delBtn.dataset.deleteDoc) {
            deleteIndexedDocument(delBtn.dataset.deleteDoc);
        }
    });

    el.rerunPipelineBtn.addEventListener("click", () => {
        if (state.currentResult?.filename) {
            executePipeline({
                filename: state.currentResult.filename,
                autoIndex: el.autoIndexCheckbox.checked,
            });
        }
    });

    el.previewChunksBtn.addEventListener("click", () => {
        if (state.currentResult?.filename) {
            executePipeline({
                filename: state.currentResult.filename,
                autoIndex: false,
            });
        }
    });

    el.fileFilter.addEventListener("input", applyFileFilter);
    el.chunkFilterInput.addEventListener("input", () => {
        if (state.viewMode === "chunks" && state.currentPipeline?.chunking) {
            renderChunksView(state.currentPipeline.chunking.chunks || []);
        }
    });

    el.scanAllBtn.addEventListener("click", runBatchScan);
    el.refreshIndexBtn.addEventListener("click", refreshIndexedDocuments);
    el.vectorSearchForm.addEventListener("submit", runVectorSearch);

    el.modeChunksBtn.addEventListener("click", () => setViewMode("chunks"));
    el.modeJsonBtn.addEventListener("click", () => setViewMode("json"));
    el.modeCleanedBtn.addEventListener("click", () => setViewMode("cleaned"));
    el.modeEmbeddingsBtn.addEventListener("click", () => setViewMode("embeddings"));
    el.modePagesBtn.addEventListener("click", () => setViewMode("pages"));

    el.wrapToggleBtn.addEventListener("click", () => {
        state.wrapLines = !state.wrapLines;
        el.wrapToggleBtn.classList.toggle("active", state.wrapLines);
        el.wrapToggleBtn.setAttribute("aria-pressed", String(state.wrapLines));
        renderWorkspace();
    });

    el.copyTextBtn.addEventListener("click", async () => {
        const payloadToCopy = getActiveCopyPayload();
        if (!payloadToCopy) return;
        try {
            await navigator.clipboard.writeText(payloadToCopy);
            const original = el.copyTextBtn.textContent;
            el.copyTextBtn.textContent = "Copied!";
            setTimeout(() => {
                el.copyTextBtn.textContent = original;
            }, 1500);
        } catch {
            showStatus("Clipboard permission denied by browser.", "warning");
        }
    });

    el.sidebarToggle.addEventListener("click", () => {
        if (el.sidebar.classList.contains("open")) {
            closeMobileSidebar();
        } else {
            openMobileSidebar();
        }
    });

    el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

    if (el.modeOfflineBtn) {
        el.modeOfflineBtn.addEventListener("click", () => setExecutionMode("offline"));
    }
    if (el.modeOnlineBtn) {
        el.modeOnlineBtn.addEventListener("click", () => setExecutionMode("online"));
    }
    if (el.voiceGenderMenBtn) {
        el.voiceGenderMenBtn.addEventListener("click", () => {
            state.voiceGender = "men";
            state.selectedVoiceModel = "";
            renderVoiceOptions();
            renderRuntimeInventory();
        });
    }
    if (el.voiceGenderWomenBtn) {
        el.voiceGenderWomenBtn.addEventListener("click", () => {
            state.voiceGender = "women";
            state.selectedVoiceModel = "";
            renderVoiceOptions();
            renderRuntimeInventory();
        });
    }
    if (el.voiceToneSelect) {
        el.voiceToneSelect.addEventListener("change", (event) => {
            state.voiceTone = event.target.value;
            state.selectedVoiceModel = "";
            renderVoiceOptions();
            renderRuntimeInventory();
        });
    }
    if (el.voiceModelSelect) {
        el.voiceModelSelect.addEventListener("change", (event) => {
            state.selectedVoiceModel = event.target.value;
            renderRuntimeInventory();
        });
    }
    if (el.voicePreviewBtn) {
        el.voicePreviewBtn.addEventListener("click", () => {
            const activeChar = state.characters.find((c) => c.id === state.selectedCharacterId);
            const speakerName = activeChar?.name || "Ramakant";
            const toneDesc = state.voiceTone === "natural"
                ? "natural and conversational"
                : "clear and professional";
            const genderLabel = state.voiceGender === "men" ? "male" : "female";
            const sample = `Hello, I am ${speakerName}, your document assistant, speaking in a ${toneDesc} ${genderLabel} voice.`;
            speakText(sample, {
                audioEl: document.getElementById("rag-answer-audio"),
                buttonEl: el.voicePreviewBtn,
            });
        });
    }
    if (el.characterSelect) {
        el.characterSelect.addEventListener("change", (event) => {
            selectCharacterById(event.target.value);
        });
    }
    if (el.characterUploadBtn && el.characterPhotoInput) {
        el.characterUploadBtn.addEventListener("click", () => {
            el.characterPhotoInput.click();
        });
        el.characterPhotoInput.addEventListener("change", (event) => {
            const file = event.target.files && event.target.files[0];
            if (file) {
                uploadCustomCharacterPhoto(file);
            }
        });
    }

    initActiveCharacter(state.characterRig);
    renderRuntimeInventory();
    updateVectorStatsUI(state.vectorStats, state.indexedDocuments);
    if (state.currentResult) {
        renderWorkspace();
    }
})();
