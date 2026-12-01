/**
 * Editorial Paper Atelier Orchestrator for AI Career Copilot.
 * Manages conversational stream, Candidate Dossier rail, Drag & Drop CV upload,
 * LangGraph step timeline, Markdown tables, and Mermaid diagrams.
 */

import { api } from './api.js?v=20261202';
import { mermaidRenderer } from './mermaid_renderer.js?v=20261202';

const GENERAL_PROMPTS = [
    'Ngành kế toán có nguy cơ bị AI tự động hóa cao không và kỹ năng phòng thủ là gì?',
    'Mức lương trung vị của Data Engineer theo O*NET là bao nhiêu?',
    'Kỹ năng cốt lõi của Machine Learning Engineer trong thời đại Agentic AI?'
];

const CV_CONTEXT_PROMPTS = [
    'Điểm nguy cơ AI của tôi là bao nhiêu và nguyên nhân chi tiết từ O*NET?',
    'Tôi nên chọn hướng chuyển dịch nào trong số các nghề an toàn gợi ý?',
    'Giai đoạn 1 (30 ngày đầu) trong lộ trình của tôi cần làm những gì?',
    'Đề xuất 3 dự án thực chiến để củng cố kỹ năng phòng thủ AI của tôi.'
];

const PIPELINE_PREFIXES = ['📄', '👤', '🎯', '🚀', '📊', '🔄', '📚', '🤖', '⚖️', '✅', '✨'];

class ChatApp {
    constructor() {
        this.sessionId = this.getOrCreateSessionId();
        this.selectedFile = null;
        this.isGenerating = false;
        this.dragDepth = 0;

        this.initElements();
        this.updateSessionBadge();
        this.renderRailPrompts(false);
        this.bindEvents();
        this.restoreSessionState();
    }

    getOrCreateSessionId() {
        let sid = localStorage.getItem('career_copilot_session') || sessionStorage.getItem('career_copilot_session');
        if (!sid) {
            sid = typeof crypto !== 'undefined' && crypto.randomUUID
                ? crypto.randomUUID()
                : 'sess_' + Date.now() + '_' + Math.random().toString(36).substring(2, 9);
        }
        localStorage.setItem('career_copilot_session', sid);
        sessionStorage.setItem('career_copilot_session', sid);
        return sid;
    }

    initElements() {
        this.messagesContainer = document.getElementById('chat-messages');
        this.welcomeStage = document.getElementById('welcome-stage');
        this.dropzoneCv = document.getElementById('dropzone-cv');
        this.dragOverlay = document.getElementById('drag-overlay');
        this.workspaceMain = document.getElementById('workspace-main');

        this.inputDock = document.getElementById('chat-input-dock');
        this.inputText = document.getElementById('chat-input-text');
        this.btnSend = document.getElementById('btn-send');
        this.btnAttach = document.getElementById('btn-attach');
        this.fileInput = document.getElementById('file-attachment');
        this.attachmentPreview = document.getElementById('attachment-preview');
        this.attachedFilename = document.getElementById('attached-filename');
        this.btnRemoveAttachment = document.getElementById('btn-remove-attachment');
        this.btnNewChat = document.getElementById('btn-new-chat');

        // Dossier Rail Elements
        this.dossierRail = document.getElementById('dossier-rail');
        this.railBackdrop = document.getElementById('rail-backdrop');
        this.btnToggleRail = document.getElementById('btn-toggle-rail');
        this.btnCloseRail = document.getElementById('btn-close-rail');
        this.btnRailUpload = document.getElementById('btn-rail-upload');
        this.dossierStatusTag = document.getElementById('dossier-status-tag');
        this.dossierEmpty = document.getElementById('dossier-empty');
        this.dossierActive = document.getElementById('dossier-active');
        this.dossierName = document.getElementById('dossier-name');
        this.dossierTitle = document.getElementById('dossier-title');
        this.dossierThreatScore = document.getElementById('dossier-threat-score');
        this.dossierThreatFill = document.getElementById('dossier-threat-fill');
        this.dossierRiskLevel = document.getElementById('dossier-risk-level');
        this.dossierTargetRole = document.getElementById('dossier-target-role');
        this.railPrompts = document.getElementById('rail-prompts');
        this.sessionBadge = document.getElementById('session-badge');
    }

    bindEvents() {
        if (this.inputText) {
            this.inputText.addEventListener('input', () => this.autoExpandTextarea());
            this.inputText.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    this.sendMessage();
                }
            });
        }

        if (this.btnSend) {
            this.btnSend.addEventListener('click', () => this.sendMessage());
        }

        if (this.btnAttach && this.fileInput) {
            this.btnAttach.addEventListener('click', () => this.fileInput.click());
            this.fileInput.addEventListener('change', (e) => this.handleFileSelected(e.target.files[0]));
        }

        if (this.btnRailUpload && this.fileInput) {
            this.btnRailUpload.addEventListener('click', () => {
                this.closeMobileRail();
                this.fileInput.click();
            });
        }

        if (this.dropzoneCv && this.fileInput) {
            this.dropzoneCv.addEventListener('click', () => this.fileInput.click());
            this.dropzoneCv.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    this.fileInput.click();
                }
            });
        }

        // Starter cards
        document.querySelectorAll('.starter-card[data-prompt]').forEach((card) => {
            card.addEventListener('click', () => {
                const prompt = card.getAttribute('data-prompt');
                if (prompt) {
                    this.submitQuickPrompt(prompt);
                }
            });
        });

        // Workspace Drag & Drop CV
        if (this.workspaceMain) {
            this.workspaceMain.addEventListener('dragenter', (e) => {
                if (e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files')) {
                    e.preventDefault();
                    this.dragDepth += 1;
                    if (this.dragOverlay) this.dragOverlay.classList.remove('hidden');
                }
            });
            this.workspaceMain.addEventListener('dragover', (e) => {
                if (e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files')) {
                    e.preventDefault();
                }
            });
            this.workspaceMain.addEventListener('dragleave', () => {
                this.dragDepth = Math.max(0, this.dragDepth - 1);
                if (this.dragDepth === 0 && this.dragOverlay) {
                    this.dragOverlay.classList.add('hidden');
                }
            });
            this.workspaceMain.addEventListener('drop', (e) => {
                e.preventDefault();
                this.dragDepth = 0;
                if (this.dragOverlay) this.dragOverlay.classList.add('hidden');
                const droppedFile = e.dataTransfer?.files?.[0];
                if (droppedFile) {
                    this.handleFileSelected(droppedFile);
                }
            });
        }

        if (this.btnRemoveAttachment) {
            this.btnRemoveAttachment.addEventListener('click', () => this.clearAttachment());
        }

        if (this.btnNewChat) {
            this.btnNewChat.addEventListener('click', () => this.startNewChat());
        }

        // Mobile Drawer Toggles
        if (this.btnToggleRail) {
            this.btnToggleRail.addEventListener('click', () => this.openMobileRail());
        }
        if (this.btnCloseRail) {
            this.btnCloseRail.addEventListener('click', () => this.closeMobileRail());
        }
        if (this.railBackdrop) {
            this.railBackdrop.addEventListener('click', () => this.closeMobileRail());
        }
    }

    openMobileRail() {
        if (this.dossierRail) this.dossierRail.classList.add('is-open');
        if (this.railBackdrop) this.railBackdrop.classList.remove('hidden');
    }

    closeMobileRail() {
        if (this.dossierRail) this.dossierRail.classList.remove('is-open');
        if (this.railBackdrop) this.railBackdrop.classList.add('hidden');
    }

    updateSessionBadge() {
        if (this.sessionBadge && this.sessionId) {
            const shortId = this.sessionId.replace(/^sess_/, '').slice(0, 8).toUpperCase();
            this.sessionBadge.textContent = `PHIÊN · ${shortId}`;
        }
    }

    hideWelcomeStage() {
        if (this.welcomeStage) {
            this.welcomeStage.classList.add('hidden');
        }
    }

    showWelcomeStage() {
        if (this.welcomeStage) {
            this.welcomeStage.classList.remove('hidden');
        }
    }

    renderRailPrompts(hasCv) {
        if (!this.railPrompts) return;
        const items = hasCv ? CV_CONTEXT_PROMPTS : GENERAL_PROMPTS;
        this.railPrompts.innerHTML = '';
        for (const text of items) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'rail-prompt-btn';
            btn.textContent = text;
            btn.addEventListener('click', () => {
                this.closeMobileRail();
                this.submitQuickPrompt(text);
            });
            this.railPrompts.appendChild(btn);
        }
    }

    updateDossier(info) {
        if (!info || !info.has_cv) {
            if (this.dossierStatusTag) {
                this.dossierStatusTag.textContent = 'TRỐNG';
                this.dossierStatusTag.classList.remove('is-active');
            }
            if (this.dossierEmpty) this.dossierEmpty.classList.remove('hidden');
            if (this.dossierActive) this.dossierActive.classList.add('hidden');
            this.renderRailPrompts(false);
            return;
        }

        if (this.dossierStatusTag) {
            this.dossierStatusTag.textContent = 'ĐÃ NẠP CV';
            this.dossierStatusTag.classList.add('is-active');
        }
        if (this.dossierEmpty) this.dossierEmpty.classList.add('hidden');
        if (this.dossierActive) this.dossierActive.classList.remove('hidden');

        if (this.dossierName) {
            this.dossierName.textContent = info.candidate_name || 'Ứng viên';
        }
        if (this.dossierTitle) {
            this.dossierTitle.textContent = info.current_title || 'Chưa xác định chức danh';
        }

        const score = info.threat_score !== null && info.threat_score !== undefined
            ? Math.min(100, Math.max(0, Number(info.threat_score)))
            : null;

        if (this.dossierThreatScore) {
            this.dossierThreatScore.textContent = score !== null ? `${score.toFixed(1)}%` : '—';
        }

        if (this.dossierThreatFill) {
            this.dossierThreatFill.classList.remove('risk-moderate', 'risk-high');
            this.dossierThreatFill.style.width = score !== null ? `${score}%` : '0%';
            if (score !== null && score >= 60) {
                this.dossierThreatFill.classList.add('risk-high');
            } else if (score !== null && score >= 30) {
                this.dossierThreatFill.classList.add('risk-moderate');
            }
        }

        if (this.dossierRiskLevel) {
            this.dossierRiskLevel.classList.remove('risk-moderate', 'risk-high');
            const rawLevel = String(info.risk_level || '').trim().toUpperCase();
            const levelMap = { LOW: 'Thấp', MODERATE: 'Trung bình', HIGH: 'Cao', VERY_HIGH: 'Rất cao', 'VERY HIGH': 'Rất cao' };
            const levelText = levelMap[rawLevel] || (score !== null ? (score >= 60 ? 'Cao' : score >= 30 ? 'Trung bình' : 'Thấp') : '—');
            this.dossierRiskLevel.textContent = `Rủi ro: ${levelText}`;
            if (score !== null && score >= 60) {
                this.dossierRiskLevel.classList.add('risk-high');
            } else if (score !== null && score >= 30) {
                this.dossierRiskLevel.classList.add('risk-moderate');
            }
        }

        if (this.dossierTargetRole) {
            this.dossierTargetRole.textContent = info.target_role || 'Đang tổng hợp lộ trình';
        }

        this.renderRailPrompts(true);
    }

    autoExpandTextarea() {
        if (!this.inputText) return;
        this.inputText.style.height = 'auto';
        this.inputText.style.height = Math.min(this.inputText.scrollHeight, 160) + 'px';
    }

    handleFileSelected(file) {
        if (!file) return;
        this.selectedFile = file;

        if (this.attachedFilename && this.attachmentPreview) {
            this.attachedFilename.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
            this.attachmentPreview.classList.remove('hidden');
        }

        if (this.inputText) {
            this.inputText.focus();
        }
    }

    clearAttachment() {
        this.selectedFile = null;
        if (this.fileInput) this.fileInput.value = '';
        if (this.attachmentPreview) this.attachmentPreview.classList.add('hidden');
        if (this.attachedFilename) this.attachedFilename.textContent = '';
    }

    submitQuickPrompt(promptText) {
        if (this.isGenerating || !this.inputText) return;
        this.inputText.value = promptText;
        this.autoExpandTextarea();
        this.sendMessage();
    }

    startNewChat() {
        if (this.isGenerating) return;
        this.sessionId = typeof crypto !== 'undefined' && crypto.randomUUID
            ? crypto.randomUUID()
            : 'sess_' + Date.now() + '_' + Math.random().toString(36).substring(2, 9);
        localStorage.setItem('career_copilot_session', this.sessionId);
        sessionStorage.setItem('career_copilot_session', this.sessionId);
        this.clearAttachment();
        this.updateSessionBadge();
        this.updateDossier(null);
        this.closeMobileRail();

        if (this.messagesContainer) {
            // Preserve #welcome-stage and remove conversation nodes
            Array.from(this.messagesContainer.children).forEach((child) => {
                if (child.id !== 'welcome-stage') {
                    child.remove();
                }
            });
            this.showWelcomeStage();
        }

        if (this.inputText) {
            this.inputText.value = '';
            this.inputText.style.height = 'auto';
            this.inputText.focus();
        }
    }

    async restoreSessionState() {
        if (!this.sessionId) return;
        try {
            const info = await api.getSessionInfo(this.sessionId);
            if (!info) return;

            this.updateDossier(info);

            const hasHistory = info.chat_history && info.chat_history.length > 0;
            if (hasHistory || info.has_cv) {
                this.hideWelcomeStage();
            }

            if (info.has_cv && info.candidate_name && this.messagesContainer) {
                const banner = document.createElement('div');
                banner.className = 'chat-session-banner';
                const threatStr = info.threat_score !== null && info.threat_score !== undefined
                    ? `${Number(info.threat_score).toFixed(1)}%`
                    : 'Đã phân tích';
                banner.innerHTML = `
                    <span>Hồ sơ đang mở: <strong>${this.escapeHtml(info.candidate_name)}</strong> (${this.escapeHtml(info.current_title || 'Ứng viên')}) · Rủi ro AI: <strong>${threatStr}</strong></span>
                `;
                this.messagesContainer.appendChild(banner);
            }

            if (hasHistory && this.messagesContainer) {
                for (const turn of info.chat_history) {
                    if (turn.role === 'user') {
                        this.appendUserMessage(turn.content);
                    } else if (turn.role === 'assistant') {
                        const contentEl = this.appendAssistantMessage(turn.content);
                        if (contentEl) {
                            await this.renderMermaidCharts(contentEl);
                        }
                    }
                }
            }
        } catch (e) {
            console.debug('Session restoration skipped:', e);
        }
    }

    async sendMessage() {
        if (this.isGenerating) return;

        const text = this.inputText ? this.inputText.value.trim() : '';
        const file = this.selectedFile;

        if (!text && !file) return;

        this.isGenerating = true;
        if (this.btnSend) this.btnSend.disabled = true;
        this.hideWelcomeStage();

        const hadFile = Boolean(file);
        this.appendUserMessage(text, file);

        if (this.inputText) {
            this.inputText.value = '';
            this.inputText.style.height = 'auto';
        }
        this.clearAttachment();

        const assistantBubble = this.appendAssistantMessage('');
        assistantBubble.classList.add('typing-cursor');

        let fullOutput = '';

        await api.streamChat(
            this.sessionId,
            text,
            file,
            (token) => {
                fullOutput += token;
                assistantBubble.innerHTML = this.formatMarkdown(fullOutput);
                this.scrollToBottom();
            },
            async () => {
                assistantBubble.classList.remove('typing-cursor');
                assistantBubble.innerHTML = this.formatMarkdown(fullOutput);
                await this.renderMermaidCharts(assistantBubble);
                this.isGenerating = false;
                if (this.btnSend) this.btnSend.disabled = false;
                this.scrollToBottom();
                if (this.inputText) this.inputText.focus();

                if (hadFile) {
                    const info = await api.getSessionInfo(this.sessionId);
                    if (info) this.updateDossier(info);
                }
            },
            (err) => {
                assistantBubble.classList.remove('typing-cursor');
                assistantBubble.innerHTML = `<span style="color:var(--accent-vermilion);font-weight:500;">Lỗi phản hồi: ${this.escapeHtml(err.message)}</span>`;
                this.isGenerating = false;
                if (this.btnSend) this.btnSend.disabled = false;
                this.scrollToBottom();
            }
        );
    }

    appendUserMessage(text, file = null) {
        if (!this.messagesContainer) return;

        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble chat-user';

        const meta = document.createElement('div');
        meta.className = 'chat-turn-meta';
        meta.textContent = 'BẠN';

        const content = document.createElement('div');
        content.className = 'chat-content';

        let innerHtml = '';
        if (file) {
            innerHtml += `
                <div class="user-attachment-badge">
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                    </svg>
                    <span>${this.escapeHtml(file.name)}</span>
                </div>
            `;
        }

        if (text) {
            innerHtml += `<p>${this.escapeHtml(text).replace(/\n/g, '<br/>')}</p>`;
        } else if (file) {
            innerHtml += '<p><em>Đính kèm hồ sơ CV để phân tích chuyên sâu.</em></p>';
        }

        content.innerHTML = innerHtml;
        bubble.appendChild(meta);
        bubble.appendChild(content);

        this.messagesContainer.appendChild(bubble);
        this.scrollToBottom();
    }

    appendAssistantMessage(initialText = '') {
        if (!this.messagesContainer) return null;

        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble chat-assistant';

        const meta = document.createElement('div');
        meta.className = 'chat-turn-meta';
        meta.textContent = 'COPILOT · O*NET';

        const content = document.createElement('div');
        content.className = 'chat-content';
        content.innerHTML = this.formatMarkdown(initialText);

        bubble.appendChild(meta);
        bubble.appendChild(content);

        this.messagesContainer.appendChild(bubble);
        this.scrollToBottom();

        return content;
    }

    scrollToBottom() {
        if (this.messagesContainer) {
            this.messagesContainer.scrollTop = this.messagesContainer.scrollHeight;
        }
    }

    escapeHtml(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    async renderMermaidCharts(container) {
        if (!container) return;
        const nodes = container.querySelectorAll('.mermaid-diagram-container[data-mermaid-code]');
        for (const el of nodes) {
            const encoded = el.getAttribute('data-mermaid-code');
            if (!encoded) continue;
            try {
                const def = decodeURIComponent(encoded);
                await mermaidRenderer.render(el, def);
            } catch (err) {
                console.warn('Mermaid decode/render notice:', err);
            }
        }
    }

    renderTables(text) {
        if (!text || !text.includes('|')) return text;
        const tableRegex = /((?:^[ \t]*\|[^\n]+\|[ \t]*\r?\n)+(?:^[ \t]*\|[ \t]*:?[-]+:?[ \t]*(?:\|[ \t]*:?[-]+:?[ \t]*)+\|[ \t]*\r?\n)(?:^[ \t]*\|[^\n]+\|[ \t]*(?:\r?\n|$))*)/gm;
        return text.replace(tableRegex, (match) => {
            const lines = match.trim().split(/\r?\n/).map(l => l.trim()).filter(Boolean);
            if (lines.length < 2) return match;

            const parseRow = (line) => {
                const trimmed = line.replace(/^\|/, '').replace(/\|$/, '');
                return trimmed.split('|').map(c => c.trim());
            };

            const headerCells = parseRow(lines[0]);
            const delimiterRow = lines[1];
            if (!/^\|?[ \t]*:?[-]+:?[ \t]*(?:\|[ \t]*:?[-]+:?[ \t]*)+\|?$/.test(delimiterRow)) {
                return match;
            }

            let html = '<div class="chat-table-wrapper"><table class="chat-markdown-table">';
            html += '<thead><tr>';
            for (const cell of headerCells) {
                html += `<th>${cell.replace(/\*\*(.*?)\*\*/g, '$1')}</th>`;
            }
            html += '</tr></thead><tbody>';

            for (let i = 2; i < lines.length; i++) {
                const cells = parseRow(lines[i]);
                html += '<tr>';
                for (let j = 0; j < headerCells.length; j++) {
                    const cellVal = cells[j] !== undefined ? cells[j] : '';
                    const formattedCell = cellVal
                        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                        .replace(/(?<![A-Za-z0-9])\*((?:[^\*\n]|(?<=[A-Za-z0-9])\*(?=[A-Za-z0-9]))+?)\*(?![A-Za-z0-9])/g, '<em>$1</em>')
                        .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
                    html += `<td>${formattedCell}</td>`;
                }
                html += '</tr>';
            }
            html += '</tbody></table></div>\n\n';
            return html;
        });
    }

    formatMarkdown(text) {
        if (!text) return '';

        // 1. Extract trailing Colophon metadata line if present
        let bodyText = text;
        let colophonHtml = '';
        const colophonMarker = '\n\n---\n⏱️';
        const markerIdx = bodyText.lastIndexOf(colophonMarker);
        if (markerIdx !== -1) {
            const rawMeta = bodyText.slice(markerIdx + colophonMarker.length).trim();
            bodyText = bodyText.slice(0, markerIdx).trimEnd();
            const timeMatch = rawMeta.match(/([\d.]+\s*ms)/i);
            const flowMatch = rawMeta.match(/Luồng xử lý:\*\*\s*(.+)$/i);
            const timeText = timeMatch ? this.escapeHtml(timeMatch[1]) : '';
            const flowText = flowMatch ? this.escapeHtml(flowMatch[1].trim()) : this.escapeHtml(rawMeta.replace(/\*\*/g, ''));
            colophonHtml = `<div class="essay-colophon"><span class="colophon-badge">${flowText}</span>${timeText ? `<span>${timeText}</span>` : ''}</div>`;
        }

        // 2. Clean isolated '#' characters on single lines
        let cleaned = bodyText.replace(/^\s*#\s*$/gm, '');

        // 3. Extract fenced ```mermaid ... ``` blocks before HTML escaping
        const mermaidBlocks = [];
        cleaned = cleaned.replace(/```mermaid\s*\r?\n([\s\S]*?)```/gi, (_, def) => {
            const idx = mermaidBlocks.length;
            mermaidBlocks.push(def.trim());
            return `@@MERMAID_BLOCK_${idx}@@`;
        });

        // 4. Extract LangGraph live execution progress lines into a crisp timeline block
        const pipelineLines = [];
        const bodyLines = [];
        let seenNonPipelineBody = false;
        for (const line of cleaned.split(/\r?\n/)) {
            const trimmed = line.trim();
            if (!seenNonPipelineBody && trimmed && PIPELINE_PREFIXES.some(p => trimmed.startsWith(p))) {
                pipelineLines.push(trimmed);
            } else {
                if (trimmed && trimmed !== '---') {
                    seenNonPipelineBody = true;
                }
                bodyLines.push(line);
            }
        }
        cleaned = bodyLines.join('\n').replace(/^\s*---\s*\n/, '');

        let pipelineHtml = '';
        if (pipelineLines.length > 0) {
            const stepsMarkup = pipelineLines.map((ln, idx) => {
                const escapedLn = this.escapeHtml(ln)
                    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                    .replace(/(?<![A-Za-z0-9])\*((?:[^\*\n]|(?<=[A-Za-z0-9])\*(?=[A-Za-z0-9]))+?)\*(?![A-Za-z0-9])/g, '<em>$1</em>')
                    .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
                const stepNum = String(idx + 1).padStart(2, '0');
                return `<div class="pipeline-step-item"><span class="pipeline-step-bullet">${stepNum}</span><span>${escapedLn}</span></div>`;
            }).join('');
            pipelineHtml = `<div class="pipeline-steps-log"><div class="pipeline-steps-header">TIẾN TRÌNH XỬ LÝ HỆ THỐNG</div>${stepsMarkup}</div>`;
        }

        // 5. Escape raw HTML to prevent XSS and preserve '<...>' text safely
        const safeText = this.escapeHtml(cleaned);

        // 6. Parse Markdown Tables before newline conversion
        let html = this.renderTables(safeText);

        // 7. Headers, bold, italics, code, lists
        html = html
            .replace(/^### (.*?)(?:\r?\n|$)/gm, '<h3>$1</h3>')
            .replace(/^## (.*?)(?:\r?\n|$)/gm, '<h3>$1</h3>')
            .replace(/^# (.*?)(?:\r?\n|$)/gm, '<h3>$1</h3>')
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/(?<![A-Za-z0-9])\*((?:[^\*\n]|(?<=[A-Za-z0-9])\*(?=[A-Za-z0-9]))+?)\*(?![A-Za-z0-9])/g, '<em>$1</em>')
            .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>')
            .replace(/^---$/gm, '<hr/>')
            .replace(/^\s*[\-\*•]\s+(.*$)/gm, '<li>$1</li>')
            .replace(/^\s*\d+\.\s+(.*$)/gm, '<li>$1</li>');

        // 8. Group contiguous list items
        html = html.replace(/((?:<li>[\s\S]*?<\/li>\s*)+)/g, '<ul class="chat-list">$1</ul>');

        // 9. Restore Mermaid containers safely
        html = html.replace(/@@MERMAID_BLOCK_(\d+)@@/g, (_, idxStr) => {
            const idx = Number(idxStr);
            const rawDef = mermaidBlocks[idx] || '';
            const encoded = encodeURIComponent(rawDef);
            return `<div class="mermaid-diagram-container" data-mermaid-code="${encoded}"><pre class="mermaid-source">${this.escapeHtml(rawDef)}</pre></div>`;
        });

        // 10. Newlines outside tables, lists, and mermaid wrappers
        const parts = html.split(/(<div class="chat-table-wrapper">[\s\S]*?<\/div>|<ul class="chat-list">[\s\S]*?<\/ul>|<div class="mermaid-diagram-container"[\s\S]*?<\/div>)/g);
        for (let i = 0; i < parts.length; i++) {
            if (
                !parts[i].startsWith('<div class="chat-table-wrapper">') &&
                !parts[i].startsWith('<ul class="chat-list">') &&
                !parts[i].startsWith('<div class="mermaid-diagram-container"')
            ) {
                parts[i] = parts[i]
                    .replace(/\n\n/g, '<br/><br/>')
                    .replace(/\n/g, '<br/>');
            }
        }

        return `${pipelineHtml}${parts.join('')}${colophonHtml}`;
    }
}

// Initialize on DOM ready
document.addEventListener('DOMContentLoaded', () => {
    window.chatApp = new ChatApp();
});
