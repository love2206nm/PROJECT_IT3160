/**
 * Mermaid Diagram Renderer for Career Transition & State Graphs.
 * Styled to match the Editorial Paper Atelier palette (#FAF8F3 paper, #171614 ink, #C84B31 vermilion).
 */

export const mermaidRenderer = {
    initialized: false,

    async init() {
        if (this.initialized) return;
        if (window.mermaid) {
            window.mermaid.initialize({
                startOnLoad: false,
                theme: 'base',
                securityLevel: 'strict',
                themeVariables: {
                    darkMode: false,
                    background: '#FAF8F3',
                    primaryColor: '#EFEAE0',
                    primaryTextColor: '#171614',
                    primaryBorderColor: '#171614',
                    lineColor: '#524E48',
                    secondaryColor: '#EAE3D5',
                    tertiaryColor: '#F6F3EC',
                    activeTaskBkgColor: '#C84B31',
                    activeTaskBorderColor: '#C84B31',
                    doneTaskBkgColor: '#2D6A4F',
                    doneTaskBorderColor: '#2D6A4F',
                    taskBkgColor: '#171614',
                    taskBorderColor: '#171614',
                    taskTextColor: '#FAF8F3',
                    taskTextOutsideColor: '#171614',
                    gridColor: '#D6CFC2',
                    todayLineColor: '#C84B31',
                    fontFamily: 'Plus Jakarta Sans, sans-serif',
                    fontSize: '13px'
                }
            });
            this.initialized = true;
        }
    },

    /**
     * Render a mermaid graph definition into a DOM element (or by ID).
     * @param {string|HTMLElement} target - Target HTML element or element ID
     * @param {string} graphDefinition - Mermaid diagram syntax
     */
    async render(target, graphDefinition) {
        const container = typeof target === 'string' ? document.getElementById(target) : target;
        if (!container || !graphDefinition) return;

        await this.init();
        if (!window.mermaid) return;

        try {
            const uniqueId = `mermaid-svg-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
            const { svg } = await window.mermaid.render(uniqueId, graphDefinition.trim());
            container.innerHTML = svg;
            container.classList.add('mermaid-rendered');
        } catch (err) {
            console.warn('Failed to render Mermaid chart:', err);
        }
    }
};
