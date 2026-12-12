/**
 * APEX-146: Provider Setup Wizard (ATLAS/Ollama/llama.cpp/Cloud)
 * 
 * A step-by-step wizard for configuring model providers in Whisper APEX.
 * Supports ATLAS, Ollama, llama.cpp, and cloud providers (OpenAI, Anthropic, etc.)
 */

(function(global) {
  'use strict';

  // Provider type definitions
  const PROVIDER_TYPES = {
    atlas: {
      id: 'atlas',
      name: 'Whisper ATLAS',
      description: 'Local ATLAS runtime with GGUF models',
      icon: '🧠',
      fields: [
        { id: 'baseUrl', label: 'ATLAS API URL', type: 'url', default: 'http://localhost:8080', required: true },
        { id: 'apiKey', label: 'API Key (optional)', type: 'password', required: false },
        { id: 'modelPath', label: 'Model Directory', type: 'text', placeholder: '/models', required: false },
      ],
      testEndpoint: '/v1/models',
    },
    ollama: {
      id: 'ollama',
      name: 'Ollama',
      description: 'Local Ollama server',
      icon: '🦙',
      fields: [
        { id: 'baseUrl', label: 'Ollama URL', type: 'url', default: 'http://localhost:11434', required: true },
        { id: 'apiKey', label: 'API Key (optional)', type: 'password', required: false },
      ],
      testEndpoint: '/api/tags',
    },
    llamacpp: {
      id: 'llamacpp',
      name: 'llama.cpp Server',
      description: 'llama.cpp HTTP server',
      icon: '⚡',
      fields: [
        { id: 'baseUrl', label: 'Server URL', type: 'url', default: 'http://localhost:8080', required: true },
        { id: 'apiKey', label: 'API Key (optional)', type: 'password', required: false },
        { id: 'model', label: 'Model Name', type: 'text', placeholder: 'e.g., llama-3-8b', required: false },
      ],
      testEndpoint: '/v1/models',
    },
    openai: {
      id: 'openai',
      name: 'OpenAI',
      description: 'OpenAI API (GPT-4, GPT-3.5, etc.)',
      icon: '🤖',
      fields: [
        { id: 'apiKey', label: 'API Key', type: 'password', required: true },
        { id: 'baseUrl', label: 'API Base URL', type: 'url', default: 'https://api.openai.com/v1', required: false },
        { id: 'organization', label: 'Organization ID', type: 'text', required: false },
      ],
      testEndpoint: '/models',
    },
    anthropic: {
      id: 'anthropic',
      name: 'Anthropic',
      description: 'Anthropic API (Claude models)',
      icon: '🎭',
      fields: [
        { id: 'apiKey', label: 'API Key', type: 'password', required: true },
        { id: 'baseUrl', label: 'API Base URL', type: 'url', default: 'https://api.anthropic.com/v1', required: false },
      ],
      testEndpoint: '/models',
    },
    custom: {
      id: 'custom',
      name: 'Custom OpenAI-Compatible',
      description: 'Any OpenAI-compatible API endpoint',
      icon: '🔧',
      fields: [
        { id: 'name', label: 'Provider Name', type: 'text', required: true },
        { id: 'baseUrl', label: 'API Base URL', type: 'url', required: true },
        { id: 'apiKey', label: 'API Key', type: 'password', required: true },
        { id: 'modelPrefix', label: 'Model Prefix (optional)', type: 'text', required: false },
      ],
      testEndpoint: '/models',
    },
  };

  // Wizard state
  class ProviderWizard {
    constructor(options = {}) {
      this.container = options.container || document.body;
      this.onComplete = options.onComplete || (() => {});
      this.onCancel = options.onCancel || (() => {});
      this.existingProviders = options.existingProviders || [];
      
      this.currentStep = 0;
      this.selectedProvider = null;
      this.formData = {};
      this.testResults = {};
      
      this.steps = [
        { id: 'select', title: 'Select Provider', render: this.renderSelectStep.bind(this) },
        { id: 'configure', title: 'Configure', render: this.renderConfigureStep.bind(this) },
        { id: 'test', title: 'Test Connection', render: this.renderTestStep.bind(this) },
        { id: 'complete', title: 'Complete', render: this.renderCompleteStep.bind(this) },
      ];
    }

    // Initialize and render wizard
    init() {
      this.render();
      this.bindEvents();
    }

    render() {
      this.container.innerHTML = this.getWizardHTML();
      this.renderStep();
    }

    getWizardHTML() {
      return `
        <div class="provider-wizard" role="dialog" aria-labelledby="wizard-title">
          <header class="wizard-header">
            <h1 id="wizard-title">Provider Setup Wizard</h1>
            <p class="wizard-subtitle">Configure a model provider for Whisper APEX</p>
          </header>
          
          <nav class="wizard-progress" aria-label="Wizard progress">
            ${this.steps.map((step, i) => `
              <div class="progress-step ${i < this.currentStep ? 'completed' : ''} ${i === this.currentStep ? 'active' : ''}" data-step="${i}">
                <span class="step-number">${i + 1}</span>
                <span class="step-label">${step.title}</span>
              </div>
              ${i < this.steps.length - 1 ? '<div class="progress-connector"></div>' : ''}
            `).join('')}
          </nav>

          <main class="wizard-content" id="wizard-content">
            <!-- Step content rendered here -->
          </main>

          <footer class="wizard-footer">
            <button type="button" class="btn btn-secondary" id="btn-back" disabled>Back</button>
            <button type="button" class="btn btn-primary" id="btn-next">Next</button>
            <button type="button" class="btn btn-danger" id="btn-cancel">Cancel</button>
          </footer>
        </div>
      `;
    }

    renderStep() {
      const content = document.getElementById('wizard-content');
      const step = this.steps[this.currentStep];
      content.innerHTML = step.render();
      
      // Update progress indicators
      document.querySelectorAll('.progress-step').forEach((el, i) => {
        el.classList.toggle('completed', i < this.currentStep);
        el.classList.toggle('active', i === this.currentStep);
      });

      // Update button states
      const btnBack = document.getElementById('btn-back');
      const btnNext = document.getElementById('btn-next');
      const btnCancel = document.getElementById('btn-cancel');

      btnBack.disabled = this.currentStep === 0;
      btnNext.textContent = this.currentStep === this.steps.length - 1 ? 'Finish' : 'Next';
      
      if (this.currentStep === this.steps.length - 1) {
        btnNext.classList.add('btn-success');
        btnNext.classList.remove('btn-primary');
      } else {
        btnNext.classList.add('btn-primary');
        btnNext.classList.remove('btn-success');
      }
    }

    // Step 1: Provider Selection
    renderSelectStep() {
      return `
        <div class="wizard-step select-step">
          <h2>Select Provider Type</h2>
          <p class="step-description">Choose the type of model provider you want to configure.</p>
          
          <div class="provider-grid" role="listbox" aria-label="Provider types">
            ${Object.values(PROVIDER_TYPES).map(provider => `
              <button type="button" 
                class="provider-card ${this.selectedProvider === provider.id ? 'selected' : ''}" 
                data-provider="${provider.id}"
                role="option"
                aria-selected="${this.selectedProvider === provider.id}">
                <span class="provider-icon">${provider.icon}</span>
                <h3 class="provider-name">${provider.name}</h3>
                <p class="provider-description">${provider.description}</p>
              </button>
            `).join('')}
          </div>

          ${this.existingProviders.length > 0 ? `
            <div class="existing-providers">
              <h3>Existing Providers</h3>
              <ul>
                ${this.existingProviders.map(p => `
                  <li>${p.name} (${p.type}) - ${p.status || 'configured'}</li>
                `).join('')}
              </ul>
            </div>
          ` : ''}
        </div>
      `;
    }

    // Step 2: Configuration Form
    renderConfigureStep() {
      if (!this.selectedProvider) {
        return '<div class="error">No provider selected. Please go back and select one.</div>';
      }

      const provider = PROVIDER_TYPES[this.selectedProvider];
      
      return `
        <div class="wizard-step configure-step">
          <h2>Configure ${provider.name}</h2>
          <p class="step-description">Enter the connection details for your ${provider.name} provider.</p>
          
          <form id="provider-form" class="provider-form">
            ${provider.fields.map(field => `
              <div class="form-field">
                <label for="field-${field.id}">${field.label}${field.required ? ' *' : ''}</label>
                <input 
                  type="${field.type}" 
                  id="field-${field.id}" 
                  name="${field.id}"
                  placeholder="${field.placeholder || ''}"
                  value="${this.formData[field.id] || field.default || ''}"
                  ${field.required ? 'required' : ''}
                  autocomplete="${field.type === 'password' ? 'new-password' : 'on'}"
                >
                ${field.help ? `<span class="field-help">${field.help}</span>` : ''}
              </div>
            `).join('')}
            
            <div class="form-field">
              <label>
                <input type="checkbox" name="setDefault" ${this.formData.setDefault ? 'checked' : ''}>
                Set as default provider
              </label>
            </div>
            
            <div class="form-field">
              <label>
                <input type="checkbox" name="enableStreaming" ${this.formData.enableStreaming !== false ? 'checked' : ''}>
                Enable streaming responses
              </label>
            </div>
          </form>
        </div>
      `;
    }

    // Step 3: Test Connection
    renderTestStep() {
      if (!this.selectedProvider) {
        return '<div class="error">No provider selected.</div>';
      }

      const provider = PROVIDER_TYPES[this.selectedProvider];
      const isTesting = this.testResults.testing === true;
      const hasResult = this.testResults.success !== undefined;

      return `
        <div class="wizard-step test-step">
          <h2>Test Connection</h2>
          <p class="step-description">Verify that APEX can connect to your ${provider.name} provider.</p>
          
          <div class="test-config-summary">
            <h3>Configuration Summary</h3>
            <dl>
              ${Object.entries(this.formData).filter(([k]) => !['setDefault', 'enableStreaming'].includes(k)).map(([key, value]) => `
                <dt>${key}</dt>
                <dd>${key.includes('key') || key.includes('password') ? '••••••••' : value}</dd>
              `).join('')}
            </dl>
          </div>

          <div class="test-result ${hasResult ? (this.testResults.success ? 'success' : 'error') : ''}">
            ${isTesting ? `
              <div class="test-running">
                <div class="spinner"></div>
                <p>Testing connection to ${provider.name}...</p>
              </div>
            ` : hasResult ? `
              <div class="test-complete ${this.testResults.success ? 'success' : 'error'}">
                <span class="result-icon">${this.testResults.success ? '✓' : '✗'}</span>
                <p>${this.testResults.message}</p>
                ${this.testResults.details ? `<pre>${this.testResults.details}</pre>` : ''}
              </div>
            ` : `
              <div class="test-pending">
                <p>Click "Test Connection" to verify your configuration.</p>
              </div>
            `}
          </div>

          <div class="test-actions">
            <button type="button" class="btn btn-primary" id="btn-test" ${isTesting || hasResult ? 'disabled' : ''}>
              ${isTesting ? 'Testing...' : hasResult ? 'Re-test' : 'Test Connection'}
            </button>
          </div>
        </div>
      `;
    }

    // Step 4: Complete
    renderCompleteStep() {
      const provider = this.selectedProvider ? PROVIDER_TYPES[this.selectedProvider] : null;
      
      return `
        <div class="wizard-step complete-step">
          <h2>${provider ? `Provider "${provider.name}" Configured` : 'Setup Complete'}</h2>
          
          <div class="completion-summary">
            <h3>Summary</h3>
            <dl>
              <dt>Provider Type</dt>
              <dd>${provider ? `${provider.icon} ${provider.name}` : 'Unknown'}</dd>
              ${Object.entries(this.formData).filter(([k]) => !['setDefault', 'enableStreaming'].includes(k)).map(([key, value]) => `
                <dt>${key}</dt>
                <dd>${key.includes('key') || key.includes('password') ? '••••••••' : value}</dd>
              `).join('')}
              <dt>Default Provider</dt>
              <dd>${this.formData.setDefault ? 'Yes' : 'No'}</dd>
              <dt>Streaming Enabled</dt>
              <dd>${this.formData.enableStreaming !== false ? 'Yes' : 'No'}</dd>
              <dt>Connection Test</dt>
              <dd>${this.testResults.success ? '✓ Passed' : '✗ Failed / Not tested'}</dd>
            </dl>
          </div>

          <div class="completion-actions">
            <button type="button" class="btn btn-primary" id="btn-save">Save Provider</button>
            <button type="button" class="btn btn-secondary" id="btn-add-another">Add Another Provider</button>
          </div>
        </div>
      `;
    }

    // Event binding
    bindEvents() {
      // Provider selection
      this.container.addEventListener('click', (e) => {
        const card = e.target.closest('.provider-card');
        if (card && this.currentStep === 0) {
          this.selectProvider(card.dataset.provider);
        }
      });

      // Form inputs
      this.container.addEventListener('input', (e) => {
        if (e.target.matches('#provider-form input, #provider-form select')) {
          this.formData[e.target.name] = e.target.type === 'checkbox' ? e.target.checked : e.target.value;
        }
      });

      // Navigation buttons
      this.container.addEventListener('click', (e) => {
        if (e.target.id === 'btn-back') this.goBack();
        if (e.target.id === 'btn-next') this.goNext();
        if (e.target.id === 'btn-cancel') this.cancel();
        if (e.target.id === 'btn-test') this.testConnection();
        if (e.target.id === 'btn-save') this.saveProvider();
        if (e.target.id === 'btn-add-another') this.addAnother();
      });

      // Keyboard navigation
      this.container.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && e.target.tagName !== 'TEXTAREA') {
          e.preventDefault();
          if (this.currentStep < this.steps.length - 1) this.goNext();
          else this.saveProvider();
        }
        if (e.key === 'Escape') this.cancel();
      });
    }

    // Provider selection
    selectProvider(providerId) {
      this.selectedProvider = providerId;
      this.formData = {};
      this.testResults = {};
      
      // Update UI
      document.querySelectorAll('.provider-card').forEach(card => {
        card.classList.toggle('selected', card.dataset.provider === providerId);
        card.setAttribute('aria-selected', card.dataset.provider === providerId);
      });
    }

    // Navigation
    goBack() {
      if (this.currentStep > 0) {
        this.currentStep--;
        this.renderStep();
      }
    }

    goNext() {
      // Validate current step
      if (!this.validateStep()) return;

      if (this.currentStep < this.steps.length - 1) {
        this.currentStep++;
        this.renderStep();
      } else {
        this.saveProvider();
      }
    }

    validateStep() {
      switch (this.currentStep) {
        case 0: // Select
          if (!this.selectedProvider) {
            this.showError('Please select a provider type');
            return false;
          }
          return true;
        case 1: // Configure
          const provider = PROVIDER_TYPES[this.selectedProvider];
          const requiredFields = provider.fields.filter(f => f.required);
          for (const field of requiredFields) {
            if (!this.formData[field.id]) {
              this.showError(`Please fill in required field: ${field.label}`);
              document.getElementById(`field-${field.id}`)?.focus();
              return false;
            }
          }
          return true;
        case 2: // Test
          return true; // Optional
        default:
          return true;
      }
    }

    // Test connection
    async testConnection() {
      const provider = PROVIDER_TYPES[this.selectedProvider];
      const baseUrl = this.formData.baseUrl || provider.fields.find(f => f.id === 'baseUrl')?.default;
      const apiKey = this.formData.apiKey;
      
      this.testResults = { testing: true };
      this.renderStep();

      try {
        const url = new URL(provider.testEndpoint, baseUrl).toString();
        const headers = { 'Content-Type': 'application/json' };
        if (apiKey) headers['Authorization'] = `Bearer ${apiKey}`;

        const response = await fetch(url, { headers, signal: AbortSignal.timeout(10000) });
        
        if (response.ok) {
          const data = await response.json().catch(() => ({}));
          this.testResults = {
            success: true,
            message: `Successfully connected to ${provider.name}`,
            details: `Status: ${response.status}\nModels found: ${Array.isArray(data.models) ? data.models.length : Array.isArray(data.data) ? data.data.length : 'unknown'}`,
          };
        } else {
          this.testResults = {
            success: false,
            message: `Connection failed: ${response.status} ${response.statusText}`,
            details: await response.text().catch(() => 'No response body'),
          };
        }
      } catch (error) {
        this.testResults = {
          success: false,
          message: `Connection error: ${error.message}`,
          details: error.stack,
        };
      }

      this.renderStep();
    }

    // Save provider
    saveProvider() {
      const providerConfig = {
        id: `provider_${Date.now()}`,
        type: this.selectedProvider,
        name: PROVIDER_TYPES[this.selectedProvider].name,
        config: { ...this.formData },
        testResult: this.testResults,
        createdAt: new Date().toISOString(),
      };

      this.onComplete(providerConfig);
      this.close();
    }

    // Add another provider
    addAnother() {
      this.currentStep = 0;
      this.selectedProvider = null;
      this.formData = {};
      this.testResults = {};
      this.renderStep();
    }

    // Cancel
    cancel() {
      this.onCancel();
      this.close();
    }

    close() {
      this.container.innerHTML = '';
    }

    showError(message) {
      // Simple toast notification
      const toast = document.createElement('div');
      toast.className = 'wizard-toast error';
      toast.textContent = message;
      document.body.appendChild(toast);
      setTimeout(() => toast.remove(), 3000);
    }
  }

  // Export
  global.ProviderWizard = ProviderWizard;
  global.PROVIDER_TYPES = PROVIDER_TYPES;

})(typeof window !== 'undefined' ? window : global);

// CSS Styles (injected if not present)
if (typeof document !== 'undefined' && !document.getElementById('wizard-styles')) {
  const style = document.createElement('style');
  style.id = 'wizard-styles';
  style.textContent = `
    .provider-wizard {
      max-width: 700px;
      margin: 2rem auto;
      padding: 2rem;
      background: var(--bg-secondary, #1e1e2e);
      border-radius: 12px;
      box-shadow: 0 8px 32px rgba(0,0,0,0.3);
      font-family: system-ui, -apple-system, sans-serif;
      color: var(--text-primary, #cdd6f4);
    }

    .wizard-header {
      text-align: center;
      margin-bottom: 2rem;
      padding-bottom: 1rem;
      border-bottom: 1px solid var(--border, #313244);
    }
    .wizard-header h1 { margin: 0; font-size: 1.75rem; }
    .wizard-subtitle { margin: 0.5rem 0 0; color: var(--text-muted, #6c7086); }

    .wizard-progress {
      display: flex;
      justify-content: space-between;
      margin-bottom: 2rem;
      position: relative;
    }
    .wizard-progress::before {
      content: '';
      position: absolute;
      top: 14px;
      left: 0;
      right: 0;
      height: 2px;
      background: var(--border, #313244);
      z-index: 0;
    }
    .progress-step {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 0.5rem;
      position: relative;
      z-index: 1;
      flex: 1;
    }
    .step-number {
      width: 28px;
      height: 28px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      background: var(--bg-tertiary, #313244);
      color: var(--text-muted, #6c7086);
      font-weight: 600;
      font-size: 0.875rem;
      transition: all 0.2s;
    }
    .progress-step.active .step-number {
      background: var(--accent, #89b4fa);
      color: var(--bg-primary, #1e1e2e);
    }
    .progress-step.completed .step-number {
      background: var(--success, #a6e3a1);
      color: var(--bg-primary, #1e1e2e);
    }
    .progress-step.completed .step-number::after {
      content: '✓';
    }
    .step-label {
      font-size: 0.75rem;
      color: var(--text-muted, #6c7086);
      text-align: center;
      white-space: nowrap;
    }
    .progress-step.active .step-label {
      color: var(--accent, #89b4fa);
      font-weight: 500;
    }

    .wizard-content {
      min-height: 300px;
    }

    .wizard-footer {
      display: flex;
      justify-content: space-between;
      gap: 1rem;
      margin-top: 2rem;
      padding-top: 1.5rem;
      border-top: 1px solid var(--border, #313244);
    }

    .btn {
      padding: 0.75rem 1.5rem;
      border-radius: 8px;
      font-weight: 600;
      font-size: 0.9375rem;
      cursor: pointer;
      transition: all 0.15s;
      border: none;
    }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary { background: var(--accent, #89b4fa); color: var(--bg-primary, #1e1e2e); }
    .btn-primary:hover:not(:disabled) { filter: brightness(1.1); }
    .btn-secondary { background: var(--bg-tertiary, #313244); color: var(--text-primary, #cdd6f4); }
    .btn-secondary:hover:not(:disabled) { background: var(--border, #45475a); }
    .btn-success { background: var(--success, #a6e3a1); color: var(--bg-primary, #1e1e2e); }
    .btn-danger { background: var(--error, #f38ba8); color: var(--bg-primary, #1e1e2e); }

    /* Step Styles */
    .wizard-step h2 { margin: 0 0 0.5rem; font-size: 1.5rem; }
    .step-description { color: var(--text-muted, #6c7086); margin-bottom: 1.5rem; }

    /* Provider Grid */
    .provider-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      margin-top: 1rem;
    }
    .provider-card {
      padding: 1.5rem;
      border: 2px solid var(--border, #313244);
      border-radius: 12px;
      background: var(--bg-tertiary, #313244);
      cursor: pointer;
      text-align: center;
      transition: all 0.2s;
    }
    .provider-card:hover { border-color: var(--accent, #89b4fa); }
    .provider-card.selected {
      border-color: var(--accent, #89b4fa);
      background: rgba(137, 180, 250, 0.1);
    }
    .provider-icon { font-size: 2.5rem; display: block; margin-bottom: 0.5rem; }
    .provider-name { margin: 0 0 0.5rem; font-size: 1.125rem; }
    .provider-description { margin: 0; font-size: 0.875rem; color: var(--text-muted, #6c7086); }

    /* Form Styles */
    .provider-form { display: flex; flex-direction: column; gap: 1rem; }
    .form-field { display: flex; flex-direction: column; gap: 0.375rem; }
    .form-field label { font-weight: 500; font-size: 0.875rem; }
    .form-field input[type="text"],
    .form-field input[type="url"],
    .form-field input[type="password"] {
      padding: 0.75rem 1rem;
      border: 1px solid var(--border, #313244);
      border-radius: 8px;
      background: var(--bg-primary, #1e1e2e);
      color: var(--text-primary, #cdd6f4);
      font-size: 1rem;
    }
    .form-field input:focus { outline: none; border-color: var(--accent, #89b4fa); }
    .form-field input[type="checkbox"] { width: 1.125rem; height: 1.125rem; accent-color: var(--accent, #89b4fa); }
    .field-help { font-size: 0.75rem; color: var(--text-muted, #6c7086); }

    /* Test Step */
    .test-config-summary {
      background: var(--bg-tertiary, #313244);
      padding: 1rem;
      border-radius: 8px;
      margin-bottom: 1.5rem;
    }
    .test-config-summary h3 { margin: 0 0 0.75rem; font-size: 1rem; }
    .test-config-summary dl { display: grid; grid-template-columns: 120px 1fr; gap: 0.5rem 1rem; margin: 0; }
    .test-config-summary dt { color: var(--text-muted, #6c7086); font-size: 0.875rem; }
    .test-config-summary dd { margin: 0; font-family: monospace; font-size: 0.875rem; }

    .test-result { padding: 1.5rem; border-radius: 8px; text-align: center; }
    .test-pending { color: var(--text-muted, #6c7086); }
    .test-running .spinner {
      width: 40px; height: 40px;
      border: 3px solid var(--border, #313244);
      border-top-color: var(--accent, #89b4fa);
      border-radius: 50%;
      margin: 0 auto 1rem;
      animation: spin 1s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .test-complete.success { background: rgba(166, 227, 161, 0.15); border: 1px solid var(--success, #a6e3a1); }
    .test-complete.error { background: rgba(243, 139, 168, 0.15); border: 1px solid var(--error, #f38ba8); }
    .result-icon { font-size: 2rem; display: block; margin-bottom: 0.5rem; }
    .test-complete pre { text-align: left; background: var(--bg-primary, #1e1e2e); padding: 1rem; border-radius: 6px; overflow: auto; font-size: 0.75rem; }

    /* Complete Step */
    .completion-summary dl { display: grid; grid-template-columns: 150px 1fr; gap: 0.5rem 1rem; margin: 1rem 0; }
    .completion-summary dt { color: var(--text-muted, #6c7086); }
    .completion-summary dd { margin: 0; font-family: monospace; }
    .completion-actions { display: flex; gap: 1rem; justify-content: center; margin-top: 2rem; }

    /* Toast */
    .wizard-toast {
      position: fixed;
      bottom: 2rem;
      left: 50%;
      transform: translateX(-50%);
      padding: 1rem 1.5rem;
      border-radius: 8px;
      background: var(--error, #f38ba8);
      color: var(--bg-primary, #1e1e2e);
      font-weight: 600;
      z-index: 10000;
      animation: slideUp 0.3s ease;
    }
    @keyframes slideUp { from { opacity: 0; transform: translateX(-50%) translateY(1rem); } to { opacity: 1; transform: translateX(-50%) translateY(0); } }
  `;
  document.head.appendChild(style);
}
