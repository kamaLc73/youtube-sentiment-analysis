// YouTube Sentiment Analysis Chrome Extension
// Minimal popup script

class SentimentAnalyzer {
  constructor() {
    this.apiUrl = 'http://localhost:8000';
    this.comments = [];
    this.filteredComments = [];
    this.currentFilter = 'all';
    this.themeMode = 'auto'; // 'auto', 'light', 'dark'
    this.isAnalyzing = false;

    this.init();
  }

  init() {
    this.bindEvents();
    this.loadSettings();
    this.setupSystemThemeListener();
    this.checkApiStatus();
  }

  bindEvents() {
    document.getElementById('analyze-btn').addEventListener('click', () => this.analyzeComments());
    document.getElementById('theme-toggle').addEventListener('click', () => this.toggleTheme());

    document.querySelectorAll('.filter-btn').forEach(btn => {
      btn.addEventListener('click', (e) => this.setFilter(e.target.dataset.filter));
    });
  }

  loadSettings() {
    chrome.storage.local.get(['themeMode'], (result) => {
      this.themeMode = result.themeMode || 'auto';
      this.updateTheme();
    });
  }

  setupSystemThemeListener() {
    const darkModeQuery = window.matchMedia('(prefers-color-scheme: dark)');
    darkModeQuery.addEventListener('change', () => {
      if (this.themeMode === 'auto') {
        this.updateTheme();
      }
    });
  }

  updateTheme() {
    let isDark = false;

    if (this.themeMode === 'auto') {
      isDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
      document.getElementById('theme-icon').textContent = '🌓';
    } else if (this.themeMode === 'dark') {
      isDark = true;
      document.getElementById('theme-icon').textContent = '☀️';
    } else {
      isDark = false;
      document.getElementById('theme-icon').textContent = '🌙';
    }

    document.body.classList.toggle('dark-mode', isDark);
  }

  toggleTheme() {
    // Cycle through: auto -> light -> dark -> auto
    if (this.themeMode === 'auto') {
      this.themeMode = 'light';
    } else if (this.themeMode === 'light') {
      this.themeMode = 'dark';
    } else {
      this.themeMode = 'auto';
    }

    this.updateTheme();
    chrome.storage.local.set({ themeMode: this.themeMode });
  }

  async checkApiStatus() {
    try {
      const response = await fetch(`${this.apiUrl}/health`);
      const data = await response.json();
      if (data.status === 'healthy') {
        this.showStatus('API connected', 'success');
      }
    } catch (error) {
      this.showStatus('Cannot connect to API', 'error');
    }
  }

  showStatus(message, type = 'info') {
    const statusEl = document.getElementById('status');
    const errorEl = document.getElementById('error');

    statusEl.classList.add('hidden');
    errorEl.classList.add('hidden');

    if (type === 'error') {
      errorEl.textContent = message;
      errorEl.classList.remove('hidden');
    } else {
      statusEl.textContent = message;
      statusEl.classList.remove('hidden');
    }
  }

  async getCurrentTab() {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    return tab;
  }

  async extractComments() {
    const tab = await this.getCurrentTab();

    if (!tab.url.includes('youtube.com/watch')) {
      throw new Error('Please navigate to a YouTube video');
    }

    const response = await chrome.tabs.sendMessage(tab.id, { action: 'extractComments' });
    this.comments = response.comments || [];

    if (this.comments.length === 0) {
      throw new Error('No comments found');
    }

    return this.comments;
  }

  async analyzeComments() {
    if (this.isAnalyzing) return;

    this.isAnalyzing = true;
    const analyzeBtn = document.getElementById('analyze-btn');
    const originalText = analyzeBtn.textContent;

    try {
      analyzeBtn.textContent = 'Analyzing...';
      analyzeBtn.disabled = true;

      this.showStatus('Extracting comments...', 'info');
      this.comments = await this.extractComments();

      const validComments = this.comments
        .filter(c => c.text && c.text.trim().length > 0 && c.text.length <= 5000)
        .slice(0, 100);

      if (validComments.length === 0) {
        throw new Error('No valid comments found');
      }

      this.showStatus(`Analyzing ${validComments.length} comments...`, 'info');

      const texts = validComments.map(c => c.text.trim());
      const response = await fetch(`${this.apiUrl}/predict_batch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ comments: texts })
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      const results = await response.json();

      validComments.forEach((comment, index) => {
        comment.sentiment = results.predictions[index].sentiment;
        comment.confidence = results.predictions[index].confidence;
      });

      this.comments = validComments;
      this.updateStatistics();
      this.displayResults();

      this.showStatus(`Analysis complete!`, 'success');

    } catch (error) {
      console.error('Analysis error:', error);
      this.showStatus(error.message, 'error');
    } finally {
      this.isAnalyzing = false;
      analyzeBtn.textContent = originalText;
      analyzeBtn.disabled = false;
    }
  }

  updateStatistics() {
    const stats = { positive: 0, neutral: 0, negative: 0, total: this.comments.length };

    const sentimentMap = {
      'positif': 'positive',
      'neutre': 'neutral',
      'négatif': 'negative'
    };

    this.comments.forEach(comment => {
      const sentiment = sentimentMap[comment.sentiment] || 'neutral';
      stats[sentiment]++;
    });

    document.getElementById('positive-count').textContent = stats.positive;
    document.getElementById('neutral-count').textContent = stats.neutral;
    document.getElementById('negative-count').textContent = stats.negative;

    const positivePercent = stats.total > 0 ? (stats.positive / stats.total) * 100 : 0;
    const neutralPercent = stats.total > 0 ? (stats.neutral / stats.total) * 100 : 0;
    const negativePercent = stats.total > 0 ? (stats.negative / stats.total) * 100 : 0;

    document.getElementById('positive-bar').style.width = `${positivePercent}%`;
    document.getElementById('neutral-bar').style.width = `${neutralPercent}%`;
    document.getElementById('negative-bar').style.width = `${negativePercent}%`;

    document.getElementById('totalComments').textContent = `${stats.total} comments analyzed`;
    document.getElementById('statistics').classList.remove('hidden');
    document.getElementById('filters').classList.remove('hidden');
  }

  displayResults() {
    this.applyFilter();
    document.getElementById('results').classList.remove('hidden');
  }

  setFilter(filter) {
    this.currentFilter = filter;

    document.querySelectorAll('.filter-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.filter === filter);
    });

    this.applyFilter();
  }

  applyFilter() {
    if (this.currentFilter === 'all') {
      this.filteredComments = [...this.comments];
    } else {
      const filterMap = {
        'positive': 'positif',
        'neutral': 'neutre',
        'negative': 'négatif'
      };

      const sentiment = filterMap[this.currentFilter];
      this.filteredComments = this.comments.filter(c => c.sentiment === sentiment);
    }

    this.renderComments();
  }

  renderComments() {
    const container = document.getElementById('comments-list');
    container.innerHTML = '';

    if (this.filteredComments.length === 0) {
      container.innerHTML = '<div class="no-comments">No comments match filter</div>';
      return;
    }

    const sorted = [...this.filteredComments].sort((a, b) => b.confidence - a.confidence);

    sorted.forEach(comment => {
      container.appendChild(this.createCommentElement(comment));
    });
  }

  createCommentElement(comment) {
    const sentimentMap = {
      'positif': 'positive',
      'neutre': 'neutral',
      'négatif': 'negative'
    };

    const sentiment = sentimentMap[comment.sentiment] || 'neutral';
    const label = sentiment.charAt(0).toUpperCase() + sentiment.slice(1);

    const div = document.createElement('div');
    div.className = `comment-item ${sentiment}`;

    div.innerHTML = `
      <div class="comment-header">
        <span class="sentiment-badge ${sentiment}">${label}</span>
        <span class="confidence">${Math.round(comment.confidence * 100)}%</span>
      </div>
      <div class="comment-text">${this.escapeHtml(comment.text)}</div>
      <div class="comment-meta">
        <span class="author">${this.escapeHtml(comment.author)}</span>
        ${comment.likes > 0 ? `<span class="likes">👍 ${comment.likes}</span>` : ''}
      </div>
    `;

    return div;
  }

  escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }
}

document.addEventListener('DOMContentLoaded', () => {
  new SentimentAnalyzer();
});