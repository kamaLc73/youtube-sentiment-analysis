class YouTubeCommentExtractor {
  constructor() {
    this.comments = [];
    this.observer = null;
    this.isExtracting = false;
  }

  // Initialize the extractor
  init() {
    console.log('YouTube Sentiment Analysis: Content script initialized');

    // Wait for page to load
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', () => this.startExtraction());
    } else {
      this.startExtraction();
    }

    // Listen for messages from popup
    chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
      if (request.action === 'extractComments') {
        this.extractComments().then(comments => {
          sendResponse({ comments: comments });
        });
        return true; // Keep message channel open for async response
      }
    });
  }

  // Start comment extraction
  async startExtraction() {
    // Wait for YouTube to load comments section
    await this.waitForCommentsSection();

    // Extract initial comments
    await this.extractComments();

    // Set up observer for new comments
    this.setupObserver();
  }

  // Wait for comments section to load
  async waitForCommentsSection() {
    const maxAttempts = 30; // 30 seconds max
    let attempts = 0;

    while (attempts < maxAttempts) {
      const commentsSection = document.querySelector('#comments');
      if (commentsSection) {
        console.log('YouTube Sentiment Analysis: Comments section found');
        return;
      }

      await new Promise(resolve => setTimeout(resolve, 1000));
      attempts++;
    }

    console.warn('YouTube Sentiment Analysis: Comments section not found within timeout');
  }

  // Extract comments from the page
  async extractComments() {
    if (this.isExtracting) return this.comments;

    this.isExtracting = true;

    try {
      const comments = [];
      const commentElements = document.querySelectorAll('#comment #content-text');

      for (const element of commentElements) {
        const text = element.textContent?.trim();
        if (text && text.length > 0) {
          comments.push({
            id: this.generateCommentId(element),
            text: text,
            timestamp: Date.now(),
            author: this.getCommentAuthor(element),
            likes: this.getCommentLikes(element)
          });
        }
      }

      // Remove duplicates based on text content
      const uniqueComments = this.removeDuplicateComments(comments);

      this.comments = uniqueComments;
      console.log(`YouTube Sentiment Analysis: Extracted ${this.comments.length} comments`);

      return this.comments;

    } catch (error) {
      console.error('YouTube Sentiment Analysis: Error extracting comments:', error);
      return [];
    } finally {
      this.isExtracting = false;
    }
  }

  // Generate unique ID for comment
  generateCommentId(element) {
    // Try to get YouTube's comment ID
    const commentThread = element.closest('#comment-thread');
    if (commentThread) {
      return commentThread.getAttribute('data-comment-id') || Math.random().toString(36).substr(2, 9);
    }
    return Math.random().toString(36).substr(2, 9);
  }

  // Get comment author
  getCommentAuthor(element) {
    try {
      const authorElement = element.closest('#comment').querySelector('#author-text');
      return authorElement?.textContent?.trim() || 'Unknown';
    } catch {
      return 'Unknown';
    }
  }

  // Get comment likes
  getCommentLikes(element) {
    try {
      const likeElement = element.closest('#comment').querySelector('#vote-count-middle');
      const likes = likeElement?.textContent?.trim();
      return likes ? parseInt(likes.replace(/,/g, '')) || 0 : 0;
    } catch {
      return 0;
    }
  }

  // Remove duplicate comments
  removeDuplicateComments(comments) {
    const seen = new Set();
    return comments.filter(comment => {
      const key = comment.text.toLowerCase().trim();
      if (seen.has(key)) {
        return false;
      }
      seen.add(key);
      return true;
    });
  }

  // Set up observer for dynamic content loading
  setupObserver() {
    if (this.observer) {
      this.observer.disconnect();
    }

    this.observer = new MutationObserver(async (mutations) => {
      let shouldUpdate = false;

      for (const mutation of mutations) {
        if (mutation.type === 'childList' && mutation.addedNodes.length > 0) {
          // Check if new comments were added
          const hasNewComments = Array.from(mutation.addedNodes).some(node =>
            node.nodeType === Node.ELEMENT_NODE &&
            (node.matches?.('#comment') || node.querySelector?.('#comment'))
          );

          if (hasNewComments) {
            shouldUpdate = true;
            break;
          }
        }
      }

      if (shouldUpdate) {
        // Debounce updates
        clearTimeout(this.updateTimeout);
        this.updateTimeout = setTimeout(async () => {
          await this.extractComments();
        }, 1000);
      }
    });

    // Observe changes to comments section
    const commentsSection = document.querySelector('#comments');
    if (commentsSection) {
      this.observer.observe(commentsSection, {
        childList: true,
        subtree: true
      });
    }
  }

  // Get current comments
  getComments() {
    return this.comments;
  }

  // Clean up
  destroy() {
    if (this.observer) {
      this.observer.disconnect();
      this.observer = null;
    }
    if (this.updateTimeout) {
      clearTimeout(this.updateTimeout);
    }
  }
}

// Initialize the extractor
const extractor = new YouTubeCommentExtractor();
extractor.init();

// Clean up on page unload
window.addEventListener('beforeunload', () => {
  extractor.destroy();
});